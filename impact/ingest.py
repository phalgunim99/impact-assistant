"""Download NASA's open-source LC and SC apps and turn them into graph data.

Four kinds of artefact are read, all from one fixed release of each app:
  * requirements and the functions that implement them (NASA's own trace table, .docx)
  * C functions, their header comments, and which functions call each other
  * test procedures and the requirements they list under "Requirements Tested"
"""
import json
import re
import subprocess
from pathlib import Path

from . import config

APPS = {
    "LC": {  # Limit Checker 2.2.0: watches telemetry and reacts when limits are broken
        "name": "Limit Checker",
        "url": "https://github.com/nasa/LC.git",
        "commit": "6d68cf8fe9e4ac66296da538cbbaf737e03156d9",
    },
    "SC": {  # Stored Command 3.1.0: runs command sequences at set times
        "name": "Stored Command",
        "url": "https://github.com/nasa/SC.git",
        "commit": "ae2d615e7431d430950fd25ccc7e85587c03ad95",
    },
}


def download(app: str, dest: Path) -> Path:
    """Fetch exactly one commit, so every run uses the same data."""
    spec = APPS[app]
    if (dest / "fsw").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "init", "-q"],
        ["git", "fetch", "-q", "--depth", "1", spec["url"], spec["commit"]],
        ["git", "checkout", "-q", "FETCH_HEAD"],
    ):
        subprocess.run(cmd, cwd=dest, check=True)
    return dest


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parent_id(req_id: str) -> str | None:
    return req_id.rsplit(".", 1)[0] if "." in req_id else None


def read_trace_table(app: str, path: Path) -> list[dict]:
    import docx

    rows = []
    for row in docx.Document(str(path)).tables[0].rows[1:]:
        cells = [c.text for c in row.cells]
        rows.append({
            "id": cells[0].strip(),
            "app": app,
            "text": clean(cells[1]),
            "functions": sorted(set(re.findall(rf"\b{app}_\w+", cells[3]))),
        })
    return rows


def strip_comments(code: str) -> str:
    """Blank out comments and strings but keep line numbers."""
    pattern = r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\\n])*"'
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m[0]), code, flags=re.S)


def read_header_docs(app: str, header_files: list[Path]) -> dict[str, str]:
    """Map function name -> the description in the comment above its prototype."""
    docs = {}
    for path in header_files:
        text = path.read_text(errors="replace")
        for m in re.finditer(rf"/\*\*\s*\\brief(.*?)\*/\s*[\w\s\*]*?\b({app}_\w+)\s*\(", text, re.S):
            body = re.sub(r"^\s*\*+", "", m[1], flags=re.M)
            brief = body.split("\\par")[0]
            desc = re.search(r"\\par Description(.*?)(?:\\par|\\param|\\return|\\retstmt|\\sa|$)", body, re.S)
            docs[m[2]] = clean(brief + ". " + (desc[1] if desc else ""))
    return docs


def read_functions(app: str, src: Path) -> list[dict]:
    files = sorted(src.glob("*.c"))
    docs = read_header_docs(app, sorted(src.glob("*.h")))
    found = []
    for path in files:
        raw = path.read_text(errors="replace")
        code = strip_comments(raw)
        for m in re.finditer(rf"^[\w \*]*?\b({app}_\w+)\s*\([^;{{}}]*?\)\s*\{{", code, re.M | re.S):
            depth, end = 1, m.end()
            while depth and end < len(code):
                depth += {"{": 1, "}": -1}.get(code[end], 0)
                end += 1
            found.append({
                "name": m[1],
                "app": app,
                "file": f"fsw/src/{path.name}",
                "line": code.count("\n", 0, m.start(1)) + 1,
                "doc": docs.get(m[1], ""),
                # event messages say in plain words what the function does
                "messages": clean(" ".join(re.findall(r'"([^"\n]{12,})"', raw[m.end():end]))),
                "_body": code[m.end():end],
            })
    names = {f["name"] for f in found}
    for f in found:
        called = set(re.findall(rf"\b({app}_\w+)\s*\(", f.pop("_body")))
        f["calls"] = sorted((called & names) - {f["name"]})
    return found


def read_tests(app: str, folder: Path) -> list[dict]:
    tests = []
    for path in sorted(folder.glob("template_*.prc")):
        text = path.read_text(errors="replace")
        section = re.search(r"Requirements? Tested(.*?)(?:Prerequisite|Assumptions)", text, re.S | re.I)
        ids = re.findall(rf"^;\s+({app}\d{{4}}(?:\.\d+)*)", section[1], re.M) if section else []
        if not ids:
            continue  # helper scripts that only load tables or send packets
        desc = re.search(r"Test Description(.*?)Requirements? Tested", text, re.S | re.I)
        tests.append({
            "name": path.stem.removeprefix("template_"),
            "app": app,
            "file": f"test_and_ground/asist/prc/template/{path.name}",
            "description": clean(re.sub(r"^;", "", desc[1], flags=re.M)).strip("; ") if desc else "",
            "requirements": sorted(set(ids)),
        })
    return tests


def build(data_dir: Path = config.DATA_DIR) -> dict:
    data = {"requirements": [], "functions": [], "tests": [], "issues": []}
    for app in APPS:
        repo = download(app, data_dir / "raw" / app)
        data["requirements"] += read_trace_table(app, repo / "docs" / f"{app}_RequirementsToDesignTrace.docx")
        data["functions"] += read_functions(app, repo / "fsw" / "src")
        data["tests"] += read_tests(app, repo / "test_and_ground" / "asist" / "prc" / "template")

    # A test that lists a requirement that no longer exists is worth reporting.
    known = {r["id"] for r in data["requirements"]}
    for test in data["tests"]:
        for rid in test["requirements"]:
            if rid not in known:
                data["issues"].append({"type": "unknown_requirement", "test": test["name"], "requirement": rid})
        test["requirements"] = [r for r in test["requirements"] if r in known]

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "graph.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return data


def load() -> dict:
    if not config.GRAPH_JSON.exists():
        raise FileNotFoundError("No data yet. Run: python -m impact build")
    return json.loads(config.GRAPH_JSON.read_text())
