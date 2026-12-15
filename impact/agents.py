"""Five agents that work through one change request and share one state object.

    Finder -> Tracer -> Gap checker -> Writer -> Reviewer
                                         ^          |
                                         +-- retry -+

Only the Finder and the Writer use an LLM, and each can use a different model.
Without an LLM, the Finder takes the top search result and the Writer fills in a
template, so everything still runs.
"""
import json
import re
import time
from dataclasses import asdict, dataclass, field

from . import config, llm
from .graph import TraceGraph
from .ingest import load
from .links import LinkSuggester
from .search import Index, contextual_texts, fuse, requirement_text

ID_PATTERN = re.compile(r"\b(?:LC|SC)\d{4}(?:\.\d+)*\b")
NAME_PATTERN = re.compile(r"\b(?:(?:LC|SC)_[A-Z]\w+|(?:lc|sc)_[a-z0-9]+)\b")


@dataclass
class State:
    request: str
    confirmed: str | None = None  # requirement ID chosen by the engineer, if any
    candidates: list[dict] = field(default_factory=list)
    target: dict | None = None
    reason: str = ""
    impact: dict = field(default_factory=dict)
    gaps: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    report: str = ""
    written_by: str = ""
    problems: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)


class Finder:
    """Works out which requirement the engineer is talking about."""

    SYSTEM = (
        "You match an engineer's change request to one requirement. Pick the single best candidate. "
        'Answer only with JSON: {"id": "<candidate id>", "reason": "<one short sentence>"}'
    )

    def __init__(self, data: dict):
        self.reqs = {r["id"]: r for r in data["requirements"]}
        self.plain = Index(list(self.reqs), [requirement_text(r) for r in self.reqs.values()])
        self.context = Index(list(self.reqs), contextual_texts(self.reqs))

    def search(self, request: str) -> list[str]:
        """Plain text suits people who know the jargon, added context suits people who don't.
        Merging both did best on the two development sets (see README)."""
        return [i for i, _ in fuse(self.plain.vector(request), self.context.vector(request))]

    def run(self, s: State) -> str:
        if s.confirmed and s.confirmed not in self.reqs:
            raise ValueError(f"Unknown requirement: {s.confirmed}")
        named = [i for i in ID_PATTERN.findall(s.request) if i in self.reqs]
        ranked = list(dict.fromkeys(named + self.search(s.request)))[:5]
        s.candidates = [{"id": i, "text": self.reqs[i]["text"]} for i in ranked]
        if s.confirmed:
            s.target = {"id": s.confirmed, "text": self.reqs[s.confirmed]["text"]}
            s.reason = "confirmed by the engineer"
            return f"{s.confirmed} was confirmed by the engineer"
        s.target, s.reason = s.candidates[0], "best search match"
        if named:
            s.reason = "named in the request"
            return f"{s.target['id']} is named in the request"
        if llm.available():
            listing = "\n".join(f"{c['id']}: {c['text']}" for c in s.candidates)
            try:
                answer = llm.chat_json(config.FINDER_MODEL, self.SYSTEM,
                                       f"Change request: {s.request}\n\nCandidates:\n{listing}")
                chosen = next((c for c in s.candidates if c["id"] == answer.get("id")), None)
                if chosen:
                    s.target, s.reason = chosen, str(answer.get("reason", ""))[:300]
                    return f"{config.FINDER_MODEL} picked {chosen['id']}"
                return f"LLM named something outside the candidates; kept {s.target['id']}"
            except llm.LLMError as e:
                return f"LLM failed ({e}); kept {s.target['id']}"
        return f"top search result is {s.target['id']}"


class Tracer:
    """Follows the graph from the requirement to everything connected to it."""

    def __init__(self, graph: TraceGraph):
        self.graph = graph

    def run(self, s: State) -> str:
        rid = s.target["id"]
        s.impact = {
            "parent": self.graph.parent(rid),
            "sub_requirements": self.graph.descendants(rid),
            "functions": self.graph.functions(rid),
            "callers": self.graph.callers(rid),
            "tests": self.graph.tests(rid),
            "sharing_code": self.graph.sharing_code(rid),
        }
        return ", ".join(f"{len(v)} {k.replace('_', ' ')}" for k, v in s.impact.items() if v)


class GapChecker:
    """Looks for missing links, because a missing link hides part of the impact."""

    def __init__(self, suggester: LinkSuggester):
        self.suggester = suggester

    def run(self, s: State) -> str:
        rid = s.target["id"]
        if not s.impact["functions"]:
            s.gaps.append(f"{rid} has no linked function in the trace table.")
            s.suggestions = self.suggester.suggest(rid)
        if not s.impact["tests"]:
            s.gaps.append(f"No test procedure lists {rid}, so a change could go unnoticed.")
        return "; ".join(s.gaps) or "no missing links"


class Writer:
    """Turns the evidence into a short report."""

    SYSTEM = (
        "You write change-impact reports for engineers. Use only the evidence given. "
        "Write plain English in three short parts: what is changing, what is affected, what to re-test. "
        "Refer to requirements, functions and tests by their exact names. Never invent a name. "
        "Functions listed under 'suggestions' are guesses: call them possible matches to check."
    )

    def run(self, s: State) -> str:
        if not llm.available():
            s.report, s.written_by = template_report(s), "template"
            return "filled in the template (no LLM set)"
        prompt = f"Change request: {s.request}\n\nEvidence:\n{json.dumps(evidence(s), indent=1)}"
        if s.problems:
            prompt += "\n\nYour last draft had these problems. Fix them:\n- " + "\n- ".join(s.problems)
        try:
            s.report, s.written_by = llm.chat(config.WRITER_MODEL, self.SYSTEM, prompt), config.WRITER_MODEL
            return f"{config.WRITER_MODEL} wrote {len(s.report.split())} words"
        except llm.LLMError as e:
            s.report, s.written_by = template_report(s), "template"
            return f"LLM failed ({e}); used the template"


class Reviewer:
    """Checks the report against the evidence with plain code, not with another LLM."""

    def run(self, s: State) -> str:
        source = json.dumps(evidence(s)) + s.request
        allowed = set(ID_PATTERN.findall(source)) | set(NAME_PATTERN.findall(source))
        used = set(ID_PATTERN.findall(s.report)) | set(NAME_PATTERN.findall(s.report))

        s.problems = [f"{name} is not in the evidence" for name in sorted(used - allowed)]
        s.problems += [f"{t['id']} must be re-run but is not mentioned"
                       for t in s.impact["tests"] if t["id"] not in used]
        if s.target["id"] not in used:
            s.problems.append(f"{s.target['id']} is not mentioned")
        return "; ".join(s.problems) or "every name checked against the graph"


def evidence(s: State) -> dict:
    short = lambda items, *keys: [{k: i[k] for k in keys} for i in items]  # noqa: E731
    return {
        "requirement": s.target,
        "parent": short(s.impact["parent"], "id", "text"),
        "sub_requirements": short(s.impact["sub_requirements"], "id", "text"),
        "functions": short(s.impact["functions"], "id", "file", "doc"),
        "callers": short(s.impact["callers"], "id", "file"),
        "tests": short(s.impact["tests"], "id", "description"),
        "requirements_sharing_code": short(s.impact["sharing_code"], "id", "text"),
        "gaps": s.gaps,
        "suggestions": s.suggestions,
    }


def template_report(s: State) -> str:
    def names(key: str) -> str:
        return ", ".join(i["id"] for i in s.impact[key])

    lines = [f"**What is changing:** {s.target['id']}. {s.target['text']}", ""]
    lines.append("**What is affected:**")
    if s.impact["functions"]:
        where = ", ".join(f"{f['id']} ({f['file']}:{f['line']})" for f in s.impact["functions"])
        lines.append(f"- Code that implements it: {where}")
    if s.suggestions:
        lines.append(f"- No code is linked. Possible matches to check: {', '.join(s.suggestions)}")
    if s.impact["callers"]:
        lines.append(f"- Code that calls it: {names('callers')}")
    if s.impact["sub_requirements"]:
        lines.append(f"- Sub-requirements: {names('sub_requirements')}")
    if s.impact["parent"]:
        lines.append(f"- Parent requirement: {names('parent')}")
    if s.impact["sharing_code"]:
        lines.append(f"- Requirements sharing the most code with it: {names('sharing_code')}")
    lines += ["", f"**What to re-test:** {names('tests') or 'no test covers this requirement'}"]
    if s.gaps:
        lines += ["", "**Gaps:** " + " ".join(s.gaps)]
    return "\n".join(lines)


class ImpactAssistant:
    def __init__(self, data: dict | None = None, graph: TraceGraph | None = None):
        data = data or load()
        self.graph = graph or TraceGraph()
        self.issues = data["issues"]
        self.suggester = LinkSuggester(data)
        self.finder = Finder(data)
        self.tracer = Tracer(self.graph)
        self.gap_checker = GapChecker(self.suggester)
        self.writer = Writer()
        self.reviewer = Reviewer()

    def analyse(self, request: str, confirmed: str | None = None) -> State:
        s = State(request=request.strip(), confirmed=confirmed)
        if not s.request:
            raise ValueError("The change request is empty")

        def step(agent) -> None:
            start = time.perf_counter()
            note = agent.run(s)
            s.steps.append({"agent": type(agent).__name__, "note": note,
                            "ms": round((time.perf_counter() - start) * 1000, 1)})

        for agent in (self.finder, self.tracer, self.gap_checker, self.writer, self.reviewer):
            step(agent)
        if s.problems and s.written_by != "template":
            step(self.writer)  # one more try, with the reviewer's notes
            step(self.reviewer)
            if s.problems:  # still wrong: facts matter more than style
                s.report, s.written_by = template_report(s), "template"
                step(self.reviewer)
        return s

    def gaps(self) -> dict:
        unimplemented = self.graph.unimplemented()
        for r in unimplemented:
            r["suggestions"] = self.suggester.suggest(r["id"])
        return {"untested": self.graph.untested(), "unimplemented": unimplemented,
                "unknown_requirements_in_tests": self.issues}


def to_dict(s: State) -> dict:
    return asdict(s)
