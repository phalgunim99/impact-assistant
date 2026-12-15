"""Benchmark. Run with: python eval/run_eval.py   (no LLM needed)

Part 1  Link recovery. Hide the function links of one requirement at a time and try to
        guess them. The answer key is NASA's own trace table.
Part 2  Change requests in plain English, each with one intended requirement.
        Does the assistant find it, and does it return the right code and tests?
        dev_outsider (40)  written without the project's jargon, used to improve the search
        dev_engineer (40)  written with it, also used to improve the search
        test (40)          a mix of both, scored only after the design was final
Part 3  Speed.
"""
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from impact import config, ingest  # noqa: E402

config.LLM_BASE_URL = ""  # keep the benchmark repeatable

from impact.agents import ImpactAssistant  # noqa: E402
from impact.search import Index, function_text, requirement_text, test_text  # noqa: E402


SETS = ("dev_outsider", "dev_engineer", "test")


def interval(values: list[float], rounds: int = 2000) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean."""
    rng = random.Random(0)
    means = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def average_precision(ranking: list[str], gold: set[str]) -> float:
    hits, total = 0, 0.0
    for pos, item in enumerate(ranking, 1):
        if item in gold:
            hits += 1
            total += hits / pos
    return total / len(gold)


def link_recovery(data: dict, assistant: ImpactAssistant) -> dict:
    s = assistant.suggester
    n_funcs = {a: len(i.ids) for a, i in s.functions.items()}
    popular = {}  # baseline: always guess the functions with the most links
    for r in data["requirements"]:
        for f in r["functions"]:
            popular[f] = popular.get(f, 0) + 1

    def by_popularity(rid):
        req = s.reqs[rid]
        counts = {f: popular.get(f, 0) - (f in req["functions"]) for f in s.functions[req["app"]].ids}
        return sorted(counts, key=lambda f: (-counts[f], f))

    methods = {
        "Most-linked functions (no search)": by_popularity,
        "Keyword search (BM25)": lambda r: s.by_text(r, "keyword"),
        "Vector search (MiniLM)": lambda r: s.by_text(r, "vector"),
        "Hybrid search": lambda r: s.by_text(r, "hybrid"),
        "Graph neighbours only": s.by_neighbours,
        "Hybrid search + graph neighbours": lambda r: s.suggest(r, n_funcs[s.reqs[r]["app"]]),
    }
    reqs = [r for r in data["requirements"] if r["functions"]]
    out = {"n": len(reqs), "methods": {}}
    for name, method in methods.items():
        hit1, hit5, ap = [], [], []
        for r in reqs:
            gold, ranking = set(r["functions"]), method(r["id"])
            hit1.append(float(ranking[:1] != [] and ranking[0] in gold))
            hit5.append(float(bool(gold & set(ranking[:5]))))
            ap.append(average_precision(ranking, gold))
        out["methods"][name] = {"hit@1": st.mean(hit1), "hit@5": st.mean(hit5), "MAP": st.mean(ap),
                                "MAP_95": interval(ap)}
    return out


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    tp = len(pred & gold)
    p, r = (tp / len(pred) if pred else 0.0), tp / len(gold)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def change_requests(data: dict, assistant: ImpactAssistant, name: str) -> dict:
    cases = json.loads((ROOT / "eval" / f"requests_{name}.json").read_text())
    reqs = {r["id"]: r for r in data["requirements"]}
    tests_of = {i: {t["name"] for t in data["tests"] if i in t["requirements"]} for i in reqs}
    gold = {c["target"]: set(reqs[c["target"]]["functions"]) | tests_of[c["target"]] for c in cases}

    plain, context = assistant.finder.plain, assistant.finder.context
    searches = {
        "Keyword search": plain.keyword, "Vector search": plain.vector, "Hybrid search": plain.hybrid,
        "Hybrid search, context added": context.hybrid,
        "Vector search, plain + context (used)": assistant.finder.search,
    }
    finding = {}
    for label, search in searches.items():
        ranks = [search(c["request"]).index(c["target"]) + 1 for c in cases]
        finding[label] = {"hit@1": st.mean(r == 1 for r in ranks), "hit@5": st.mean(r <= 5 for r in ranks),
                          "MRR": st.mean(1 / r for r in ranks)}

    # Ordinary RAG: the same search over requirements, code and tests, but no links.
    funcs, tests = data["functions"], data["tests"]
    f_index = Index([f["name"] for f in funcs], [function_text(f) for f in funcs])
    t_index = Index([t["name"] for t in tests], [test_text(t) for t in tests])
    flat = Index(plain.ids + f_index.ids + t_index.ids,
                 [requirement_text(r) for r in reqs.values()] + [function_text(f) for f in funcs]
                 + [test_text(t) for t in tests])
    artefacts = {f["name"] for f in data["functions"]} | {t["name"] for t in data["tests"]}

    def linked(state):
        return {x["id"] for x in state.impact["functions"] + state.impact["tests"]}

    def automatic(c):
        return linked(assistant.analyse(c["request"]))

    def with_engineer(c):
        """The engineer picks the right requirement if it is among the five shown."""
        s = assistant.analyse(c["request"])
        shown = {x["id"] for x in s.candidates}
        return linked(assistant.analyse(c["request"], c["target"])) if c["target"] in shown else linked(s)

    systems = {
        "RAG, one index, top 20": lambda c: set(flat.hybrid(c["request"])[:20]) & artefacts,
        "RAG, best 3 functions + best 3 tests":
            lambda c: set(f_index.hybrid(c["request"])[:3] + t_index.hybrid(c["request"])[:3]),
        "This project, fully automatic": automatic,
        "This project, engineer confirms the match": with_engineer,
    }
    end_to_end = {}
    for label, system in systems.items():
        p, r, f = zip(*(prf(system(c), gold[c["target"]]) for c in cases))
        end_to_end[label] = {"precision": st.mean(p), "recall": st.mean(r), "F1": st.mean(f),
                             "F1_95": interval(list(f))}
    return {"n": len(cases), "finding": finding, "end_to_end": end_to_end}


def speed(assistant: ImpactAssistant) -> dict:
    cases = json.loads((ROOT / "eval" / "requests_test.json").read_text())
    assistant.analyse("warm up")
    total, per_agent = [], {}
    for c in cases:
        start = time.perf_counter()
        s = assistant.analyse(c["request"])
        total.append((time.perf_counter() - start) * 1000)
        for step in s.steps:
            per_agent.setdefault(step["agent"], []).append(step["ms"])
    total.sort()
    return {"median_ms": st.median(total), "p95_ms": total[int(0.95 * len(total)) - 1],
            "median_ms_per_agent": {k: st.median(v) for k, v in per_agent.items()}}


def main() -> None:
    data = ingest.load()
    assistant = ImpactAssistant(data)
    res = {"link_recovery": link_recovery(data, assistant)}
    for name in SETS:
        res[f"change_requests_{name}"] = change_requests(data, assistant, name)
    res["speed"] = speed(assistant)
    (ROOT / "eval" / "results.json").write_text(json.dumps(res, indent=1) + "\n")

    lr, sp = res["link_recovery"], res["speed"]
    print(f"\n1. Link recovery, {lr['n']} requirements")
    for k, m in lr["methods"].items():
        print(f"   {k:42} hit@1 {m['hit@1']:.0%}  hit@5 {m['hit@5']:.0%}  MAP {m['MAP']:.2f} "
              f"({m['MAP_95'][0]:.2f}-{m['MAP_95'][1]:.2f})")
    for name in SETS:
        cr = res[f"change_requests_{name}"]
        print(f"\n2. Change requests, {name} set, {cr['n']} requests\n   Finding the requirement")
        for k, m in cr["finding"].items():
            print(f"   {k:42} hit@1 {m['hit@1']:.0%}  hit@5 {m['hit@5']:.0%}  MRR {m['MRR']:.2f}")
        print("   Returning the affected code and tests")
        for k, m in cr["end_to_end"].items():
            print(f"   {k:42} precision {m['precision']:.0%}  recall {m['recall']:.0%}  F1 {m['F1']:.2f} "
                  f"({m['F1_95'][0]:.2f}-{m['F1_95'][1]:.2f})")
    print(f"\n3. Speed without an LLM: median {sp['median_ms']:.0f} ms, p95 {sp['p95_ms']:.0f} ms")


if __name__ == "__main__":
    main()
