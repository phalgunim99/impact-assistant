"""Command line:
    python -m impact build                    download the data and fill the graph
    python -m impact ask "your change request"
    python -m impact gaps                     list missing links
"""
import sys

from . import ingest
from .graph import TraceGraph, open_backend


def main(argv: list[str]) -> int:
    if argv[:1] == ["build"]:
        data = ingest.build()
        TraceGraph(open_backend(read_only=False)).load(data)
        print(", ".join(f"{len(v)} {k}" for k, v in data.items()))
        return 0
    if argv[:1] == ["ask"] and len(argv) > 1:
        from .agents import ImpactAssistant

        state = ImpactAssistant().analyse(" ".join(argv[1:]))
        print(state.report + "\n")
        for step in state.steps:
            print(f"  [{step['agent']}, {step['ms']} ms] {step['note']}")
        return 0
    if argv == ["gaps"]:
        from .agents import ImpactAssistant

        gaps = ImpactAssistant().gaps()
        for r in gaps["untested"]:
            print(f"No test:     {r['id']}  {r['text']}")
        for r in gaps["unimplemented"]:
            print(f"No code:     {r['id']}  possible matches: {', '.join(r['suggestions'])}")
        for i in gaps["unknown_requirements_in_tests"]:
            print(f"Unknown ID:  {i['requirement']} is listed by test {i['test']} but is not a requirement")
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
