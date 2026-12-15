"""Suggest which functions implement a requirement that has no trace link yet.

Two sources of evidence are merged:
  1. text:       how well the function's name, comment and event messages match the requirement
  2. neighbours: functions already linked to the most similar requirements and to the
                 parent, child and sibling requirements
"""
from .ingest import parent_id
from .search import Index, function_text, fuse, requirement_text


class LinkSuggester:
    def __init__(self, data: dict):
        self.reqs = {r["id"]: r for r in data["requirements"]}
        self.functions = {}
        self.req_index = {}
        for app in sorted({r["app"] for r in data["requirements"]}):
            funcs = [f for f in data["functions"] if f["app"] == app]
            reqs = [r for r in data["requirements"] if r["app"] == app]
            self.functions[app] = Index([f["name"] for f in funcs], [function_text(f) for f in funcs])
            self.req_index[app] = Index([r["id"] for r in reqs], [requirement_text(r) for r in reqs])

    def by_text(self, rid: str, mode: str = "hybrid") -> list[str]:
        req = self.reqs[rid]
        return getattr(self.functions[req["app"]], mode)(req["text"])

    def by_neighbours(self, rid: str, k: int = 5) -> list[str]:
        """Let nearby requirements vote. The requirement's own links are never looked at."""
        req = self.reqs[rid]
        similar = [r for r in self.req_index[req["app"]].hybrid(req["text"]) if r != rid][:k]
        votes: dict[str, float] = {}

        def vote(other: str, weight: float) -> None:
            for f in self.reqs[other]["functions"]:
                votes[f] = votes.get(f, 0.0) + weight / len(self.reqs[other]["functions"])

        for pos, other in enumerate(similar):
            vote(other, 1.0 / (pos + 1))
        parent = parent_id(rid)
        for other in self.reqs:
            is_family = other != rid and (
                other == parent or parent_id(other) == rid or (parent and parent_id(other) == parent))
            if is_family:
                vote(other, 1.0)
        return [f for f, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))]

    def suggest(self, rid: str, top: int = 5) -> list[str]:
        return [f for f, _ in fuse(self.by_text(rid), self.by_neighbours(rid))][:top]
