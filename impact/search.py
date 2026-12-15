"""Keyword, vector and hybrid search over a list of documents."""
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .ingest import parent_id

STOPWORDS = set(
    "a an and any are as at be been by for from has have if in into is it its of on or shall "
    "should so that the their then there these this to upon was we when which will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words; splits CamelCase and snake_case so that code names match prose."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    words = re.findall(r"[a-z]+|\d+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    extra = {"specific_model_path": config.EMBED_MODEL_PATH} if config.EMBED_MODEL_PATH else {}
    return TextEmbedding(config.EMBED_MODEL, **extra)


def embed(texts: list[str]) -> np.ndarray:
    vectors = np.array(list(_model().embed(texts)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def fuse(*rankings: list[str], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: merge rankings using positions only, so score scales don't matter."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for pos, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + pos + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Index:
    def __init__(self, ids: list[str], texts: list[str]):
        self.ids = ids
        self.vectors = embed(texts)
        self._bm25 = BM25Okapi([tokenize(t) for t in texts])

    def keyword(self, query: str) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")]

    def vector(self, query: str) -> list[str]:
        scores = self.vectors @ embed([query])[0]
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")]

    def hybrid(self, query: str) -> list[str]:
        return [key for key, _ in fuse(self.keyword(query), self.vector(query))]


def requirement_text(r: dict) -> str:
    return r["text"]


# Short definitions based on the README files and user guides of LC and SC.
GLOSSARY = {
    "watchpoint": "watchpoint: compares a piece of telemetry data with a limit",
    "actionpoint": "actionpoint: rule that combines watchpoint results and decides how to respond",
    "ats": "ATS: absolute time command sequence",
    "rts": "RTS: relative time command sequence",
    "cds": "CDS: critical data store, data saved across resets",
    "wdt": "WDT: watchpoint definition table",
    "adt": "ADT: actionpoint definition table",
    "housekeeping": "housekeeping: regular status message with counters",
}
APP_NAMES = {"LC": "Limit Checker", "SC": "Stored Command"}


def requirement_with_context(r: dict, parent: dict | None) -> str:
    """A requirement often makes no sense alone ("If the conditions are not met, ...").
    Adding the app, the parent requirement and the meaning of its jargon makes it findable."""
    text = f"{APP_NAMES[r['app']]}. {r['text']}"
    if parent:
        text += f" (part of: {parent['text'][:200]})"
    words = text.lower()
    terms = [meaning for term, meaning in GLOSSARY.items() if re.search(rf"\b{term}s?\b", words)]
    return " ".join([text, "; ".join(terms)]).strip()


def contextual_texts(reqs: dict[str, dict]) -> list[str]:
    return [requirement_with_context(r, reqs.get(parent_id(i) or "")) for i, r in reqs.items()]


def function_text(f: dict) -> str:
    return f"{f['name']}. {f['doc']} {f['messages']}"


def test_text(t: dict) -> str:
    return f"{t['name']}. {t['description']}"
