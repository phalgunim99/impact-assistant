import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from impact import config, ingest  # noqa: E402
from impact.graph import LadybugBackend, TraceGraph  # noqa: E402


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """Tests never call a real LLM, whatever is in .env."""
    monkeypatch.setattr(config, "LLM_BASE_URL", "")


@pytest.fixture(scope="session")
def data():
    return ingest.load() if config.GRAPH_JSON.exists() else ingest.build()


@pytest.fixture(scope="session")
def graph(data, tmp_path_factory):
    g = TraceGraph(LadybugBackend(tmp_path_factory.mktemp("db") / "test.lbug"))
    g.load(data)
    return g


@pytest.fixture(scope="session")
def assistant(data, graph):
    from impact.agents import ImpactAssistant

    return ImpactAssistant(data, graph)
