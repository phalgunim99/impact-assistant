import os

import pytest

from impact.graph import Neo4jBackend, TraceGraph

LOOKUPS = ["requirement", "parent", "descendants", "functions", "callers", "tests", "sharing_code"]


def ids(rows):
    return [r["id"] for r in rows]


def test_graph_matches_the_source_data(data, graph):
    for r in data["requirements"]:
        assert ids(graph.functions(r["id"])) == sorted(r["functions"])
        assert ids(graph.tests(r["id"])) == sorted(t["name"] for t in data["tests"] if r["id"] in t["requirements"])


def test_hierarchy(graph):
    assert ids(graph.parent("LC3002.1.1")) == ["LC3002.1"]
    assert ids(graph.descendants("LC3002.1")) == ["LC3002.1.1"]
    assert graph.parent("LC3002") == []


def test_callers_leave_out_functions_already_linked(graph):
    assert not set(ids(graph.callers("LC2003"))) & set(ids(graph.functions("LC2003")))


def test_gaps(graph):
    assert ids(graph.untested()) == ["LC2006", "SC2000.4"]
    assert ids(graph.unimplemented()) == ["LC3002.1.1", "LC3002.2.1"]


def test_loading_twice_changes_nothing(data, graph):
    before = graph.functions("LC2003")
    graph.load(data)
    assert graph.functions("LC2003") == before


@pytest.mark.skipif(not os.getenv("TEST_NEO4J"), reason="set TEST_NEO4J=1 with Neo4j running (this reloads its graph)")
def test_neo4j_gives_the_same_answers(data, graph):
    neo = TraceGraph(Neo4jBackend())
    neo.load(data)
    for r in data["requirements"]:
        for name in LOOKUPS:
            assert getattr(neo, name)(r["id"]) == getattr(graph, name)(r["id"]), (name, r["id"])
    assert neo.untested() == graph.untested()
    assert neo.unimplemented() == graph.unimplemented()
