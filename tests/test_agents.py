"""Agent behaviour, including what happens when the LLM gets things wrong.

The LLM is a small fake server that returns prepared answers over real HTTP.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from impact import config


@pytest.fixture
def fake_llm(monkeypatch):
    answers, received = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            answer = answers.pop(0)
            status, content = (500, "") if answer is None else (200, answer)
            body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(config, "LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield answers, received
    server.shutdown()


GOOD = "LC3000 changes. It affects LC_SampleAPs. Re-run lc_stress."
REQUEST = "We need room for twice as many actionpoints"


def agents(state):
    return [s["agent"] for s in state.steps]


def test_works_without_an_llm(assistant):
    s = assistant.analyse(REQUEST)
    assert s.target["id"] == "LC3000"
    assert s.written_by == "template" and not s.problems
    assert agents(s) == ["Finder", "Tracer", "GapChecker", "Writer", "Reviewer"]


def test_named_requirement_wins_over_search(assistant):
    assert assistant.analyse("Change SC9004 so that actionpoints are doubled").target["id"] == "SC9004"


def test_confirmed_requirement(assistant):
    assert assistant.analyse(REQUEST, "LC2000").target["id"] == "LC2000"
    with pytest.raises(ValueError):
        assistant.analyse(REQUEST, "LC9999")


def test_empty_request(assistant):
    with pytest.raises(ValueError):
        assistant.analyse("   ")


def test_missing_code_link_gets_suggestions(assistant):
    s = assistant.analyse("Change LC3002.1.1")
    # the event filter really is applied in this function (lc_action.c, MaxPassFailEvents)
    assert s.suggestions[0] == "LC_SampleSingleAP"
    assert "Possible matches to check" in s.report


def test_llm_picks_and_writes_with_two_models(assistant, fake_llm):
    answers, received = fake_llm
    pick = assistant.finder.search(REQUEST)[1]
    tests = " ".join(t["id"] for t in assistant.graph.tests(pick))
    answers += [json.dumps({"id": pick, "reason": "because"}), f"{pick} changes. Re-run {tests}."]
    s = assistant.analyse(REQUEST)
    assert s.target["id"] == pick and s.reason == "because"
    assert s.written_by == config.WRITER_MODEL and not s.problems
    assert [r["model"] for r in received] == [config.FINDER_MODEL, config.WRITER_MODEL]


def test_invented_name_is_sent_back_once(assistant, fake_llm):
    answers, received = fake_llm
    answers += ["LC3000 affects LC_InventedThing. Re-run lc_stress.", GOOD.replace("It affects LC_SampleAPs. ", "")]
    s = assistant.analyse("Change LC3000")
    assert agents(s)[-4:] == ["Writer", "Reviewer", "Writer", "Reviewer"]
    assert "LC_InventedThing is not in the evidence" in received[1]["messages"][1]["content"]
    assert "LC_InventedThing" not in s.report and not s.problems


def test_template_replaces_a_report_that_stays_wrong(assistant, fake_llm):
    answers, _ = fake_llm
    answers += ["See LC_InventedThing."] * 2
    s = assistant.analyse("Change LC3000")
    assert s.written_by == "template" and not s.problems


def test_forgotten_test_is_noticed(assistant, fake_llm):
    answers, _ = fake_llm
    answers += ["LC3000 changes.", "LC3000 changes. Re-run lc_stress."]
    s = assistant.analyse("Change LC3000")
    assert "lc_stress" in s.report and s.written_by != "template"


@pytest.mark.parametrize("bad", [None, "no json here", '["a list"]', '{"id": "LC9999"}'])
def test_broken_finder_answers_are_survived(assistant, fake_llm, bad):
    answers, _ = fake_llm
    answers += [bad, None]
    s = assistant.analyse(REQUEST)
    assert s.target["id"] == "LC3000" and s.written_by == "template"


def test_api(assistant, monkeypatch):
    from fastapi.testclient import TestClient

    from impact import api

    monkeypatch.setattr(api, "assistant", lambda: assistant)
    client = TestClient(api.app)
    ok = client.post("/impact", json={"request": REQUEST})
    assert ok.status_code == 200 and ok.json()["target"]["id"] == "LC3000"
    assert client.post("/impact", json={"request": REQUEST, "requirement": "LC2000"}).json()["target"]["id"] == "LC2000"
    assert client.post("/impact", json={"request": REQUEST, "requirement": "nope"}).status_code == 422
    assert client.post("/impact", json={"request": ""}).status_code == 422
    assert len(client.get("/gaps").json()["untested"]) == 2
