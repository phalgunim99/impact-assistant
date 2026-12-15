"""Is the NASA data read correctly? Expected values were checked by hand in the source files."""
from impact.ingest import strip_comments


def test_counts(data):
    assert len(data["requirements"]) == 134
    assert len(data["functions"]) == 110
    assert len(data["tests"]) == 17


def test_every_traced_function_exists_in_the_code(data):
    names = {f["name"] for f in data["functions"]}
    assert {f for r in data["requirements"] for f in r["functions"]} <= names


def test_known_links(data):
    reqs = {r["id"]: r for r in data["requirements"]}
    funcs = {f["name"]: f for f in data["functions"]}
    tests = {t["name"]: t for t in data["tests"]}
    assert reqs["LC2003.2"]["functions"] == ["LC_CustomFunction", "LC_ProcessWP"]
    assert "LC_SampleSingleAP" in funcs["LC_SampleAPs"]["calls"]
    assert "LC3002.1.1" in tests["lc_evtfilter"]["requirements"]


def test_stale_reference_is_reported(data):
    assert {i["requirement"] for i in data["issues"]} == {"SC9002", "SC9002.1"}


def test_comments_and_strings_are_not_code():
    code = 'a(); /* LC_Fake( */ // LC_Fake(\nx = "LC_Fake(";'
    cleaned = strip_comments(code)
    assert "LC_Fake" not in cleaned and "a();" in cleaned
    assert cleaned.count("\n") == code.count("\n")
