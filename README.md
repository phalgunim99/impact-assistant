# Requirement change-impact assistant

**If we change this requirement, which code and which tests are affected?**

Describe a change in plain English. The assistant finds the requirement you mean, follows its links
through a graph database, and reports the affected code, the tests to re-run and any missing links.

It runs on real data: 134 requirements, 110 C functions and 17 test procedures from two open-source
NASA flight software apps, Limit Checker (LC) and Stored Command (SC).

![Screenshot of the web interface](docs/screenshot.png)

## Why this problem

In safety-critical projects, engineers must work out the effects of a change before making it.
In one interview study, they estimated spending
[50 to 100 hours a year](https://www.arxiv.org/pdf/1605.07105) on this. The information exists, but it is
spread over requirement documents, code and tests.

Ordinary RAG is a poor fit, because it returns text that *sounds* similar. A test that checks a requirement
may share few words with it. What matters is the link between them, so this project stores the links in a graph.

## How it works

```
change request
      |
   Finder        finds the requirement (vector search, optional LLM choice)
   Tracer        follows the graph to code, callers, tests and related requirements
   Gap checker   spots missing links and suggests likely functions
   Writer        writes the report (LLM or template)
   Reviewer      checks every name in the report against the graph
      |              if something is wrong: back to the Writer once, then use the template
 impact report
```

The graph:

```
(Requirement)-[:PARENT_OF]->(Requirement)
(Requirement)-[:IMPLEMENTED_BY]->(Function)-[:CALLS]->(Function)
(Requirement)-[:VERIFIED_BY]->(Test)
```

Design choices:

- **The agents are plain Python, not a framework.** There are five small classes and one shared state
  object, so each step can be read, tested and timed.
- **The LLM never writes database queries.** All Cypher queries are fixed. The LLM only chooses between
  candidates and writes text.
- **The Reviewer is code, not another LLM.** It catches invented names and forgotten tests.
- **Each LLM agent can use its own model**, for example a small one to choose and a larger one to write.
- **It also works without an LLM**, using the top search result and a template.

## Run it

You need Python 3.11 or newer and git. On a Mac, use macOS 14 or newer.

`ladybug` is pinned to 0.17.0 on purpose: its Mac builds from 0.19 to 0.23 only work if OpenSSL is installed with Homebrew.

Check your version with `python3 --version`. The Python that comes with Xcode on a Mac is often 3.9, which is too old.
[uv](https://docs.astral.sh/uv/) can set up a newer one just for this project, without changing the rest of your system:

```bash
python3 -m pip install --user uv
python3 -m uv venv --clear --seed --python 3.13 .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you already have Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then:

```bash
python -m impact build        # downloads the NASA data and fills the graph
streamlit run ui.py           # web interface
```

The first search also downloads the embedding model (about 90 MB).

Other ways to use it:

```bash
python -m impact ask "We need room for twice as many actionpoints"
python -m impact gaps                    # list missing links
uvicorn impact.api:app --port 8000       # REST API, docs at http://localhost:8000/docs
python eval/run_eval.py                  # repeat the benchmark
python -m pytest                         # run the tests
```

**With an LLM:** copy `.env.example` to `.env` and fill in the LLM part. Any server with an OpenAI-style
API should work, including [Ollama](https://ollama.com) on your own computer.

**With Neo4j:** run `docker compose up -d`, set the Neo4j values in `.env`, then run `python -m impact build` again.
`TEST_NEO4J=1 python -m pytest tests/test_graph.py` checks that Neo4j gives the same answers as the default database.

## Results

All numbers come from `python eval/run_eval.py`, without an LLM. Square brackets show 95% bootstrap intervals.

### From change request to affected code and tests

40 requests the system had never been tuned on:

| Method | Precision | Recall | F1 |
|---|---|---|---|
| RAG, one index, top 20 results | 26% | 34% | 0.24 [0.19, 0.30] |
| RAG, best 3 functions + best 3 tests | 36% | 50% | 0.37 [0.32, 0.42] |
| **This project, fully automatic** | **76%** | **70%** | **0.71 [0.60, 0.83]** |
| This project, engineer picks from the top 5 | 88% | 83% | 0.84 [0.74, 0.93] |

The right requirement is ranked first for 52% of requests and is in the top five for 75%. That step causes
all remaining errors: once the requirement is right, the linked code and tests are looked up, not guessed.
This is why the interface asks the engineer to confirm the match.

### Suggesting missing links

For each of 132 requirements, its code links were hidden and then predicted. The answer key is NASA's own trace table.

| Method | Right function first | In the top 5 | MAP |
|---|---|---|---|
| Always guess the most-linked functions | 17% | 45% | 0.26 [0.21, 0.32] |
| Keyword search (BM25) | 39% | 71% | 0.43 [0.37, 0.49] |
| Vector search (MiniLM) | 36% | 76% | 0.46 [0.40, 0.51] |
| Hybrid search | 41% | 74% | 0.47 [0.41, 0.52] |
| Graph neighbours only | **60%** | 86% | **0.65 [0.59, 0.72]** |
| Hybrid search + graph neighbours (used) | 52% | **89%** | 0.61 [0.55, 0.67] |

Using neighbours in the graph helps a lot. Adding text search puts the right function in the top five slightly
more often, but ranks it first less often. The interface shows five suggestions, so the combined version is used.

### Gaps found in the NASA data

- `LC2006` and `SC2000.4` are not listed by any test procedure.
- `LC3002.1.1` and `LC3002.2.1` have no function in the trace table. The top suggestion for both,
  `LC_SampleSingleAP`, is right: the code compares the event count with the limit there (`lc_action.c`, lines 132 and 233).
- The test `sc_resetcds` lists `SC9002` and `SC9002.1`, which are not in the trace table.

### Speed

About 30 ms per request without an LLM, measured on a 2-core Linux machine with the data already loaded.

### An improvement that didn't hold up

Adding context to each requirement (its parent and a short glossary) raised the top-five rate from 40% to 57%
on the first set of requests, which avoid the project's jargon. On a second set, written the way engineers talk,
it *lowered* the rate from 82% to 70%. The final version searches both with and without context and merges the results.
Both sets then counted as development data, so a third, new set was written for the table above.
On that set, the merged version is only slightly better than plain vector search (75% against 72%),
which is too small a difference to be sure of with 40 requests.

## Limits

- The requests were written for this project with the help of an AI assistant, not by NASA engineers.
- In the first table, the correct answer comes from the same links that the graph stores. It shows how much is
  lost by ignoring links, not that the links themselves are complete.
- The quality of LLM-written reports has not been measured. The tests use a fake LLM server to check
  what happens when an LLM invents names, forgets a test or returns broken output.
- The Neo4j version has not been run against a live server yet.
- The call graph comes from text patterns, so calls through function pointers are missed.
- Two small apps are not a whole spacecraft. Larger projects would need a better search step.

## Related work

- [DRILS](https://arxiv.org/pdf/2610.33920): multi-agent impact analysis with a requirement dependency graph
- [Signal search assistant for aerospace V&V](https://ceur-ws.org/Vol-4313/kgmdse-paper7.pdf): multi-agent graph RAG at Airbus
- [MBSE-Graph-RAG](https://doi.org/10.1017/pds.2025.10058): graph RAG for model-based systems engineering

## Data and license

The code is under the MIT license. The NASA files are not included. `python -m impact build` downloads them from
[nasa/LC](https://github.com/nasa/LC) (2.2.0) and [nasa/SC](https://github.com/nasa/SC) (3.1.0), where those versions
are published under the NASA Open Source Agreement. This project is not affiliated with NASA.
