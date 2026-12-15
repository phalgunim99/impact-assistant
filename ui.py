"""Web interface. Run with: streamlit run ui.py"""
from textwrap import shorten

import streamlit as st

from impact import llm
from impact.agents import ImpactAssistant

EXAMPLES = [
    "We need room for twice as many actionpoints",
    "Treat telemetry as out of date sooner than now",
    "Turning off a relative sequence while it is running should stop it immediately",
]

st.set_page_config(page_title="Change-impact assistant", layout="wide")


@st.cache_resource(show_spinner="Loading the graph and the search index...")
def assistant() -> ImpactAssistant:
    return ImpactAssistant()


@st.cache_data(show_spinner="Working...", max_entries=200)
def analyse(request: str, requirement: str | None = None):
    """Cached, so that clicking around doesn't call the LLM again."""
    return assistant().analyse(request, requirement)


def draw(state) -> str:
    """Graphviz picture of everything the change touches."""
    styles = {
        "req": 'shape=box, style="filled,rounded", fillcolor="#dbeafe", color="#2563eb"',
        "func": 'shape=box, style=filled, fillcolor="#fef3c7", color="#b45309"',
        "guess": 'shape=box, style="filled,dashed", fillcolor="#ffffff", color="#b45309"',
        "test": 'shape=box, style="filled,rounded", fillcolor="#dcfce7", color="#15803d"',
    }
    rid, nodes, edges = state.target["id"], {}, []
    nodes[rid] = styles["req"] + ", penwidth=3"
    for key, style, label in (("parent", "req", "parent"), ("sub_requirements", "req", "part of it"),
                              ("functions", "func", "code"), ("tests", "test", "tested by")):
        for item in state.impact[key]:
            nodes[item["id"]] = styles[style]
            edges.append((item["id"], rid, label) if key == "parent" else (rid, item["id"], label))
    for name in state.suggestions:
        nodes[name] = styles["guess"]
        edges.append((rid, name, "maybe"))
    lines = [f'"{n}" [{s}];' for n, s in nodes.items()]
    lines += [f'"{a}" -> "{b}" [label="{t}"];' for a, b, t in edges]
    return ('digraph { rankdir=LR; bgcolor="transparent"; node [fontname=Helvetica, fontsize=11, fontcolor="#111827"]; '
            'edge [fontname=Helvetica, fontsize=9, color="#6b7280", fontcolor="#6b7280"]; ' + " ".join(lines) + " }")


st.title("What does this change affect?")
st.write("Describe a change in your own words. The assistant finds the requirement, then follows its links "
         "to the code and tests. The data is NASA's open-source Limit Checker (LC) and Stored Command (SC) apps.")

ask_tab, gaps_tab = st.tabs(["Analyse a change", "Missing links"])

with ask_tab:
    st.session_state.setdefault("request", EXAMPLES[0])

    def use(text: str) -> None:
        st.session_state.request = text

    request = st.text_input("Change request", key="request", max_chars=1000)
    for column, text in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        column.button(text, on_click=use, args=(text,), width="stretch")

    if request.strip():
        state = analyse(request)
        texts = {c["id"]: c["text"] for c in state.candidates}
        choice = st.radio("Is this the right requirement? Pick another one if not.", list(texts),
                          index=list(texts).index(state.target["id"]),
                          format_func=lambda i: f"{i}: {shorten(texts[i], 150, placeholder='...')}", key=f"choice-{request}")
        if choice != state.target["id"]:
            state = analyse(request, choice)

        report, picture = st.columns([1, 1], gap="large")
        with report:
            st.subheader("Impact report")
            st.markdown(state.report)
            st.caption(f"Written by: {state.written_by}. "
                       + ("Every name was checked against the graph." if not state.problems
                          else "Check: " + "; ".join(state.problems)))
        with picture:
            st.subheader("Linked items")
            st.graphviz_chart(draw(state), width="stretch")
        with st.expander("What each agent did"):
            st.dataframe(state.steps, hide_index=True, width="stretch")
    if not llm.available():
        st.caption("Running without an LLM. Set LLM_BASE_URL in .env to have one choose the match and write the report.")

with gaps_tab:
    gaps = assistant().gaps()
    st.subheader("Requirements without a test")
    st.dataframe(gaps["untested"], hide_index=True, width="stretch")
    st.subheader("Requirements without linked code")
    st.dataframe([{"id": r["id"], "text": r["text"], "possible matches": ", ".join(r["suggestions"])}
                  for r in gaps["unimplemented"]], hide_index=True, width="stretch")
    st.subheader("Tests that list a requirement that isn't in the trace table")
    st.dataframe([{"test": i["test"], "unknown requirement": i["requirement"]}
                  for i in gaps["unknown_requirements_in_tests"]], hide_index=True, width="stretch")
