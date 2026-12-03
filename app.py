"""Part E4 - the care console: a small Streamlit app over the guard and the selected retrieval configuration.

Run locally:  streamlit run app.py      Tests:  pytest -q tests/test_app.py
Offline: no key and no network. Nothing here publishes the app anywhere.
"""
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ChunkStore, answer, load_choice, load_kb


@st.cache_resource
def get_store_and_config():
    """Build the chunk store once per server process, using the configuration chosen in rag_choice.json."""
    choice = load_choice()
    return ChunkStore(load_kb(), choice["strategy"]), choice


st.title("Care desk assistant")
st.caption("Answers come only from the help-centre articles. Questions are checked by a guard first.")

if "history" not in st.session_state:
    st.session_state.history = []

store, choice = get_store_and_config()
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: %s" % decision)
        outcome = "blocked: %s" % decision
    else:
        reply = answer(store, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "not answered"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in st.session_state.history:
    st.sidebar.markdown("%s  \n*%s*" % (item["question"] or "(empty)", item["outcome"]))
    st.sidebar.divider()
