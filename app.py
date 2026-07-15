"""
Streamlit front-end for the Notes Q&A Agent.

Run with: streamlit run app.py
"""

import tempfile
from pathlib import Path

import streamlit as st

from ingestion import ingest_file, notes_count, clear_notes
from agent import ask_agent

st.set_page_config(page_title="Notes Q&A Agent", page_icon="📚")
st.title("📚 Notes Q&A Agent")
st.caption("Upload your notes, then ask questions. The agent decides when and how to search.")

# --- Session state setup ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": ..., "content": ...}
if "display_history" not in st.session_state:
    st.session_state.display_history = []  # what we show in the UI (includes sources)

# --- Sidebar: upload + knowledge base status ---
with st.sidebar:
    st.header("Your Notes")

    uploaded_files = st.file_uploader(
        "Upload PDF or text files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for f in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix) as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            try:
                n_chunks = ingest_file(tmp_path, source_name=f.name)
                st.success(f"✅ {f.name}: {n_chunks} chunks indexed")
            except ValueError as e:
                st.error(f"❌ {f.name}: {e}")

    st.divider()
    st.metric("Chunks in knowledge base", notes_count())

    if st.button("🗑️ Clear all notes"):
        clear_notes()
        st.session_state.chat_history = []
        st.session_state.display_history = []
        st.rerun()

# --- Main chat area ---
if notes_count() == 0:
    st.info("Upload some notes in the sidebar to get started.")
else:
    # Replay previous messages
    for msg in st.session_state.display_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tool_calls"):
                with st.expander("🔍 Agent's search steps"):
                    for q in msg["tool_calls"]:
                        st.write(f"- Searched: *{q}*")
            if msg.get("sources"):
                st.caption(f"Sources: {', '.join(msg['sources'])}")

    question = st.chat_input("Ask something about your notes...")
    if question:
        st.session_state.display_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = ask_agent(question, chat_history=st.session_state.chat_history)
            st.markdown(result["answer"])
            if result["tool_calls"]:
                with st.expander("🔍 Agent's search steps"):
                    for q in result["tool_calls"]:
                        st.write(f"- Searched: *{q}*")
            if result["sources"]:
                st.caption(f"Sources: {', '.join(result['sources'])}")

        # Update both the model's chat history and the display history
        st.session_state.chat_history.append({"role": "user", "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": result["answer"]})
        st.session_state.display_history.append({
            "role": "assistant",
            "content": result["answer"],
            "tool_calls": result["tool_calls"],
            "sources": result["sources"],
        })
