import streamlit as st
from pathlib import Path
from rag import ingest_uploaded_pdfs, answer_question, load_index, save_index

st.set_page_config(page_title="Policy & Contract Q&A", page_icon="📄", layout="wide")
st.title("📄 Policy & Contract Q&A")
st.caption("Ask questions about uploaded policies and contracts. Answers are grounded in retrieved passages and include page citations.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
    if st.button("Ingest / rebuild index", type="primary", disabled=not uploads):
        with st.spinner("Parsing, chunking and embedding PDFs locally..."):
            chunks, index = ingest_uploaded_pdfs(uploads)
            save_index(chunks, index)
            st.session_state["chunks"] = chunks
            st.session_state["index"] = index
        st.success(f"Indexed {len(chunks)} passages from {len(uploads)} PDF(s).")
    st.divider()
    st.caption("Embedding model: sentence-transformers/all-MiniLM-L6-v2")
    st.caption("Generation: local Ollama model (configurable in .env).")

if "chunks" not in st.session_state:
    loaded = load_index()
    if loaded:
        st.session_state["chunks"], st.session_state["index"] = loaded

if "messages" not in st.session_state:
    st.session_state.messages = []

left, right = st.columns([1.6, 1])
with left:
    st.subheader("Ask a question")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("View source passages"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['source']} — page {s['page']}**")
                        st.write(s["text"])
    prompt = st.chat_input("Ask about the uploaded documents...")
    if prompt:
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        if "chunks" not in st.session_state or not st.session_state["chunks"]:
            result={"answer":"Not found in document.","sources":[]}
        else:
            with st.spinner("Searching documents and checking evidence..."):
                result=answer_question(prompt, st.session_state["chunks"], st.session_state["index"])
        st.session_state.messages.append({"role":"assistant","content":result["answer"],"sources":result["sources"]})
        with st.chat_message("assistant"):
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("View source passages", expanded=True):
                    for s in result["sources"]:
                        st.markdown(f"**{s['source']} — page {s['page']}**")
                        st.write(s["text"])
        st.rerun()

with right:
    st.subheader("Indexed passages")
    if "chunks" in st.session_state:
        st.metric("Passages", len(st.session_state["chunks"]))
        names=sorted(set(c["source"] for c in st.session_state["chunks"]))
        for name in names:
            st.write("•", name)
    else:
        st.info("Upload one or more PDFs and click **Ingest / rebuild index**.")
    st.warning("For legal or HR decisions, verify the cited original document. This prototype is not legal advice.")
