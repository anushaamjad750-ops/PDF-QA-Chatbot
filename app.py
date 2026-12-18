import tempfile
import uuid

import chromadb
import streamlit as st

from bot import read_pdf, make_chunks, search, answer_question

st.set_page_config(page_title="PDF Q&A Bot", page_icon="📄")
st.title("📄 Chat with Your PDF")
st.write("Upload a PDF, ask a question, and get an answer with the page number.")

uploaded = st.file_uploader("Upload a PDF", type="pdf")
last_page = st.number_input("Use only up to page (0 = all pages)", min_value=0, value=0, step=1)

if uploaded is not None:
    key = f"{uploaded.name}-{last_page}"
    if st.session_state.get("indexed_key") != key:
        with st.spinner("Reading and indexing your PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                path = tmp.name
            pages = read_pdf(path)
            if last_page > 0:
                pages = [p for p in pages if p["page"] <= last_page]
            chunks = make_chunks(pages)
            client = chromadb.EphemeralClient()
            collection = client.create_collection("c" + uuid.uuid4().hex)
            collection.add(
                ids=[f"chunk_{i}" for i in range(len(chunks))],
                documents=[c["text"] for c in chunks],
                metadatas=[{"page": c["page"]} for c in chunks],
            )
            st.session_state["collection"] = collection
            st.session_state["indexed_key"] = key
            st.session_state["num_chunks"] = len(chunks)
    st.success(f"Ready! {st.session_state['num_chunks']} chunks indexed.")

    question = st.text_input("Ask a question about your PDF")
    if question:
        with st.spinner("Thinking..."):
            found = search(st.session_state["collection"], question)
            answer = answer_question(question, found)
        st.subheader("Answer")
        st.write(answer)
        with st.expander("Sources used"):
            for r in found:
                st.markdown(f"**Page {r['page']}**")
                st.write(r["text"])
else:
    st.info("Please upload a PDF to start.")