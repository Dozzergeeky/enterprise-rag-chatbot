from __future__ import annotations

import os
from pathlib import Path
import tempfile

import streamlit as st
from dotenv import load_dotenv

from src.enterprise_rag.config import AppConfig
from src.enterprise_rag.llm import format_source
from src.enterprise_rag.rag_pipeline import RagPipeline


load_dotenv()


def _load_streamlit_secrets() -> None:
    """Populate environment variables from Streamlit secrets if present."""
    if not hasattr(st, "secrets"):
        return

    keys = [
        "GEMINI_API_KEY",
        "GEMINI_GENERATION_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        "GEMINI_OUTPUT_DIMENSIONALITY",
        "GEMINI_EMBEDDING_MAX_RETRIES",
        "GEMINI_EMBEDDING_CACHE_PATH",
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "RAG_TOP_K",
        "RAG_MAX_NEW_TOKENS",
    ]

    for key in keys:
        if key in os.environ:
            continue
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])


_load_streamlit_secrets()


st.set_page_config(
    page_title="Enterprise Document Intelligence",
    page_icon="",
    layout="wide",
)


def build_pipeline() -> RagPipeline:
    return RagPipeline(config=AppConfig())


if "pipeline" not in st.session_state:
    st.session_state.pipeline = build_pipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []


st.title("Enterprise Document Intelligence")
st.caption("RAG chatbot for grounded answers from uploaded enterprise documents.")

with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    if st.button("Build index", type="primary", disabled=not uploaded_files):
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = []
            for uploaded_file in uploaded_files:
                path = Path(temp_dir) / uploaded_file.name
                path.write_bytes(uploaded_file.getbuffer())
                paths.append(path)

            with st.spinner("Chunking documents and creating embeddings..."):
                try:
                    chunks = st.session_state.pipeline.ingest(paths)
                except Exception as exc:
                    chunks = 0
                    st.error(str(exc))
        if chunks:
            st.success(f"Indexed {chunks} chunks.")
        else:
            st.error("No readable text was indexed. Try another PDF or upload TXT/DOCX files.")

        for issue in st.session_state.pipeline.last_ingest_errors:
            st.warning(issue)

    st.divider()
    st.subheader("Runtime")
    st.write("Provider: `Gemini`")
    st.write(f"Generation model: `{os.getenv('GEMINI_GENERATION_MODEL', 'gemini-2.5-flash')}`")
    st.write(f"Embedding model: `{os.getenv('GEMINI_EMBEDDING_MODEL', 'gemini-embedding-2')}`")
    st.write(f"Embedding dimensions: `{os.getenv('GEMINI_OUTPUT_DIMENSIONALITY', '768')}`")
    st.write(f"Top K: `{os.getenv('RAG_TOP_K', '4')}`")
    st.write(f"Indexed chunks: `{st.session_state.pipeline.vector_store.size}`")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Ask a question from your uploaded documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.pipeline.vector_store.size == 0:
            answer_text = "Please upload documents and build the index first."
            st.warning(answer_text)
        else:
            with st.spinner("Retrieving relevant context and generating answer..."):
                rag_answer = st.session_state.pipeline.ask(question)
            answer_text = rag_answer.answer
            st.markdown(answer_text)
            st.download_button(
                "Download answer as Markdown",
                data=answer_text,
                file_name="rag-answer.md",
                mime="text/markdown",
            )

            if rag_answer.sources:
                with st.expander("Sources"):
                    for result in rag_answer.sources:
                        st.markdown(f"**{format_source(result)}**")
                        st.markdown(result.chunk.text[:700])

        st.session_state.messages.append({"role": "assistant", "content": answer_text})
