
import re

import streamlit as st

from ingest import (
    collection_count,
    indexed_documents,
    ingest_pdf,
    list_documents,
    sync_data_folder,
)
from rag_pipeline import ask_university

st.set_page_config(
    page_title="University AI Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 University AI Assistant")
st.caption("Document-based University Knowledge System")

# Index any PDFs sitting in data/ that were never processed.
# This runs once per browser session so manually copied PDFs
# become searchable instead of silently being ignored.
if "sync_summary" not in st.session_state:
    with st.spinner("Preparing knowledge base..."):
        st.session_state.sync_summary = sync_data_folder()

sync_summary = st.session_state.sync_summary

# Sidebar: Document management
with st.sidebar:
    st.header("📚 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload university PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", type="primary"):
        if uploaded_files:
            progress = st.progress(0)

            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):
                        message = ingest_pdf(uploaded_file)
                    st.success(message)

                except Exception as e:
                    st.error(
                        f"Failed: {uploaded_file.name} - {e}"
                    )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )
        else:
            st.warning("Please select PDF files first.")

    st.divider()
    st.subheader("Index Status")

    documents = list_documents()
    indexed = indexed_documents()
    chunk_total = collection_count()

    st.write(f"Stored PDF files: {len(documents)}")
    st.write(f"Indexed documents: {len(indexed)}")
    st.write(f"Indexed chunks: {chunk_total}")

    st.divider()
    st.subheader("Retrieval Mode")

    retrieval_modes = {
        "Hybrid + Rerank": "hybrid_rerank",
        "Hybrid (RRF)": "hybrid",
        "Vector only": "vector",
        "Vector + Rerank": "vector_rerank",
        "BM25 only": "bm25",
    }

    mode_label = st.selectbox(
        "Pipeline",
        list(retrieval_modes),
        index=0,
        help=(
            "These are the Group 1 ablation variants. "
            "Keep Hybrid + Rerank for normal use."
        ),
    )
    retrieval_mode = retrieval_modes[mode_label]

    if indexed:
        for name, chunks in indexed.items():
            st.write(f"✅ {name} ({chunks} chunks)")
    else:
        st.warning("Nothing is indexed yet.")

    # A stored file is unindexed if its display name is absent
    unindexed_files = [
        doc for doc in documents
        if re.sub(r"^[0-9a-f]{12}_", "", doc.name) not in indexed
    ]

    if unindexed_files:
        st.info(
            f"{len(unindexed_files)} stored PDF(s) are not "
            "indexed yet."
        )

        if st.button("Index stored PDFs"):
            with st.spinner("Indexing stored PDFs..."):
                st.session_state.sync_summary = sync_data_folder()
            st.rerun()

    if sync_summary.get("indexed"):
        for name, chunks in sync_summary["indexed"]:
            st.success(f"Indexed {name} ({chunks} chunks)")

    if sync_summary.get("failed"):
        for name, error in sync_summary["failed"]:
            st.error(f"Failed {name}: {error}")


# Chat interface
st.header("💬 Ask the University Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("mode"):
            st.caption(f"Retrieval mode: {message['mode']}")

        if message.get("sources"):
            with st.expander("View Retrieved Sources"):
                for i, source in enumerate(
                    message["sources"], start=1
                ):
                    st.write(
                        f"[Source {i}] "
                        f"{source['document']} "
                        f"— Page {source['page']}"
                    )

question = st.chat_input(
    "Ask a question about the university..."
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching university documents..."):
            try:
                result = ask_university(
                    question,
                    mode=retrieval_mode
                )

                st.markdown(result["answer"])

                timings = result.get("timings", {})
                st.caption(
                    f"Retrieval mode: {result['mode']} · "
                    f"Retrieval {timings.get('total_ms', 0) - timings.get('generation_ms', 0):.0f} ms · "
                    f"Generation {timings.get('generation_ms', 0):.0f} ms"
                )

                if result["sources"]:
                    with st.expander("View Retrieved Sources"):
                        for i, source in enumerate(
                            result["sources"], start=1
                        ):
                            st.write(
                                f"[Source {i}] "
                                f"{source['document']} "
                                f"— Page {source['page']}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "mode": result["mode"]
                })

            except Exception as e:
                st.error(f"Error: {e}")
