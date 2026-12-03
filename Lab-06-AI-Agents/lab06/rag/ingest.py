
from pathlib import Path
import hashlib
import re

# pyrefly: ignore[missing-import]
from langchain_community.document_loaders import PyMuPDFLoader
# pyrefly: ignore[missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore[missing-import]
from langchain_ollama import OllamaEmbeddings
# pyrefly: ignore[missing-import]
from langchain_chroma import Chroma

from lab06.config import (
    KNOWLEDGE_BASE_DIR,
    VECTOR_STORE_DIR,
    RAG_COLLECTION,
    EMBEDDING_MODEL
)

DATA_DIR = KNOWLEDGE_BASE_DIR
DB_PATH = VECTOR_STORE_DIR
COLLECTION = RAG_COLLECTION

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_vectorstore():

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )


def _clean_filename(name):
    """Return a filesystem-safe version of a filename."""
    return re.sub(r"[^a-zA-Z0-9._-]", "_", Path(name).name)


def _display_name(saved_name):
    """Strip the hash prefix that ingest adds to stored files."""
    return re.sub(r"^[0-9a-f]{12}_", "", saved_name)


def _is_indexed(vectorstore, file_hash):
    """Check whether any chunk with this content hash is indexed."""
    try:
        existing = vectorstore.get(
            where={"file_hash": file_hash},
            limit=1
        )
        return bool(existing["ids"])
    except Exception:
        return False


def _index_file(pdf_path, file_hash, filename, vectorstore):
    """Load, split and index a PDF that already exists on disk."""
    loader = PyMuPDFLoader(str(pdf_path))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No extractable text found in PDF.")

    # Attach source information to every chunk
    for chunk in chunks:
        chunk.metadata["file_hash"] = file_hash
        chunk.metadata["filename"] = filename
        chunk.metadata["source"] = pdf_path.name

    # Stable IDs prevent duplicate entries
    chunk_ids = [
        f"{file_hash}_{i}"
        for i in range(len(chunks))
    ]

    vectorstore.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    return len(chunks)


def ingest_pdf(uploaded_file):
    """Save and index a PDF uploaded through Streamlit."""

    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    # Use a content hash to identify duplicate documents
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Clean the original filename
    filename = _clean_filename(uploaded_file.name)

    # Unique filename avoids overwriting other PDFs
    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()

    # Check whether this exact PDF has already been indexed
    if _is_indexed(vectorstore, file_hash):
        return f"Already indexed: {filename}"

    # Save PDF to data folder
    pdf_path.write_bytes(pdf_bytes)

    try:
        chunk_count = _index_file(
            pdf_path, file_hash, filename, vectorstore
        )
        return (
            f"Successfully indexed {filename} "
            f"({chunk_count} chunks)"
        )

    except Exception:
        # Remove any partially indexed chunks
        partial = vectorstore.get(
            where={"file_hash": file_hash}
        )
        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])

        # Remove PDF if ingestion failed
        pdf_path.unlink(missing_ok=True)
        raise


def sync_data_folder():
    """Index every PDF in the data folder that is not indexed yet.

    This catches PDFs that were copied into data/ manually, which
    previously showed up in the sidebar but were never searchable.
    """
    vectorstore = get_vectorstore()

    results = {
        "indexed": [],
        "skipped": [],
        "failed": []
    }

    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        display_name = _display_name(pdf_path.name)

        try:
            file_hash = hashlib.sha256(
                pdf_path.read_bytes()
            ).hexdigest()

            if _is_indexed(vectorstore, file_hash):
                results["skipped"].append(display_name)
                continue

            chunk_count = _index_file(
                pdf_path, file_hash, display_name, vectorstore
            )
            results["indexed"].append(
                (display_name, chunk_count)
            )

        except Exception as e:
            results["failed"].append(
                (display_name, str(e))
            )

    return results


def indexed_documents():
    """Return {filename: chunk_count} for indexed documents."""
    vectorstore = get_vectorstore()

    data = vectorstore.get(include=["metadatas"])
    counts = {}

    for metadata in data.get("metadatas") or []:
        filename = (metadata or {}).get(
            "filename", "Unknown document"
        )
        counts[filename] = counts.get(filename, 0) + 1

    return dict(sorted(counts.items()))


def collection_count():
    """Total number of indexed chunks."""
    return get_vectorstore()._collection.count()


def list_documents():
    """Return the PDFs stored in the data folder."""
    return sorted(DATA_DIR.glob("*.pdf"))
