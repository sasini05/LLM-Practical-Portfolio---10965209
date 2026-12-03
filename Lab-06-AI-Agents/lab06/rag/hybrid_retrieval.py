
"""Hybrid retrieval: BM25 + vector search, RRF fusion, cross-encoder rerank."""

import hashlib
import re
import threading
import time

# pyrefly: ignore[missing-import]
from langchain_core.documents import Document
# pyrefly: ignore[missing-import]
from rank_bm25 import BM25Okapi
# pyrefly: ignore[missing-import]
from sentence_transformers import CrossEncoder

from lab06.rag.ingest import get_vectorstore

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60

MODES = (
    "vector",
    "vector_rerank",
    "bm25",
    "hybrid",
    "hybrid_rerank",
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# Stopwords matter a lot for BM25 here: a question word like "what"
# can appear in only one chunk and dominate the whole ranking.
_STOPWORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been",
    "before", "being", "between", "both", "but", "by", "can",
    "could", "did", "do", "does", "doing", "during", "each",
    "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "me",
    "more", "most", "my", "no", "nor", "not", "of", "on", "once",
    "only", "or", "other", "our", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you",
    "your",
}


def tokenize(text):
    """Lowercase tokens without stopwords; keeps codes like cs201.3."""
    return [
        token
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOPWORDS
    ]


def _chunk_key(text):
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


class Chunk:
    """Retriever-independent chunk used by every pipeline stage."""

    def __init__(self, text, metadata, chunk_id=None):
        self.text = text
        self.metadata = metadata or {}
        self.id = chunk_id or _chunk_key(text)

    def to_document(self):
        return Document(
            page_content=self.text,
            metadata=dict(self.metadata)
        )

    @property
    def page(self):
        return (self.metadata.get("page") or 0) + 1


class BM25Index:
    """In-memory BM25 index over every chunk stored in Chroma."""

    def __init__(self, chunks):
        self.chunks = chunks
        corpus = [tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query, k):
        if self.bm25 is None or not self.chunks:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True
        )

        results = []
        for i in ranked[:k]:
            score = float(scores[i])
            if score <= 0:
                continue
            results.append((self.chunks[i], score))

        return results


_bm25_cache = {
    "count": None,
    "index": None,
}
_bm25_lock = threading.Lock()

_reranker = None
_reranker_lock = threading.Lock()


def get_reranker():
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def _load_chunks(vectorstore):
    data = vectorstore.get(
        include=["documents", "metadatas"]
    )

    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    chunks = []
    for chunk_id, text, metadata in zip(
        ids, documents, metadatas
    ):
        if text:
            chunks.append(
                Chunk(text, metadata, chunk_id=chunk_id)
            )

    return chunks


def get_bm25_index():
    """Build BM25 once; rebuild automatically after new ingestion."""
    vectorstore = get_vectorstore()
    count = vectorstore._collection.count()

    with _bm25_lock:
        if (
            _bm25_cache["index"] is not None
            and _bm25_cache["count"] == count
        ):
            return _bm25_cache["index"]

        chunks = _load_chunks(vectorstore)
        index = BM25Index(chunks)
        _bm25_cache["index"] = index
        _bm25_cache["count"] = count
        return index


def _vector_search(question, k):
    vectorstore = get_vectorstore()

    docs = vectorstore.similarity_search(question, k=k)

    return [
        Chunk(doc.page_content, doc.metadata)
        for doc in docs
    ]


def _bm25_search(question, k):
    index = get_bm25_index()
    return [chunk for chunk, _ in index.search(question, k)]


def reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    """Merge ranked lists with Reciprocal Rank Fusion."""
    fused = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            key = _chunk_key(chunk.text)

            if key not in fused:
                fused[key] = {
                    "chunk": chunk,
                    "score": 0.0
                }

            fused[key]["score"] += 1.0 / (k + rank)

    merged = sorted(
        fused.values(),
        key=lambda item: item["score"],
        reverse=True
    )

    return [item["chunk"] for item in merged]


def _rerank(question, chunks, top_n):
    if not chunks:
        return []

    pairs = [(question, chunk.text) for chunk in chunks]
    scores = get_reranker().predict(pairs)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [chunk for chunk, _ in ranked[:top_n]]


def retrieve(
    question,
    mode="hybrid_rerank",
    top_n=5,
    k_vector=20,
    k_bm25=20,
    fuse_k=20,
):
    """Run one retrieval pipeline.

    Returns (chunks, timings). Every mode is an ablation variant
    so the evaluation script can compare them fairly.
    """
    if mode not in MODES:
        raise ValueError(
            f"Unknown mode {mode!r}. Choose from {MODES}."
        )

    timings = {}
    started = time.perf_counter()

    if mode in ("vector", "vector_rerank"):
        t0 = time.perf_counter()
        vector_chunks = _vector_search(question, k_vector)
        timings["vector_ms"] = (time.perf_counter() - t0) * 1000

        if mode == "vector":
            chunks = vector_chunks[:top_n]
        else:
            t0 = time.perf_counter()
            chunks = _rerank(question, vector_chunks, top_n)
            timings["rerank_ms"] = (
                time.perf_counter() - t0
            ) * 1000

    elif mode == "bm25":
        t0 = time.perf_counter()
        chunks = _bm25_search(question, k_bm25)[:top_n]
        timings["bm25_ms"] = (time.perf_counter() - t0) * 1000

    else:
        t0 = time.perf_counter()
        vector_chunks = _vector_search(question, k_vector)
        timings["vector_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        bm25_chunks = _bm25_search(question, k_bm25)
        timings["bm25_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            [vector_chunks, bm25_chunks]
        )
        timings["fusion_ms"] = (time.perf_counter() - t0) * 1000

        if mode == "hybrid":
            chunks = fused[:top_n]
        else:
            t0 = time.perf_counter()
            chunks = _rerank(question, fused[:fuse_k], top_n)
            timings["rerank_ms"] = (
                time.perf_counter() - t0
            ) * 1000

    timings["total_ms"] = (time.perf_counter() - started) * 1000
    return chunks, timings
