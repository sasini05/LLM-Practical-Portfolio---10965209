from lab06.rag.ingest import collection_count
from lab06.rag.hybrid_retrieval import retrieve


def retrieve_university_context(query):

    # Check whether university documents are indexed
    if collection_count() == 0:
        return "No university documents are indexed."

    # Reuse the Lab 05 hybrid retrieval pipeline
    chunks, timings = retrieve(
        query,
        mode="hybrid_rerank",
        top_n=3
    )

    if not chunks:
        return "No relevant university information was retrieved."

    context_parts = []

    # Format each retrieved chunk with source information
    for i, chunk in enumerate(chunks, start=1):

        filename = chunk.metadata.get(
            "filename", "Unknown document"
        )

        page = chunk.page

        context_parts.append(
            f"[Source {i}]\n"
            f"Document: {filename}\n"
            f"Page: {page}\n"
            f"Content: {chunk.text}"
        )

    print("[RAG] Retrieved chunks:", len(chunks))

    print(
        "[RAG] Retrieval time:",
        round(timings["total_ms"] / 1000, 2),
        "seconds"
    )

    return "\n\n".join(context_parts)