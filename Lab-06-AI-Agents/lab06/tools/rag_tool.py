from langchain_core.tools import tool
from lab06.rag.retriever import retrieve_university_context


@tool
def search_university_knowledge(query: str) -> str:
    """Search university handbook information about degree
    programmes, modules, entry requirements and academic
    regulations. Returns relevant passages with sources
    and page numbers."""

    return retrieve_university_context(query)