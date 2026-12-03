from langchain_ollama import ChatOllama
from lab06.config import MODEL_NAME


def get_llm():

    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0
    )

    return llm