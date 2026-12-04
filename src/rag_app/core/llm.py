from langchain_groq import ChatGroq

from rag_app.config import settings


def get_llm() -> ChatGroq:
    return ChatGroq(
        model=settings.llm_model,
        temperature=0,
        api_key=settings.groq_api_key,
    )