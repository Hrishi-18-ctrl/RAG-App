from langchain_huggingface import HuggingFaceEmbeddings

from rag_app.config import settings


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)