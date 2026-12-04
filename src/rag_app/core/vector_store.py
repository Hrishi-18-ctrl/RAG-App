from langchain_chroma import Chroma

from rag_app.config import settings
from rag_app.core.embeddings import get_embeddings


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_path,
    )