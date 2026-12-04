import hashlib

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.config import settings
from rag_app.loaders.document_loader import load_documents


class EmptyDocumentError(ValueError):
    """Raised when a file contains no extractable text."""


class IngestionService:
    def __init__(self, vector_store: Chroma) -> None:
        self.vector_store = vector_store
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def ingest(self, file_path: str) -> int:
        documents = load_documents(file_path)
        chunks = self.splitter.split_documents(documents)
        if not chunks:
            raise EmptyDocumentError(
                f"No extractable text found in '{file_path}'. "
                "It may be empty or a scanned/image-only file."
            )

        self.vector_store.delete(where={"source": file_path})
            
        ids = [
            self._chunk_id(chunk.metadata["source"], chunk.page_content, i)
            for i, chunk in enumerate(chunks)
        ]
        self.vector_store.add_documents(chunks, ids=ids)
        return len(chunks)

    

    @staticmethod
    def _chunk_id(source: str, content: str, index: int) -> str:
        return hashlib.sha256(f"{source}:{index}:{content}".encode("utf-8")).hexdigest()