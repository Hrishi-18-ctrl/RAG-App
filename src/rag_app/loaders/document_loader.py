from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def load_documents(file_path: str) -> list[Document]:
    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return PyPDFLoader(file_path).load()
    if extension == ".txt":
        return TextLoader(file_path, encoding="utf-8").load()
    if extension == ".docx":
        return Docx2txtLoader(file_path).load()

    raise ValueError(
        f"Unsupported file type '{extension}'. "
        f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )