from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from rag_app.api.schemas import AskRequest, AskResponse, IngestResponse
from rag_app.core.llm import get_llm
from rag_app.core.vector_store import get_vector_store
from rag_app.loaders.document_loader import SUPPORTED_EXTENSIONS
from rag_app.services.ingestion_service import IngestionService , EmptyDocumentError
from rag_app.services.rag_service import RagService
from rag_app.services.chat_history import ChatHistoryStore
from fastapi.responses import StreamingResponse

DATA_DIR = Path("data")

router = APIRouter()


@lru_cache
def get_rag_service() -> RagService:
    return RagService(get_vector_store(), get_llm())


@lru_cache
def get_ingestion_service() -> IngestionService:
    return IngestionService(get_vector_store())


@lru_cache
def get_history_store() -> ChatHistoryStore:
    return ChatHistoryStore()


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    service: RagService = Depends(get_rag_service),
    history_store: ChatHistoryStore = Depends(get_history_store),
) -> AskResponse:
    history = history_store.get(request.session_id) if request.session_id else []
    result = service.ask(request.question, history)

    if request.session_id:
        history_store.add_turn(request.session_id, request.question, result["answer"])

    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        standalone_question=result["standalone_question"],
        session_id=request.session_id,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest(
    file: UploadFile,
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{extension}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    DATA_DIR.mkdir(exist_ok=True)
    saved_path = DATA_DIR / filename
    saved_path.write_bytes(file.file.read())

    try:
        chunks = service.ingest(str(saved_path))
    except EmptyDocumentError as error:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(error)) from error

    return IngestResponse(filename=filename, chunks_ingested=chunks)



@router.post("/ask/stream")
def ask_stream(
    request: AskRequest,
    service: RagService = Depends(get_rag_service),
    history_store: ChatHistoryStore = Depends(get_history_store),
) -> StreamingResponse:
    history = history_store.get(request.session_id) if request.session_id else []

    def token_generator():
        parts = []
        for token in service.stream(request.question, history):
            parts.append(token)
            yield token
        if request.session_id:
            history_store.add_turn(
                request.session_id, request.question, "".join(parts)
            )

    return StreamingResponse(token_generator(), media_type="text/plain")