from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    standalone_question: str
    session_id: str | None = None


class IngestResponse(BaseModel):
    filename: str
    chunks_ingested: int