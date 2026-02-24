from pydantic import BaseModel, Field
from typing import Literal, Any

Mode = Literal["dense", "bm25", "hybrid"]

class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_indexed: int

class SourceChunk(BaseModel):
    doc_id: str
    filename: str
    chunk_id: int
    score: float
    text: str

class QueryRequest(BaseModel):
    question: str = Field(min_length=2)
    mode: Mode = "hybrid"
    top_k: int | None = None

class QueryResponse(BaseModel):
    answer: str
    mode: Mode
    sources: list[SourceChunk]
    provider: dict[str, Any]
