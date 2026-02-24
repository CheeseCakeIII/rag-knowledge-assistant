from __future__ import annotations
from fastapi import APIRouter, UploadFile, File, HTTPException
from loguru import logger

from app.schemas.models import IngestResponse, QueryRequest, QueryResponse, SourceChunk
from app.ingestion.parsers import parse_bytes
from app.pipelines.rag import RAGService

router = APIRouter()

rag = RAGService()

@router.get("/health")
def health():
    return {"status": "ok"}

@router.get("/docs")
def docs():
    return {"docs": rag.list_docs()}

@router.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    text = parse_bytes(file.filename or "uploaded.txt", data)
    if not text:
        raise HTTPException(status_code=400, detail="Could not parse text from file (try .txt/.md)")
    doc_id, n = rag.ingest(file.filename or "uploaded.txt", text, data)
    logger.info(f"Ingested doc_id={doc_id} chunks={n} filename={file.filename}")
    return IngestResponse(doc_id=doc_id, filename=file.filename or "uploaded.txt", chunks_indexed=n)

@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    top_k = req.top_k
    answer, sources, provider = rag.query(req.question, req.mode, top_k=top_k)
    return QueryResponse(
        answer=answer,
        mode=req.mode,
        sources=[SourceChunk(**s) for s in sources],
        provider=provider,
    )
