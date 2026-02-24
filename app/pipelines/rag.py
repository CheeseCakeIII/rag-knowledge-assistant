from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import hashlib

from loguru import logger
from qdrant_client.http import models as qm

from app.core.config import settings
from app.core.qdrant import get_qdrant
from app.llm.embeddings import get_embeddings
from app.llm.chat import get_chat_llm
from app.llm.providers import provider_info
from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid import fuse_scores
from app.utils.text import simple_chunk

COLLECTION = "rag_chunks_v1"


@dataclass
class IndexedDoc:
    doc_id: str
    filename: str
    chunk_texts: List[str]
    point_ids: List[int]
    bm25: BM25Index


class RAGService:
    def __init__(self) -> None:
        self.qdrant = get_qdrant()
        self.emb = get_embeddings()
        self.llm = get_chat_llm()

        # In-memory per-doc BM25 (ok for portfolio/demo)
        self._bm25_by_doc: Dict[str, BM25Index] = {}
        self._filename_by_doc: Dict[str, str] = {}

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create collection if missing; recreate if vector dim changed."""
        v = self.emb.embed(["hello world"])[0]
        expected_size = len(v)

        try:
            info = self.qdrant.get_collection(COLLECTION)
            # Try to read size from collection config (structure differs slightly between versions)
            actual_size = None
            try:
                # common path in recent qdrant-client
                actual_size = info.config.params.vectors.size  # type: ignore[attr-defined]
            except Exception:
                try:
                    # alternative path
                    actual_size = info.config.params.vectors_config.size  # type: ignore[attr-defined]
                except Exception:
                    actual_size = None

            if actual_size is not None and int(actual_size) != int(expected_size):
                logger.warning(
                    f"Qdrant collection '{COLLECTION}' vector size mismatch: "
                    f"existing={actual_size}, expected={expected_size}. Recreating collection."
                )
                self.qdrant.recreate_collection(
                    collection_name=COLLECTION,
                    vectors_config=qm.VectorParams(size=expected_size, distance=qm.Distance.COSINE),
                )
            return
        except Exception:
            pass

        logger.info(f"Creating Qdrant collection {COLLECTION} (vector_size={expected_size})")
        self.qdrant.recreate_collection(
            collection_name=COLLECTION,
            vectors_config=qm.VectorParams(size=expected_size, distance=qm.Distance.COSINE),
        )

    def _doc_id(self, filename: str, data: bytes) -> str:
        h = hashlib.sha256()
        h.update(filename.encode("utf-8", errors="ignore"))
        h.update(b"::")
        h.update(data)
        return h.hexdigest()[:24]

    def _make_point_id(self, doc_id: str, chunk_id: int) -> int:
        # stable deterministic point id (int32-ish)
        return int(hashlib.sha1(f"{doc_id}:{chunk_id}".encode()).hexdigest()[:12], 16) % (2**31 - 1)

    def ingest(self, filename: str, text: str, raw_bytes: bytes) -> tuple[str, int]:
        doc_id = self._doc_id(filename, raw_bytes)
        chunks = simple_chunk(text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            return doc_id, 0

        vecs = self.emb.embed(chunks)

        points: List[qm.PointStruct] = []
        point_ids: List[int] = []

        for chunk_id, (chunk, vec) in enumerate(zip(chunks, vecs)):
            pid = self._make_point_id(doc_id, chunk_id)
            point_ids.append(pid)
            points.append(
                qm.PointStruct(
                    id=pid,
                    vector=vec,
                    payload={
                        "doc_id": doc_id,
                        "filename": filename,
                        "chunk_id": chunk_id,
                        "point_id": pid,
                        "text": chunk,
                    },
                )
            )

        # upsert
        self.qdrant.upsert(collection_name=COLLECTION, points=points)

        # Build BM25 index for this doc (in-memory). IMPORTANT: use point_ids as identifiers.
        bm25 = BM25Index.build(chunk_ids=point_ids, texts=chunks)
        self._bm25_by_doc[doc_id] = bm25
        self._filename_by_doc[doc_id] = filename

        return doc_id, len(chunks)

    def list_docs(self) -> list[dict]:
        return [{"doc_id": d, "filename": f} for d, f in self._filename_by_doc.items()]

    def _dense_search(self, question: str, top_k: int) -> list[tuple[int, float, dict]]:
        qvec = self.emb.embed([question])[0]

        # qdrant-client compatibility layer:
        if hasattr(self.qdrant, "search"):
            hits = self.qdrant.search(
                collection_name=COLLECTION,
                query_vector=qvec,
                limit=top_k,
                with_payload=True,
            )
        elif hasattr(self.qdrant, "search_points"):
            res = self.qdrant.search_points(
                collection_name=COLLECTION,
                query_vector=qvec,
                limit=top_k,
                with_payload=True,
            )
            hits = res.points if hasattr(res, "points") else res
        elif hasattr(self.qdrant, "query_points"):
            res = self.qdrant.query_points(
                collection_name=COLLECTION,
                query=qvec,
                limit=top_k,
                with_payload=True,
            )
            hits = res.points
        else:
            raise RuntimeError("Unsupported qdrant-client version: no search/search_points/query_points")

        out: list[tuple[int, float, dict]] = []
        for h in hits:
            payload = getattr(h, "payload", None) or {}
            score = float(getattr(h, "score", 0.0))
            # Use point id as the unique key (NOT chunk_id)
            pid = int(payload.get("point_id") or getattr(h, "id", -1))
            out.append((pid, score, payload))
        return out

    def _bm25_search(self, doc_id: str, question: str, top_k: int) -> list[tuple[int, float]]:
        idx = self._bm25_by_doc.get(doc_id)
        if not idx:
            return []
        return idx.search(question, top_k)

    def _retrieve_payload_by_point_id(self, point_id: int) -> dict | None:
        # try retrieve if available
        if hasattr(self.qdrant, "retrieve"):
            pts = self.qdrant.retrieve(
                collection_name=COLLECTION,
                ids=[point_id],
                with_payload=True,
                with_vectors=False,
            )
            if pts:
                return pts[0].payload or {}
        # fallback: scroll by payload field
        flt = qm.Filter(
            must=[qm.FieldCondition(key="point_id", match=qm.MatchValue(value=int(point_id)))]
        )
        pts, _ = self.qdrant.scroll(
            collection_name=COLLECTION,
            scroll_filter=flt,
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        if pts:
            return pts[0].payload or {}
        return None

    def query(self, question: str, mode: str, top_k: int | None = None):
        k = top_k or settings.top_k

        dense_hits = self._dense_search(question, top_k=max(k, 8))
        dense_pairs = [(pid, score) for pid, score, _ in dense_hits]

        bm25_pairs_all: list[tuple[int, float]] = []
        docs = list(self._bm25_by_doc.keys())
        per_doc_k = max(1, k // max(1, len(docs)))

        for doc_id in docs:
            bm25_pairs_all.extend(self._bm25_search(doc_id, question, per_doc_k))

        if mode == "dense":
            fused = dense_pairs[:k]
        elif mode == "bm25":
            bm25_pairs_all.sort(key=lambda x: x[1], reverse=True)
            fused = bm25_pairs_all[:k]
        else:
            fused = fuse_scores(dense_pairs, bm25_pairs_all, alpha=settings.hybrid_alpha)[:k]

        # Index dense payloads by point_id
        by_pid: Dict[int, dict] = {}
        for pid, _score, payload in dense_hits:
            by_pid[pid] = payload

        sources: list[dict[str, Any]] = []
        for pid, score in fused:
            payload = by_pid.get(pid)
            if not payload:
                payload = self._retrieve_payload_by_point_id(int(pid))
            if not payload:
                continue

            sources.append(
                {
                    "doc_id": payload.get("doc_id", ""),
                    "filename": payload.get("filename", ""),
                    "chunk_id": int(payload.get("chunk_id", -1)),
                    "score": float(score),
                    "text": payload.get("text", ""),
                }
            )

        # build context window
        context_parts: list[str] = []
        total = 0
        for s in sources:
            piece = f"[{s['filename']}#chunk{s['chunk_id']}] {s['text']}"
            if total + len(piece) > settings.max_context_chars:
                break
            context_parts.append(piece)
            total += len(piece)

        context = "\n\n".join(context_parts)

        answer = self.llm.answer(question, context) if context else (
            "Недостаточно контекста: загрузите документ(ы) и попробуйте снова."
        )

        pi = provider_info()
        return answer, sources, {"llm": pi.llm, "embeddings": pi.embeddings, "openai_enabled": pi.openai_enabled}
