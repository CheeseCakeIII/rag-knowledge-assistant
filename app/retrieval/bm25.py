from __future__ import annotations
from dataclasses import dataclass
from rank_bm25 import BM25Okapi
import re

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Zа-яА-Я0-9]+", text.lower())

@dataclass
class BM25Index:
    chunk_ids: list[int]
    bm25: BM25Okapi
    texts: list[str]

    @classmethod
    def build(cls, chunk_ids: list[int], texts: list[str]) -> "BM25Index":
        tokenized = [tokenize(t) for t in texts]
        return cls(chunk_ids=chunk_ids, bm25=BM25Okapi(tokenized), texts=texts)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        pairs = list(zip(self.chunk_ids, scores))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]
