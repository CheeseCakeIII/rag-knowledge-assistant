from __future__ import annotations
from typing import List
from app.llm.providers import resolve_embeddings_provider
from app.core.config import settings

class Embeddings:
    def embed(self, texts: List[str]) -> List[list[float]]:
        raise NotImplementedError

class FastEmbedEmbeddings(Embeddings):
    def __init__(self) -> None:
        from fastembed import TextEmbedding
        # small + fast + decent quality
        self.model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    def embed(self, texts: List[str]) -> List[list[float]]:
        return [vec.tolist() for vec in self.model.embed(texts)]

class OpenAIEmbeddings(Embeddings):
    def __init__(self) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embedding_model

    def embed(self, texts: List[str]) -> List[list[float]]:
        # OpenAI embedding endpoint expects list of strings
        resp = self.client.embeddings.create(model=self.model, input=texts)
        # preserve order
        return [d.embedding for d in resp.data]

def get_embeddings() -> Embeddings:
    p = resolve_embeddings_provider()
    if p == "openai":
        return OpenAIEmbeddings()
    return FastEmbedEmbeddings()
