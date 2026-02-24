from __future__ import annotations
from dataclasses import dataclass
from app.core.config import settings

@dataclass
class ProviderInfo:
    llm: str
    embeddings: str
    openai_enabled: bool

def openai_available() -> bool:
    return bool(settings.openai_api_key and settings.openai_api_key.strip())

def resolve_llm_provider() -> str:
    p = settings.llm_provider.lower()
    if p == "auto":
        return "openai" if openai_available() else "mock"
    if p in ("openai", "mock"):
        return p
    return "mock"

def resolve_embeddings_provider() -> str:
    p = settings.embeddings_provider.lower()
    if p == "auto":
        return "openai" if openai_available() else "fastembed"
    if p in ("openai", "fastembed"):
        return p
    return "fastembed"

def provider_info() -> ProviderInfo:
    llm = resolve_llm_provider()
    emb = resolve_embeddings_provider()
    return ProviderInfo(llm=llm, embeddings=emb, openai_enabled=openai_available())
