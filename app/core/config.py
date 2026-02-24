from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "dev"
    app_name: str = "RAG Knowledge Assistant"
    log_level: str = "INFO"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

    llm_provider: str = "auto"           # auto|openai|mock
    embeddings_provider: str = "auto"    # auto|openai|fastembed

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    top_k: int = 6
    hybrid_alpha: float = 0.6
    chunk_size: int = 900
    chunk_overlap: int = 120
    max_context_chars: int = 6000

settings = Settings()
