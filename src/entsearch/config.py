"""Settings for the enterprise search service. All values come from env or .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Providers
    openai_api_key: str = ""
    cohere_api_key: str = ""

    # Embeddings
    embedding_provider: str = "auto"  # auto | openai | hashing
    embedding_model: str = "text-embedding-3-large"
    embedding_dim: int = 3072
    embedding_batch_size: int = 64

    # Vector store
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_local_path: str = "data/qdrant"
    qdrant_collection: str = "enterprise_search"

    # Retrieval
    retrieval_mode: str = "hybrid"  # keyword | semantic | hybrid
    top_k: int = 8
    candidate_k: int = 50
    upsert_batch_size: int = 128

    # Reranking
    rerank_provider: str = "auto"  # auto | cohere | lexical
    cohere_rerank_model: str = "rerank-v4.0-pro"
    rerank_candidates: int = 50

    # Chunking
    chunk_strategy: str = "record"  # fixed | recursive | record
    chunk_size: int = 1200
    chunk_overlap: int = 150

    # Generation
    answer_model: str = "gpt-5-mini"
    answer_max_tokens: int = 700
    context_max_chunks: int = 6

    # Access control
    access_policy_path: str = "config/access_policy.json"
    access_tokens: str = ""
    # Fail closed: without tokens, every request is rejected unless this is set on purpose.
    allow_anonymous: bool = False

    @property
    def use_openai(self) -> bool:
        if self.embedding_provider == "hashing":
            return False
        return bool(self.openai_api_key)

    @property
    def use_cohere_rerank(self) -> bool:
        if self.rerank_provider == "lexical":
            return False
        return bool(self.cohere_api_key)

    @property
    def collections_dir(self) -> Path:
        return Path(self.qdrant_local_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()
