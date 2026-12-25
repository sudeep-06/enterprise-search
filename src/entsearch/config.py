"""Settings for the enterprise search service. All values come from env or .env.

OpenRouter is the only model provider. Embeddings, reranking and answer
generation each resolve to OpenRouter when a key is configured, and to a small
deterministic offline fallback otherwise so the pipeline and tests still run
without network access.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

OFFLINE_PROVIDERS: dict[str, str] = {
    "embedding": "hashing",
    "rerank": "lexical",
    "generation": "extractive",
}

PROVIDER_CHOICES: dict[str, set[str]] = {
    "embedding": {"auto", "openrouter", "hashing"},
    "rerank": {"auto", "openrouter", "lexical"},
    "generation": {"auto", "openrouter", "extractive"},
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenRouter (the only model provider)
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Optional app attribution headers sent to OpenRouter: HTTP-Referer and X-Title.
    openrouter_site_url: str = ""
    openrouter_app_name: str = "Trellis"
    openrouter_timeout_s: float = 90.0
    openrouter_max_retries: int = 4

    # Embeddings
    embedding_provider: str = "auto"  # auto | openrouter | hashing
    embedding_model: str = "openai/text-embedding-3-large"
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
    rerank_provider: str = "auto"  # auto | openrouter | lexical
    rerank_model: str = "cohere/rerank-4-pro"
    rerank_candidates: int = 50

    # Chunking
    chunk_strategy: str = "record"  # fixed | recursive | record
    chunk_size: int = 1200
    chunk_overlap: int = 150
    upload_dir: str = "data/uploads"
    sample_corpus_path: str = "data/sample_docs.jsonl"

    # Generation
    generation_provider: str = "auto"  # auto | openrouter | extractive
    answer_model: str = "openai/gpt-5-mini"
    answer_max_tokens: int = 700
    context_max_chunks: int = 6

    # Evaluation
    judge_model: str = "openai/gpt-5-mini"

    # Access control
    access_policy_path: str = "config/access_policy.json"
    access_tokens: str = ""
    # Fail closed: without tokens, every request is rejected unless this is set on purpose.
    allow_anonymous: bool = False

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self.openrouter_api_key.strip())

    def resolve_provider(self, kind: str) -> str:
        """Resolve `auto` for one of embedding / rerank / generation."""
        if kind not in PROVIDER_CHOICES:
            raise ValueError(f"unknown provider kind: {kind!r}")
        value = str(getattr(self, f"{kind}_provider", "auto")).strip().lower()
        if value not in PROVIDER_CHOICES[kind]:
            allowed = ", ".join(sorted(PROVIDER_CHOICES[kind]))
            raise ValueError(f"{kind}_provider must be one of {allowed}, got {value!r}")
        if value == "auto":
            return "openrouter" if self.has_openrouter_key else OFFLINE_PROVIDERS[kind]
        return value

    @property
    def collections_dir(self) -> Path:
        return Path(self.qdrant_local_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()
