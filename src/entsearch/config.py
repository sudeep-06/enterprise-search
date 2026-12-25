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

LLM_PROVIDERS: tuple[str, ...] = ("openrouter", "openai", "google", "anthropic", "custom")

DEFAULT_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
    "anthropic": "https://api.anthropic.com/v1",
    "custom": "",
}

DEFAULT_CHAT_MODELS: dict[str, str] = {
    "openrouter": "openai/gpt-5-mini",
    "openai": "gpt-4o-mini",
    "google": "gemini-2.5-flash",
    "anthropic": "claude-3-5-sonnet-latest",
    "custom": "gpt-4o-mini",
}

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

    # Active LLM provider: auto | openrouter | openai | google | anthropic | custom
    llm_provider: str = "auto"

    # OpenRouter
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Optional app attribution headers sent to OpenRouter: HTTP-Referer and X-Title.
    openrouter_site_url: str = ""
    openrouter_app_name: str = "Trellis"
    openrouter_timeout_s: float = 90.0
    openrouter_max_retries: int = 4

    # OpenAI
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    # Google Gemini (OpenAI-compatible endpoint)
    google_api_key: str = ""
    google_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    # Anthropic Claude
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"

    # Custom OpenAI-compatible provider (Groq, Ollama, vLLM, Together, etc.)
    custom_api_key: str = ""
    custom_base_url: str = ""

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

    def _key_for(self, provider: str) -> str:
        return str(getattr(self, f"{provider}_api_key", "") or "").strip()

    def _base_url_for(self, provider: str) -> str:
        configured = str(getattr(self, f"{provider}_base_url", "") or "").strip()
        return configured or DEFAULT_BASE_URLS.get(provider, "")

    @property
    def active_llm_provider(self) -> str:
        """Resolve the active LLM provider name, or 'offline' if no key is configured."""
        choice = (self.llm_provider or "auto").strip().lower()
        if choice in LLM_PROVIDERS:
            return choice if self._key_for(choice) else "offline"
        for candidate in LLM_PROVIDERS:
            if self._key_for(candidate):
                return candidate
        return "offline"

    @property
    def active_api_key(self) -> str:
        provider = self.active_llm_provider
        return self._key_for(provider) if provider in LLM_PROVIDERS else ""

    @property
    def active_base_url(self) -> str:
        provider = self.active_llm_provider
        return self._base_url_for(provider) if provider in LLM_PROVIDERS else ""

    @property
    def has_openrouter_key(self) -> bool:
        """True when any configured LLM provider has an API key (kept for backwards compatibility)."""
        return self.active_llm_provider != "offline"

    @property
    def has_api_key(self) -> bool:
        return self.active_llm_provider != "offline"

    def resolve_provider(self, kind: str) -> str:
        """Resolve `auto` for one of embedding / rerank / generation."""
        if kind not in PROVIDER_CHOICES:
            raise ValueError(f"unknown provider kind: {kind!r}")
        value = str(getattr(self, f"{kind}_provider", "auto")).strip().lower()
        if value not in PROVIDER_CHOICES[kind]:
            allowed = ", ".join(sorted(PROVIDER_CHOICES[kind]))
            raise ValueError(f"{kind}_provider must be one of {allowed}, got {value!r}")
        if value == "auto":
            active = self.active_llm_provider
            if active == "offline":
                return OFFLINE_PROVIDERS[kind]
            if kind == "embedding" and active == "anthropic":
                return OFFLINE_PROVIDERS[kind]
            if kind == "rerank" and active not in {"openrouter", "custom"}:
                return OFFLINE_PROVIDERS[kind]
            return "openrouter"
        return value

    @property
    def collections_dir(self) -> Path:
        return Path(self.qdrant_local_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()
