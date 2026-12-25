"""Embeddings.

Production path: OpenRouter's embeddings endpoint (default `openai/text-embedding-3-large`,
3072 dimensions). Offline path: a deterministic hashing embedder so ingestion, retrieval and
tests run with no key and no network. The hashing embedder is lexical; use it for plumbing,
not for semantic quality.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from typing import Protocol

from .config import Settings
from .openrouter import OpenRouterClient, OpenRouterError, client_from_settings
from .text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OpenRouterEmbedder:
    def __init__(
        self,
        client: OpenRouterClient,
        model: str,
        dim: int,
        batch_size: int = 64,
    ) -> None:
        self.client = client
        self.model = model
        self.dim = dim
        self.batch_size = max(1, batch_size)
        self.name = f"openrouter:{model}:{dim}"

    def _embed(self, batch: list[str]) -> list[list[float]]:
        vectors = self.client.embed(model=self.model, inputs=batch, dimensions=self.dim)
        if vectors and len(vectors[0]) != self.dim:
            raise OpenRouterError(
                f"{self.model} returned {len(vectors[0])} dimensions, expected {self.dim}. "
                f"Set EMBEDDING_DIM={len(vectors[0])} and re-ingest with --recreate."
            )
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


class HashingEmbedder:
    """Signed feature hashing over unigrams and bigrams. No model download, no network."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hashing:{dim}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
        for term, count in Counter(features).items():
            digest = hashlib.blake2b(term.encode(), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            idx = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vec[idx] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embedder(settings: Settings, *, client: OpenRouterClient | None = None) -> Embedder:
    provider = settings.resolve_provider("embedding")
    if provider == "openrouter":
        return OpenRouterEmbedder(
            client or client_from_settings(settings),
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
        )
    return HashingEmbedder(dim=1024)
