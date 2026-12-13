"""Embeddings.

Production path: OpenAI text-embedding-3-large (3072 dims).
Offline path: a hashing embedder so the whole pipeline runs with no keys and no network.
The hashing embedder is deterministic and lexical; use it for plumbing, not for quality.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from typing import Protocol

from tenacity import retry, stop_after_attempt, wait_exponential

from .config import Settings
from .text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, dim: int, batch_size: int = 64) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.name = f"openai:{model}:{dim}"

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20), reraise=True)
    def _embed(self, batch: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.model, input=batch, dimensions=self.dim, encoding_format="float"
        )
        return [item.embedding for item in response.data]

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


def get_embedder(settings: Settings) -> Embedder:
    if settings.use_openai:
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
        )
    return HashingEmbedder(dim=1024)
