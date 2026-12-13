"""Reranking the top candidates before they reach the prompt.

Cohere Rerank 4.0 Pro is the production path. The lexical fallback keeps the service
usable with no key: it scores query term coverage in title and body, and rewards terms
that appear close together.
"""

from __future__ import annotations

from typing import Protocol

from .config import Settings
from .models import RetrievedChunk
from .text import tokenize


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]: ...


class CohereReranker:
    def __init__(self, api_key: str, model: str, client: object | None = None) -> None:
        if client is None:
            import cohere

            client = cohere.ClientV2(api_key=api_key)
        self.client = client
        self.model = model
        self.name = f"cohere:{model}"

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=[c.text for c in chunks],
            top_n=min(top_n, len(chunks)),
            max_tokens_per_doc=1024,
        )
        out: list[RetrievedChunk] = []
        for item in response.results:
            chunk = chunks[item.index]
            chunk.rerank_score = float(item.relevance_score)
            chunk.score = float(item.relevance_score)
            out.append(chunk)
        return out


class LexicalReranker:
    """Offline stand-in: IDF-free term coverage plus a proximity bonus."""

    name = "lexical"

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        terms = [t for t in dict.fromkeys(tokenize(query)) if len(t) > 2]
        if not terms:
            return chunks[:top_n]
        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in chunks:
            haystack = f"{chunk.title}\n{chunk.text}".lower()
            tokens = tokenize(haystack)
            covered = {t for t in terms if t in set(tokens)}
            coverage = len(covered) / len(terms)
            phrase = 1.0 if query.lower() in haystack else 0.0
            positions = [i for i, token in enumerate(tokens) if token in covered]
            span = positions[-1] - positions[0] + 1 if len(positions) > 1 else 1
            proximity = len(covered) / span if len(positions) > 1 else 0.0
            scored.append((0.6 * coverage + 0.25 * proximity + 0.15 * phrase, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        result = []
        for score, chunk in scored[:top_n]:
            chunk.rerank_score = round(score, 6)
            chunk.score = round(score, 6)
            result.append(chunk)
        return result


def get_reranker(settings: Settings) -> Reranker:
    if settings.use_cohere_rerank:
        return CohereReranker(settings.cohere_api_key, settings.cohere_rerank_model)
    return LexicalReranker()
