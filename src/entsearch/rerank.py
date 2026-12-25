"""Reranking the top candidates before they reach the prompt.

Production path: OpenRouter's rerank endpoint (default `cohere/rerank-4-pro`).
Offline fallback: a lexical scorer that measures query term coverage in the
title and body and rewards terms that appear close together.
"""

from __future__ import annotations

from typing import Protocol

from .config import Settings
from .models import RetrievedChunk
from .openrouter import OpenRouterClient, client_from_settings
from .text import tokenize


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]: ...


class OpenRouterReranker:
    def __init__(self, client: OpenRouterClient, model: str) -> None:
        self.client = client
        self.model = model
        self.name = f"openrouter:{model}"

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        hits = self.client.rerank(
            model=self.model,
            query=query,
            documents=[chunk.text for chunk in chunks],
            top_n=min(top_n, len(chunks)),
        )
        out: list[RetrievedChunk] = []
        for hit in hits:
            if not 0 <= hit.index < len(chunks):
                continue
            chunk = chunks[hit.index]
            chunk.rerank_score = float(hit.relevance_score)
            chunk.score = float(hit.relevance_score)
            out.append(chunk)
        return out


class LexicalReranker:
    """Offline stand-in: IDF-free term coverage plus a proximity bonus."""

    name = "lexical"

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        terms = [t for t in dict.fromkeys(tokenize(query, drop_stopwords=True)) if len(t) > 2]
        if not terms:
            return chunks[:top_n]
        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in chunks:
            haystack = f"{chunk.title}\n{chunk.text}".lower()
            tokens = tokenize(haystack, drop_stopwords=True)
            covered = {t for t in terms if t in set(tokens)}
            coverage = len(covered) / len(terms)
            phrase = 1.0 if query.lower() in haystack else 0.0
            positions = [i for i, token in enumerate(tokens) if token in covered]
            span = positions[-1] - positions[0] + 1 if len(positions) > 1 else 1
            proximity = len(covered) / span if len(positions) > 1 else 0.0
            scored.append((0.6 * coverage + 0.25 * proximity + 0.15 * phrase, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        # Drop candidates with no lexical match at all; if nothing matches, keep the
        # fused retrieval order and scores instead of overwriting them with zeros.
        matched = [pair for pair in scored if pair[0] > 0][:top_n]
        if not matched:
            return chunks[:top_n]
        result = []
        for score, chunk in matched:
            chunk.rerank_score = round(score, 6)
            chunk.score = round(score, 6)
            result.append(chunk)
        return result


def get_reranker(settings: Settings, *, client: OpenRouterClient | None = None) -> Reranker:
    provider = settings.resolve_provider("rerank")
    if provider == "openrouter":
        return OpenRouterReranker(client or client_from_settings(settings), settings.rerank_model)
    return LexicalReranker()
