"""The service layer: search, answer with citations, health, ingestion."""

from __future__ import annotations

import time
from pathlib import Path

from .access import Principal
from .answer import (
    REFUSAL,
    ExtractiveAnswerGenerator,
    build_context,
    enforce_citations,
    get_answer_generator,
    is_refusal,
)
from .config import Settings, get_settings
from .embeddings import get_embedder
from .models import AnswerResult, Citation, RetrievedChunk
from .openrouter import client_from_settings
from .rerank import get_reranker
from .retrieve import Retriever
from .store import ChunkStore


def _validate(
    raw: str, citations: list[Citation]
) -> tuple[str, list[Citation], bool, bool]:
    """Check the citation contract. A refusal is valid and carries no citations."""
    answer, used, unverified = enforce_citations(raw, citations)
    refused = is_refusal(answer)
    return answer, used, (False if refused else unverified), refused


class SearchService:
    def __init__(self, settings: Settings | None = None, store: ChunkStore | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = store or ChunkStore(self.settings)
        self.client = (
            client_from_settings(self.settings) if self.settings.has_openrouter_key else None
        )
        self.embedder = get_embedder(self.settings, client=self.client)
        self.reranker = get_reranker(self.settings, client=self.client)
        self.generator = get_answer_generator(self.settings, client=self.client)
        self.retriever = Retriever(self.store, self.embedder, self.reranker, self.settings)

    def search(
        self,
        question: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
        source_types: list[str] | None = None,
        rerank: bool = True,
        principal: Principal | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        return self.retriever.search(
            question,
            mode=mode,
            top_k=top_k,
            source_types=source_types,
            rerank=rerank,
            principal=principal,
        )

    def answer(
        self,
        question: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
        source_types: list[str] | None = None,
        rerank: bool = True,
        principal: Principal | None = None,
    ) -> AnswerResult:
        latencies: dict[str, float] = {}
        chunks, search_timings = self.search(
            question,
            mode=mode,
            top_k=top_k,
            source_types=source_types,
            rerank=rerank,
            principal=principal,
        )
        latencies.update(search_timings)

        start = time.perf_counter()
        chunks = self.retriever.expand_to_documents(chunks, principal=principal)
        context_chunks = chunks[: self.settings.context_max_chunks]
        context, citations = build_context(context_chunks)
        latencies["context_ms"] = round((time.perf_counter() - start) * 1000, 2)

        start = time.perf_counter()
        if not context_chunks:
            raw = REFUSAL
        else:
            raw = self.generator.generate(question, context)
        latencies["generate_ms"] = round((time.perf_counter() - start) * 1000, 2)

        start = time.perf_counter()
        answer, used, unverified, refused = _validate(raw, citations)
        if (
            unverified
            and context_chunks
            and not isinstance(self.generator, ExtractiveAnswerGenerator)
        ):
            strict = self.generator.regenerate_strict(  # type: ignore[attr-defined]
                question, context, answer, len(citations)
            )
            # Keep the retry only when it adds a citation or refuses. A rewrite that is
            # still uncited does not replace the first answer.
            retry = _validate(strict, citations)
            if not retry[2] or retry[3]:
                answer, used, unverified, refused = retry
        latencies["validate_ms"] = round((time.perf_counter() - start) * 1000, 2)

        usage = dict(getattr(self.generator, "last_usage", {}) or {})
        return AnswerResult(
            question=question,
            answer=answer,
            citations=used,
            contexts=context_chunks,
            retrieved_doc_ids=[c.doc_id for c in chunks],
            latency_ms=latencies,
            mode=(mode or self.settings.retrieval_mode),
            model=self.generator.name,
            unverified=unverified,
            refused=refused,
            usage=usage,
        )

    def ingest(
        self,
        paths: list[Path],
        *,
        recreate: bool = False,
        max_documents: int | None = None,
    ) -> dict:
        """Ingest more documents into the live index using the service's own store."""
        from .ingest import ingest

        return ingest(
            paths,
            self.settings,
            recreate=recreate,
            max_documents=max_documents,
            store=self.store,
        )

    def health(self) -> dict:
        count = self.store.count()
        provider = "openrouter" if self.settings.has_openrouter_key else "offline"
        return {
            "status": "ok" if count else "empty",
            "chunks_indexed": count,
            "provider": provider,
            "llm_provider": provider,
            "embedder": self.embedder.name,
            "reranker": self.reranker.name,
            "generator": self.generator.name,
            "models": {
                "embedding": self.settings.embedding_model,
                "rerank": self.settings.rerank_model,
                "answer": self.settings.answer_model,
            },
            "retrieval_mode": self.settings.retrieval_mode,
            "chunking": {
                "strategy": self.settings.chunk_strategy,
                "size": self.settings.chunk_size,
                "overlap": self.settings.chunk_overlap,
            },
            "access_control": {
                "policy": self.settings.access_policy_path,
                "tokens_configured": bool(self.settings.access_tokens),
                "anonymous_allowed": self.settings.allow_anonymous,
            },
            "collection": self.settings.qdrant_collection,
        }

    def close(self) -> None:
        self.store.close()
        if self.client is not None:
            self.client.close()
