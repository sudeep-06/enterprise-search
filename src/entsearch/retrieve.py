"""Retrieval: keyword, semantic, hybrid, plus an optional rerank stage."""

from __future__ import annotations

import time

from .access import Principal
from .config import Settings
from .embeddings import Embedder
from .models import RetrievedChunk
from .rerank import Reranker
from .sparse import query_sparse_vector
from .store import ChunkStore, chunk_point_id

MODES = ("keyword", "semantic", "hybrid")


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        reranker: Reranker,
        settings: Settings,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings

    def search(
        self,
        query: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        source_types: list[str] | None = None,
        rerank: bool = True,
        principal: Principal | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        mode = (mode or self.settings.retrieval_mode).lower()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        top_k = top_k or self.settings.top_k
        candidate_k = candidate_k or max(self.settings.candidate_k, top_k)
        timings: dict[str, float] = {}

        groups = principal.store_groups if principal is not None else None

        start = time.perf_counter()
        dense_vector: list[float] | None = None
        sparse_vector = None
        if mode in ("semantic", "hybrid"):
            dense_vector = self.embedder.embed_query(query)
        if mode in ("keyword", "hybrid"):
            sparse_vector = query_sparse_vector(query)
        timings["embed_query_ms"] = round((time.perf_counter() - start) * 1000, 2)

        start = time.perf_counter()
        if mode == "semantic":
            candidates = self.store.search_dense(
                dense_vector, candidate_k, source_types, groups  # type: ignore[arg-type]
            )
        elif mode == "keyword":
            candidates = self.store.search_sparse(
                sparse_vector, candidate_k, source_types, groups  # type: ignore[arg-type]
            )
        else:
            candidates = self.store.search_hybrid(
                dense_vector,  # type: ignore[arg-type]
                sparse_vector,  # type: ignore[arg-type]
                candidate_k,
                source_types,
                groups,
            )
        timings["retrieve_ms"] = round((time.perf_counter() - start) * 1000, 2)

        if principal is not None:
            # Second gate: the payload filter is the first. This one survives a filter bug.
            candidates = [chunk for chunk in candidates if principal.can_read(chunk.acl)]

        if rerank and candidates and len(candidates) > 1:
            start = time.perf_counter()
            rerank_pool = candidates[: self.settings.rerank_candidates]
            candidates = self.reranker.rerank(query, rerank_pool, top_k)
            timings["rerank_ms"] = round((time.perf_counter() - start) * 1000, 2)
        else:
            candidates = candidates[:top_k]
            timings["rerank_ms"] = 0.0

        return candidates, timings

    def expand_to_documents(
        self,
        chunks: list[RetrievedChunk],
        principal: Principal | None = None,
    ) -> list[RetrievedChunk]:
        """Add the chunks on either side of every hit.

        Enterprise answers often sit across a section break: Slack threads, Jira
        descriptions with acceptance criteria, runbooks split by heading. Pulling the
        neighbouring chunk of a hit recovers that context without indexing overlap twice.
        """
        wanted_ids = {
            f"{chunk.doc_id}:{chunk.chunk_index + offset}"
            for chunk in chunks
            for offset in (-1, 1)
            if chunk.chunk_index + offset >= 0
        }
        if not chunks or not wanted_ids:
            return chunks
        points = self.store.client.retrieve(
            self.store.collection,
            ids=[chunk_point_id(cid) for cid in wanted_ids],
            with_payload=True,
        )
        existing = {c.chunk_id for c in chunks}
        extra = []
        for point in points:
            payload = point.payload or {}
            chunk_id = str(payload.get("chunk_id", ""))
            if not chunk_id or chunk_id in existing:
                continue
            acl = [str(g) for g in (payload.get("acl") or [])]
            if principal is not None and not principal.can_read(acl):
                continue  # a neighbour of a visible chunk can still be restricted
            extra.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(payload.get("doc_id", "")),
                    text=str(payload.get("text", "")),
                    title=str(payload.get("title", "")),
                    source_type=str(payload.get("source_type", "")),
                    score=0.0,
                    chunk_index=int(payload.get("chunk_index", 0) or 0),
                    acl=acl,
                )
            )
        return chunks + extra
