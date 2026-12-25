"""FastAPI service.

Both endpoints are sync `def` on purpose: FastAPI runs them in a worker thread, so a
blocking embedding or rerank call does not stall the event loop, and one process can
serve concurrent requests.

The user-facing interface is the Streamlit app (`streamlit_app.py`); this API is the
programmatic surface for integrations.
"""

from __future__ import annotations

import secrets
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .access import ADMIN, Principal, parse_access_tokens
from .config import get_settings
from .models import RetrievedChunk
from .openrouter import OpenRouterError
from .service import SearchService

VERSION = "0.2.0"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["keyword", "semantic", "hybrid"] | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    source_types: list[str] | None = Field(default=None, max_length=20)
    rerank: bool = True


class ChunkOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source_type: str
    text: str
    score: float
    rerank_score: float | None = None
    chunk_index: int = 0


class CitationOut(BaseModel):
    marker: int
    doc_id: str
    title: str
    source_type: str
    snippet: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[ChunkOut]
    latency_ms: dict[str, float]


class DocumentResponse(BaseModel):
    doc_id: str
    title: str
    source_type: str
    text: str
    chunks: int


class AnswerResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    contexts: list[ChunkOut]
    unverified: bool
    refused: bool
    latency_ms: dict[str, float]
    total_latency_ms: float
    model: str
    mode: str
    usage: dict[str, float] = Field(default_factory=dict)


def _chunk_out(chunk: RetrievedChunk) -> ChunkOut:
    return ChunkOut(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        source_type=chunk.source_type,
        text=chunk.text,
        score=round(chunk.score, 6),
        rerank_score=chunk.rerank_score,
        chunk_index=chunk.chunk_index,
    )


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        # A malformed token config must stop startup, not fail open at request time.
        app.state.tokens = parse_access_tokens(settings.access_tokens)
        app.state.service = SearchService(settings)
        yield
        app.state.service.close()

    app = FastAPI(
        title="Trellis API",
        description="Cited question answering over company documents (OpenRouter, OpenAI, Google, Anthropic, or custom OpenAI-compatible APIs).",
        version=VERSION,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy", "frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
        )
        return response

    @app.exception_handler(OpenRouterError)
    async def openrouter_error_handler(request: Request, exc: OpenRouterError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    def service(request: Request) -> SearchService:
        return request.app.state.service

    def principal(request: Request) -> Principal:
        """Resolve the caller from `Authorization: Bearer <token>` or `X-API-Key`."""
        settings = service(request).settings
        tokens: dict[str, Principal] = getattr(request.app.state, "tokens", {})
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        token = token or request.headers.get("x-api-key", "").strip()

        if tokens:
            if not token:
                raise HTTPException(
                    status_code=401,
                    detail="missing bearer token",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            resolved = next(
                (principal for known, principal in tokens.items() if secrets.compare_digest(known, token)),
                None,
            )
            if resolved is None:
                raise HTTPException(
                    status_code=401,
                    detail="invalid token",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return resolved
        if settings.allow_anonymous:
            return ADMIN
        raise HTTPException(
            status_code=401,
            detail="access tokens are required and none are configured",
            headers={"WWW-Authenticate": "Bearer"},
        )

    def require_index(svc: SearchService) -> None:
        if not svc.store.count():
            raise HTTPException(status_code=503, detail="index is empty: run `entsearch ingest` first")

    @app.get("/")
    def root() -> dict:
        return {
            "service": "Trellis API",
            "version": VERSION,
            "docs": "/docs",
            "health": "/health",
            "endpoints": ["/search", "/answer", "/documents/{doc_id}", "/health"],
        }

    @app.get("/health")
    def health(request: Request) -> dict:
        return service(request).health()

    @app.get("/documents/{doc_id}", response_model=DocumentResponse)
    def document(doc_id: str, request: Request) -> DocumentResponse:
        """Full text of one document, for a source panel."""
        svc = service(request)
        caller = principal(request)
        chunks = svc.store.get_document(doc_id)
        # 404 for both missing and forbidden: a caller must not learn that a document exists.
        if not chunks or not caller.can_read(chunks[0].acl):
            raise HTTPException(status_code=404, detail="document not found")
        return DocumentResponse(
            doc_id=doc_id,
            title=chunks[0].title,
            source_type=chunks[0].source_type,
            text="\n\n".join(chunk.text for chunk in chunks),
            chunks=len(chunks),
        )

    @app.post("/search", response_model=SearchResponse)
    def search(payload: SearchRequest, request: Request) -> SearchResponse:
        svc = service(request)
        caller = principal(request)
        require_index(svc)
        chunks, timings = svc.search(
            payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            source_types=payload.source_types,
            rerank=payload.rerank,
            principal=caller,
        )
        return SearchResponse(
            query=payload.query,
            mode=payload.mode or svc.settings.retrieval_mode,
            results=[_chunk_out(c) for c in chunks],
            latency_ms=timings,
        )

    @app.post("/answer", response_model=AnswerResponse)
    def answer(payload: SearchRequest, request: Request) -> AnswerResponse:
        svc = service(request)
        caller = principal(request)
        require_index(svc)
        start = time.perf_counter()
        result = svc.answer(
            payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            source_types=payload.source_types,
            rerank=payload.rerank,
            principal=caller,
        )
        result.latency_ms["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return AnswerResponse(
            question=result.question,
            answer=result.answer,
            citations=[
                CitationOut(
                    marker=c.marker,
                    doc_id=c.doc_id,
                    title=c.title,
                    source_type=c.source_type,
                    snippet=c.snippet,
                )
                for c in result.citations
            ],
            contexts=[_chunk_out(c) for c in result.contexts],
            unverified=result.unverified,
            refused=result.refused,
            latency_ms=result.latency_ms,
            total_latency_ms=result.total_latency_ms,
            model=result.model,
            mode=result.mode,
            usage=result.usage,
        )

    return app


app = create_app()
