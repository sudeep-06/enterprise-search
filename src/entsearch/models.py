"""Core data types shared by ingestion, retrieval, answering and evals."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Document:
    doc_id: str
    source_type: str
    title: str
    content: str
    allowed_groups: list[str] | None = None


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str
    source_type: str
    title: str
    acl: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    title: str
    source_type: str
    score: float = 0.0
    rerank_score: float | None = None
    chunk_index: int = 0
    acl: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Citation:
    marker: int
    doc_id: str
    title: str
    source_type: str
    snippet: str


@dataclass(slots=True)
class AnswerResult:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    contexts: list[RetrievedChunk] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    mode: str = "hybrid"
    model: str = ""
    unverified: bool = False
    refused: bool = False
    usage: dict[str, float] = field(default_factory=dict)

    @property
    def cited_doc_ids(self) -> list[str]:
        return list(dict.fromkeys(citation.doc_id for citation in self.citations))

    @property
    def total_latency_ms(self) -> float:
        return round(sum(self.latency_ms.values()), 2)
