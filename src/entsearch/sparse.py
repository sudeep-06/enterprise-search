"""Sparse BM25 vectors for Qdrant.

Qdrant stores sparse vectors as (indices, values). We map each term to a stable 32 bit
index with blake2b, so no vocabulary file is needed. Document values carry the full BM25
weight; query terms carry 1.0, so a dot product equals BM25 scoring without query term
frequency saturation.

Why BM25 and not TF-IDF: enterprise queries contain codenames, error codes and ticket ids.
The length normalisation in BM25 keeps short Slack messages from being buried by long docs.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from math import log

from qdrant_client import models

from .text import term_frequencies

INDEX_BITS = 31
K1 = 1.2
B = 0.75


def term_index(term: str) -> int:
    digest = hashlib.blake2b(term.encode(), digest_size=4).digest()
    return int.from_bytes(digest, "big") % (2**INDEX_BITS)


@dataclass
class SparseStats:
    """Corpus statistics needed to turn term counts into BM25 weights."""

    doc_count: int = 0
    total_length: int = 0
    doc_freq: Counter[str] = field(default_factory=Counter)

    def add_document(self, counts: Counter[str]) -> None:
        self.doc_count += 1
        self.total_length += sum(counts.values())
        for term in counts:
            self.doc_freq[term] += 1

    @property
    def avg_length(self) -> float:
        return (self.total_length / self.doc_count) if self.doc_count else 1.0

    def idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        n = self.doc_count or 1
        return max(0.0, log(1.0 + (n - df + 0.5) / (df + 0.5)))


def document_sparse_vector(counts: Counter[str], stats: SparseStats) -> models.SparseVector:
    avg = stats.avg_length or 1.0
    length = sum(counts.values()) or 1
    indices: list[int] = []
    values: list[float] = []
    for term, tf in counts.items():
        idf = stats.idf(term)
        if idf <= 0:
            continue
        weight = idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * length / avg))
        indices.append(term_index(term))
        values.append(round(weight, 6))
    return models.SparseVector(indices=indices, values=values)


def query_sparse_vector(text: str) -> models.SparseVector:
    counts = term_frequencies(text)
    return models.SparseVector(indices=[term_index(t) for t in counts], values=[1.0] * len(counts))
