"""Chunking strategies.

Chunking is a decision, not a default. Each strategy here is a different answer to
"what is one unit of meaning in company data?":

- fixed:     hard character windows. Cheap baseline, cuts sentences and records.
- recursive: split on paragraph, then sentence, then character boundaries. Good for
             prose such as Confluence pages and Drive docs.
- record:    keep chat/email/ticket records whole and add the document title to every
             chunk. Good for Slack, Gmail, Jira, GitHub where a block has its own author
             and timestamp, and where the title carries context the body lacks.

All sizes are characters. 1200 characters is about 300 English tokens, which keeps a
chunk inside the embedding window with room for the title header.
"""

from __future__ import annotations

import re

from .models import Chunk, Document

PARA_SPLIT = re.compile(r"\n\s*\n")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
RECORD_SPLIT = re.compile(r"\n{2,}")


def _windows(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, size - 1))
    step = size - overlap
    out: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            out.append(piece)
        if start + size >= len(text):
            break
    return out


def _pack(units: list[str], size: int, overlap: int) -> list[str]:
    """Greedily pack units into chunks of at most `size`, repeating a tail for overlap."""
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in units:
        unit_len = len(unit)
        if current and length + unit_len + 1 > size:
            chunks.append("\n".join(current).strip())
            tail = chunks[-1][-overlap:] if overlap else ""
            current = [tail, unit] if tail else [unit]
            length = sum(len(u) + 1 for u in current)
        else:
            current.append(unit)
            length += unit_len + 1
    if current:
        chunks.append("\n".join(current).strip())
    return [c for c in chunks if c]


def _recursive_units(text: str, size: int) -> list[str]:
    units: list[str] = []
    for para in PARA_SPLIT.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
            continue
        for sent in SENT_SPLIT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= size:
                units.append(sent)
            else:
                units.extend(_windows(sent, size, 0))
    return units


def _record_units(text: str, size: int) -> list[str]:
    units: list[str] = []
    for record in RECORD_SPLIT.split(text):
        record = record.strip()
        if not record:
            continue
        if len(record) <= size * 2:
            units.append(record)
        else:
            units.extend(_recursive_units(record, size))
    return units


def chunk_document(
    doc: Document,
    *,
    strategy: str = "record",
    size: int = 1200,
    overlap: int = 150,
    acl: list[str] | None = None,
) -> list[Chunk]:
    text = (doc.content or "").strip()
    if not text:
        return []

    header = f"{doc.title}\n\n" if doc.title and doc.title.lower() not in text[:200].lower() else ""

    if strategy == "fixed":
        pieces = _windows(text, size, overlap)
    elif strategy == "recursive":
        pieces = _pack(_recursive_units(text, size), size, overlap)
    elif strategy == "record":
        body = _pack(_record_units(text, size), size, overlap)
        pieces = [f"{header}{p}" if header else p for p in body]
    else:
        raise ValueError(f"unknown chunk strategy: {strategy}")

    return [
        Chunk(
            chunk_id=f"{doc.doc_id}:{i}",
            doc_id=doc.doc_id,
            index=i,
            text=piece,
            source_type=doc.source_type,
            title=doc.title,
            acl=list(acl or []),
        )
        for i, piece in enumerate(pieces)
    ]
