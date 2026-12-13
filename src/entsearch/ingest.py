"""Ingestion: load -> chunk -> sparse stats -> embed -> upsert.

Two passes over the corpus:
  pass 1  chunk and collect BM25 document frequencies, spool chunks to data/tmp.
  pass 2  read the spool, build dense and sparse vectors, upsert in batches.

The spool keeps memory flat. A full run of 500k documents never holds more than one
batch of chunks in RAM, so it also runs on a small Cloud Run job.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .access import ALL_GROUPS, AccessPolicy
from .chunking import chunk_document
from .config import Settings
from .embeddings import get_embedder
from .loaders import load_corpus
from .models import Chunk
from .sparse import SparseStats, document_sparse_vector
from .store import ChunkStore
from .text import term_frequencies


def _log(message: str) -> None:
    print(message, flush=True)


def ingest(
    paths: list[Path],
    settings: Settings,
    *,
    recreate: bool = False,
    max_documents: int | None = None,
    spool_path: Path | None = None,
    store: ChunkStore | None = None,
) -> dict:
    started = time.perf_counter()
    policy = AccessPolicy.load(settings.access_policy_path)
    embedder = get_embedder(settings)
    store = store or ChunkStore(settings)
    store.ensure_collection(embedder.dim, recreate=recreate)

    spool_path = spool_path or Path("data/tmp") / f"chunks-{int(started)}.jsonl"
    spool_path.parent.mkdir(parents=True, exist_ok=True)

    stats = SparseStats()
    seen_docs: set[str] = set()
    doc_count = 0
    chunk_count = 0
    skipped_empty = 0
    restricted_docs = 0

    _log(f"pass 1: chunking with strategy={settings.chunk_strategy} size={settings.chunk_size}")

    with spool_path.open("w", encoding="utf-8") as spool:
        for path in paths:
            for doc in load_corpus(path):
                if max_documents is not None and doc_count >= max_documents:
                    break
                if not doc.doc_id or doc.doc_id in seen_docs:
                    continue
                seen_docs.add(doc.doc_id)
                doc_count += 1
                acl = policy.acl_for(doc.source_type, doc.allowed_groups)
                if acl and ALL_GROUPS not in acl:
                    restricted_docs += 1
                chunks = chunk_document(
                    doc,
                    strategy=settings.chunk_strategy,
                    size=settings.chunk_size,
                    overlap=settings.chunk_overlap,
                    acl=acl,
                )
                if not chunks:
                    skipped_empty += 1
                    continue
                for chunk in chunks:
                    stats.add_document(term_frequencies(chunk.text))
                    spool.write(
                        json.dumps(
                            {
                                "chunk_id": chunk.chunk_id,
                                "doc_id": chunk.doc_id,
                                "index": chunk.index,
                                "text": chunk.text,
                                "source_type": chunk.source_type,
                                "title": chunk.title,
                                "acl": chunk.acl,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    chunk_count += 1
                if doc_count % 5000 == 0:
                    _log(f"  {doc_count} documents, {chunk_count} chunks")
            if max_documents is not None and doc_count >= max_documents:
                break

    if chunk_count == 0:
        spool_path.unlink(missing_ok=True)
        raise SystemExit("no chunks produced: check the corpus path and loader")

    _log(
        f"pass 1 done: {doc_count} documents, {chunk_count} chunks, "
        f"{len(stats.doc_freq)} unique terms, avg length {stats.avg_length:.1f} terms"
    )

    _log(f"pass 2: embedding with {embedder.name} and upserting")
    batch: list[Chunk] = []
    written = 0
    with spool_path.open(encoding="utf-8") as spool:
        for line in spool:
            row = json.loads(line)
            batch.append(
                Chunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    index=row["index"],
                    text=row["text"],
                    source_type=row["source_type"],
                    title=row["title"],
                    acl=list(row.get("acl") or []),
                )
            )
            if len(batch) >= settings.upsert_batch_size:
                written += _write_batch(store, embedder, stats, batch)
                batch = []
                if written % (settings.upsert_batch_size * 10) == 0:
                    _log(f"  {written}/{chunk_count} chunks upserted")
        if batch:
            written += _write_batch(store, embedder, stats, batch)

    spool_path.unlink(missing_ok=True)
    elapsed = time.perf_counter() - started
    summary = {
        "documents": doc_count,
        "chunks": written,
        "skipped_empty": skipped_empty,
        "unique_terms": len(stats.doc_freq),
        "avg_terms_per_chunk": round(stats.avg_length, 2),
        "embedder": embedder.name,
        "chunk_strategy": settings.chunk_strategy,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "seconds": round(elapsed, 2),
        "chunks_per_second": round(written / elapsed, 1) if elapsed else 0.0,
        "restricted_documents": restricted_docs,
        "collection_size": store.count(),
    }
    _log(f"ingest done: {json.dumps(summary)}")
    return summary


def _write_batch(store: ChunkStore, embedder, stats: SparseStats, batch: list[Chunk]) -> int:
    texts = [chunk.text for chunk in batch]
    dense = embedder.embed_documents(texts)
    sparse = [document_sparse_vector(term_frequencies(text), stats) for text in texts]
    store.upsert(batch, dense, sparse)
    return len(batch)
