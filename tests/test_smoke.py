from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from entsearch.api import create_app
from entsearch.config import Settings
from entsearch.ingest import ingest
from entsearch.service import SearchService
from entsearch.store import ChunkStore

DOCS = [
    {
        "doc_id": "dsid_" + "1" * 32,
        "source_type": "github",
        "title": "add multipart upload support to the compatible API",
        "content": "description:\nMotivation: users hit a 4 MiB wall on file inputs.\n"
        "The default per-file size limit is 10 MiB and the default total request size limit is 50 MiB. "
        "Limits are configurable per workspace.",
    },
    {
        "doc_id": "dsid_" + "2" * 32,
        "source_type": "confluence",
        "title": "Runbook: deploy and roll back perf-canary",
        "content": "## Purpose\nThis runbook describes deploy, upgrade and roll back for perf-canary.\n"
        "## Rollback\nRun `deploy rollback perf-canary --region us-east1` and page the on-call SRE.",
    },
    {
        "doc_id": "dsid_" + "3" * 32,
        "source_type": "slack",
        "title": "#eng-platform thread on cache eviction",
        "content": "Maya: the new eviction policy dropped p99 by 80 ms but raised memory 12%.\n"
        "Sam: let's keep it canaried at 5% until the next SLO review.",
    },
] + [
    {
        "doc_id": f"dsid_{i:032d}",
        "source_type": "gmail",
        "title": f"Quarterly planning note {i}",
        "content": f"Budget note {i}: the marketing team requested more spend on events. "
        "No engineering decision in this thread.",
    }
    for i in range(4, 24)
]


def write_corpus(tmp_path: Path) -> Path:
    path = tmp_path / "docs.jsonl"
    path.write_text("\n".join(json.dumps(d) for d in DOCS), encoding="utf-8")
    return path


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        openrouter_api_key="",
        embedding_provider="hashing",
        qdrant_url="",
        qdrant_local_path=str(tmp_path / "qdrant"),
        qdrant_collection="smoke",
        chunk_strategy="record",
        chunk_size=600,
        chunk_overlap=80,
        top_k=5,
        candidate_k=20,
        rerank_provider="lexical",
        generation_provider="extractive",
        # Test isolation: ignore any local .env with access tokens or a policy file.
        access_tokens="",
        allow_anonymous=True,
        access_policy_path="",
    )


def build_index(tmp_path: Path) -> tuple[Settings, Path]:
    settings = make_settings(tmp_path)
    corpus = write_corpus(tmp_path)
    store = ChunkStore(settings)
    ingest([corpus], settings, recreate=True, store=store)
    store.close()
    return settings, corpus


def test_ingest_and_answer_with_citation(tmp_path: Path) -> None:
    settings, _ = build_index(tmp_path)
    service = SearchService(settings)
    assert service.store.count() >= len(DOCS)

    result = service.answer("What is the default per-file upload size limit?")
    assert result.citations, "answer must carry at least one citation"
    assert result.citations[0].doc_id == "dsid_" + "1" * 32
    assert "[1]" in result.answer
    assert result.unverified is False
    assert result.latency_ms["retrieve_ms"] >= 0
    service.close()


def test_keyword_mode_finds_exact_codename(tmp_path: Path) -> None:
    settings, _ = build_index(tmp_path)
    service = SearchService(settings)
    chunks, _ = service.search("perf-canary rollback", mode="keyword", rerank=False)
    assert chunks
    assert any(c.doc_id == "dsid_" + "2" * 32 for c in chunks[:3])
    service.close()


def test_source_filter_limits_results(tmp_path: Path) -> None:
    settings, _ = build_index(tmp_path)
    service = SearchService(settings)
    chunks, _ = service.search("budget", top_k=5, source_types=["gmail"])
    assert chunks and all(c.source_type == "gmail" for c in chunks)
    service.close()


def test_api_answer_and_health(tmp_path: Path, monkeypatch) -> None:
    settings, _ = build_index(tmp_path)
    monkeypatch.setattr("entsearch.api.get_settings", lambda: settings)
    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["chunks_indexed"] >= len(DOCS)
        assert health["embedder"].startswith("hashing")

        response = client.post(
            "/answer", json={"query": "How do I roll back perf-canary?", "top_k": 4}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["citations"]
        assert "50 MiB" not in body["answer"]
        assert body["total_latency_ms"] > 0
        covered = {c["doc_id"] for c in body["citations"]}
        assert covered <= {c["doc_id"] for c in body["contexts"]}

        search = client.post("/search", json={"query": "cache eviction p99", "top_k": 3})
        assert search.status_code == 200
        assert search.json()["results"]
