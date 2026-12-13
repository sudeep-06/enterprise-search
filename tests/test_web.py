"""The search page and the document endpoint behind its citations."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from entsearch.api import create_app
from entsearch.config import Settings
from entsearch.ingest import ingest
from entsearch.store import ChunkStore

ENG_DOC = "dsid_" + "e" * 32
PUBLIC_DOC = "dsid_" + "p" * 32

CORPUS = [
    {
        "doc_id": ENG_DOC,
        "source_type": "github",
        "title": "PR 812: reroute misrouted shard traffic",
        "content": "description:\nMisrouted shard traffic came from a stale routing table on the canary fleet. "
        "The fix pins the routing table version per shard.\n\n"
        "rollout:\nThe fix shipped behind the shard-routing flag and ran for a week on 10% of traffic "
        "before the fleet-wide roll out.",
    },
    {
        "doc_id": PUBLIC_DOC,
        "source_type": "confluence",
        "title": "Company holiday calendar 2026",
        "content": "The holiday calendar lists the office closure dates for 2026. "
        "Offices close on 25 December and 1 January.",
    },
]


def settings_for(tmp_path: Path) -> Settings:
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "default_groups": ["group:all"],
                "source_type_groups": {"github": ["group:engineering"]},
            }
        ),
        encoding="utf-8",
    )
    return Settings(
        embedding_provider="hashing",
        qdrant_url="",
        qdrant_local_path=str(tmp_path / "qdrant"),
        qdrant_collection="web",
        chunk_strategy="record",
        chunk_size=220,
        chunk_overlap=0,
        top_k=5,
        candidate_k=20,
        rerank_provider="lexical",
        access_policy_path=str(policy),
        access_tokens="eng-token=dev:group:engineering;sales-token=sales:group:sales",
        allow_anonymous=False,
    )


def index(tmp_path: Path, settings: Settings) -> None:
    corpus = tmp_path / "docs.jsonl"
    corpus.write_text("\n".join(json.dumps(doc) for doc in CORPUS), encoding="utf-8")
    store = ChunkStore(settings)
    ingest([corpus], settings, recreate=True, store=store, spool_path=tmp_path / "spool.jsonl")
    store.close()


def client_for(tmp_path: Path, monkeypatch) -> TestClient:
    settings = settings_for(tmp_path)
    index(tmp_path, settings)
    monkeypatch.setattr("entsearch.api.get_settings", lambda: settings)
    return TestClient(create_app())


def test_page_is_served(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        body = response.text
        assert 'id="ask"' in body
        assert 'id="token"' in body
        assert "/documents/" in body  # the citation panel fetches the source


def test_document_endpoint_returns_every_chunk(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.get(
            f"/documents/{ENG_DOC}", headers={"Authorization": "Bearer eng-token"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["doc_id"] == ENG_DOC
        assert body["source_type"] == "github"
        assert body["chunks"] >= 2
        assert "stale routing table" in body["text"]
        assert "shard-routing flag" in body["text"]


def test_document_endpoint_hides_a_restricted_document(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.get(
            f"/documents/{ENG_DOC}", headers={"Authorization": "Bearer sales-token"}
        )
        assert response.status_code == 404, "a forbidden document must look missing, not forbidden"


def test_document_endpoint_requires_a_token(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.get(f"/documents/{PUBLIC_DOC}")
        assert response.status_code == 401


def test_document_endpoint_serves_public_document_to_any_token(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.get(
            f"/documents/{PUBLIC_DOC}", headers={"Authorization": "Bearer sales-token"}
        )
        assert response.status_code == 200
        assert response.json()["doc_id"] == PUBLIC_DOC


def test_security_headers_are_set(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        page = client.get("/")
        assert page.headers["x-content-type-options"] == "nosniff"
        assert page.headers["x-frame-options"] == "DENY"
        assert page.headers["referrer-policy"] == "no-referrer"
        assert "frame-ancestors 'none'" in page.headers["content-security-policy"]

        health = client.get("/health")
        assert health.headers["x-content-type-options"] == "nosniff"


def test_invalid_mode_is_rejected_not_a_500(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.post(
            "/answer",
            json={"query": "anything", "mode": "sql"},
            headers={"Authorization": "Bearer eng-token"},
        )
        assert response.status_code == 422


def test_overlong_query_is_rejected(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.post(
            "/answer",
            json={"query": "x" * 2001},
            headers={"Authorization": "Bearer eng-token"},
        )
        assert response.status_code == 422


def test_token_match_is_case_sensitive(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.get(
            f"/documents/{PUBLIC_DOC}", headers={"Authorization": "Bearer ENG-TOKEN"}
        )
        assert response.status_code == 401


def test_document_response_does_not_reveal_the_acl(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        body = client.get(
            f"/documents/{PUBLIC_DOC}", headers={"Authorization": "Bearer eng-token"}
        ).json()
        assert "acl" not in body


def test_document_endpoint_returns_404_for_unknown_id(tmp_path: Path, monkeypatch) -> None:
    with client_for(tmp_path, monkeypatch) as client:
        response = client.get(
            "/documents/dsid_" + "0" * 32, headers={"Authorization": "Bearer eng-token"}
        )
        assert response.status_code == 404
