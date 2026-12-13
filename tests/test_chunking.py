from __future__ import annotations

from entsearch.chunking import chunk_document
from entsearch.models import Document

LONG = "\n\n".join(
    f"Record {i}: the inference gateway team reported that p99 latency for model "
    f"redwood-small stayed under {200 + i} ms during the {i}th load test window." * 3
    for i in range(12)
)


def make_doc(content: str = LONG, title: str = "Gateway latency review") -> Document:
    return Document(doc_id="dsid_" + "a" * 32, source_type="slack", title=title, content=content)


def test_fixed_windows_cover_text_and_respect_size() -> None:
    chunks = chunk_document(make_doc(), strategy="fixed", size=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(c.chunk_id.startswith("dsid_") and ":" in c.chunk_id for c in chunks)


def test_recursive_chunks_stay_under_size_and_keep_all_text() -> None:
    chunks = chunk_document(make_doc(), strategy="recursive", size=800, overlap=100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 800 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "Record 11" in joined


def test_record_strategy_adds_title_header_to_every_chunk() -> None:
    chunks = chunk_document(make_doc(), strategy="record", size=700, overlap=0)
    assert all(c.text.startswith("Gateway latency review") for c in chunks)
    assert all(c.index == i for i, c in enumerate(chunks))


def test_empty_document_produces_no_chunks() -> None:
    assert chunk_document(make_doc(content="   "), strategy="record") == []


def test_unknown_strategy_raises() -> None:
    try:
        chunk_document(make_doc(), strategy="semantic-vibes")
    except ValueError as exc:
        assert "unknown chunk strategy" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
