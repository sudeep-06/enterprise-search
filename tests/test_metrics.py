from __future__ import annotations

from entsearch.eval.latency import latency_summary, percentile
from entsearch.eval.retrieval import context_metrics, document_metrics


def test_document_metrics_reward_hits_at_top() -> None:
    perfect = document_metrics(["g1", "g2", "x"], ["g1", "g2"], k=8)
    assert perfect["doc_recall@8"] == 1.0
    assert perfect["doc_precision@8"] == 2 / 3
    assert perfect["mrr"] == 1.0
    assert perfect["invalid_extra"] == 1

    missed = document_metrics(["x", "y"], ["g1"], k=8)
    assert missed["doc_recall@8"] == 0.0
    assert missed["mrr"] == 0.0


def test_document_metrics_counts_rank_for_mrr() -> None:
    metrics = document_metrics(["x", "g1"], ["g1"], k=8)
    assert metrics["mrr"] == 0.5
    assert metrics["doc_recall@8"] == 1.0


def test_context_metrics() -> None:
    metrics = context_metrics(["g1", "x", "g1"], ["g1", "g2"])
    assert metrics["context_precision"] == 2 / 3
    assert metrics["context_recall"] == 0.5


def test_percentiles() -> None:
    values = [float(i) for i in range(1, 101)]
    assert percentile(values, 50) == 50.5
    assert percentile(values, 95) == 95.05
    assert percentile(values, 99) == 99.01
    summary = latency_summary([{"a": 10.0, "b": 5.0}, {"a": 30.0, "b": 7.0}])
    assert summary["p95_ms"] >= summary["p50_ms"]
    assert summary["p95_a"] >= 10.0
