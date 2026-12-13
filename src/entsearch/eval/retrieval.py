"""Retrieval metrics, at document level (the benchmark's unit).

The benchmark gives gold document ids, not gold chunks. Scoring at document level is
also the honest choice for a citation system: the user checks the document, not the
window we cut out of it.

  doc_recall@k      fraction of gold documents present in the top-k results
  doc_precision@k   fraction of distinct retrieved documents that are gold
  context_precision fraction of top-k chunks that come from a gold document
  context_recall    same as doc_recall for the chunks that reach the prompt
  mrr               reciprocal rank of the first gold document
  ndcg@k            rank-weighted recall, binary relevance
  invalid_extra     retrieved documents that are neither gold nor judged relevant
"""

from __future__ import annotations

import math


def _dcg(flags: list[int]) -> float:
    return sum(flag / math.log2(i + 2) for i, flag in enumerate(flags))


def document_metrics(retrieved: list[str], gold: list[str], k: int) -> dict[str, float]:
    gold_set = set(gold)
    top = retrieved[:k]
    distinct: list[str] = []
    for doc_id in top:
        if doc_id not in distinct:
            distinct.append(doc_id)

    if not gold_set:
        return {
            f"doc_recall@{k}": 0.0,
            f"doc_precision@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            "mrr": 0.0,
            "invalid_extra": float(len(distinct)),
        }

    hits = [d for d in distinct if d in gold_set]
    recall = len(hits) / len(gold_set)
    precision = len(hits) / len(distinct) if distinct else 0.0
    mrr = 0.0
    for rank, doc_id in enumerate(distinct, start=1):
        if doc_id in gold_set:
            mrr = 1.0 / rank
            break
    flags = [1 if d in gold_set else 0 for d in distinct]
    ideal = [1] * min(len(gold_set), k)
    ndcg = _dcg(flags) / _dcg(ideal) if _dcg(ideal) else 0.0
    return {
        f"doc_recall@{k}": recall,
        f"doc_precision@{k}": precision,
        f"ndcg@{k}": ndcg,
        "mrr": mrr,
        "invalid_extra": float(len(distinct) - len(hits)),
    }


def context_metrics(chunks_doc_ids: list[str], gold: list[str]) -> dict[str, float]:
    gold_set = set(gold)
    if not chunks_doc_ids or not gold_set:
        return {"context_precision": 0.0, "context_recall": 0.0}
    relevant = [d for d in chunks_doc_ids if d in gold_set]
    return {
        "context_precision": len(relevant) / len(chunks_doc_ids),
        "context_recall": len(set(relevant)) / len(gold_set),
    }


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
