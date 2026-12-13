"""Latency percentiles. P95 and P99 decide whether a search box feels usable."""

from __future__ import annotations

import math


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (len(ordered) - 1) * (p / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[int(rank)], 2)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 2)


def latency_summary(samples: list[dict[str, float]]) -> dict[str, float]:
    totals = [sum(s.values()) for s in samples]
    out = {
        "p50_ms": percentile(totals, 50),
        "p95_ms": percentile(totals, 95),
        "p99_ms": percentile(totals, 99),
        "mean_ms": round(sum(totals) / len(totals), 2) if totals else 0.0,
    }
    stages = {key for sample in samples for key in sample}
    for stage in sorted(stages):
        values = [sample.get(stage, 0.0) for sample in samples]
        out[f"p95_{stage}"] = percentile(values, 95)
    return out
