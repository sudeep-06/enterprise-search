"""Run the benchmark: retrieval + generation + latency, one table per mode."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..access import Principal
from ..config import Settings, get_settings
from ..models import AnswerResult
from ..service import SearchService
from .generation import Judge, citation_metrics
from .latency import latency_summary
from .retrieval import context_metrics, document_metrics, mean


@dataclass
class EvalConfig:
    questions_path: Path = Path("data/questions.jsonl")
    limit: int | None = None
    modes: list[str] = field(default_factory=lambda: ["hybrid"])
    top_k: int = 8
    question_types: list[str] | None = None
    out_dir: Path = Path("results")
    answers_dir: Path | None = None
    warmup: int = 2
    groups: list[str] = field(default_factory=lambda: ["group:all"])


def load_questions(path: Path, limit: int | None, types: list[str] | None) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if types and row.get("question_type") not in types:
                continue
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise SystemExit(f"no questions loaded from {path}")
    return rows


def evaluate(
    questions: list[dict],
    *,
    config: EvalConfig,
    settings: Settings | None = None,
    service: SearchService | None = None,
) -> dict:
    settings = settings or get_settings()
    service = service or SearchService(settings)
    judge = Judge.from_settings(settings.openai_api_key, settings.answer_model)
    principal = Principal(subject="eval", groups=frozenset(config.groups))
    report: dict[str, dict] = {}

    for mode in config.modes:
        for row in questions[: config.warmup]:
            service.answer(row["question"], mode=mode, top_k=config.top_k, principal=principal)

        rows: list[dict] = []
        results: list[AnswerResult] = []
        started = time.perf_counter()

        for row in questions:
            result = service.answer(
                row["question"], mode=mode, top_k=config.top_k, principal=principal
            )
            results.append(result)

            gold = row.get("expected_doc_ids") or []
            record = {
                "question_id": row["question_id"],
                "question_type": row.get("question_type"),
                "question": row["question"],
                "answer": result.answer,
                "document_ids": result.retrieved_doc_ids,
                "cited_document_ids": result.cited_doc_ids,
                "num_citations": len(result.citations),
                "unverified": result.unverified,
                "refused": result.refused,
                "latency_ms": result.total_latency_ms,
                "mode": mode,
            }
            if gold:
                record.update(document_metrics(result.retrieved_doc_ids, gold, config.top_k))
                record.update(context_metrics([c.doc_id for c in result.contexts], gold))
                score = judge.score(
                    row["question"], row.get("gold_answer", ""), row.get("answer_facts", []), result.answer
                )
                record.update(score)
            rows.append(record)

        recall_key = f"doc_recall@{config.top_k}"
        graded = [r for r in rows if recall_key in r]
        no_gt = [r for r in rows if recall_key not in r]
        metrics: dict[str, float | None] = {
            recall_key: mean([r[recall_key] for r in graded]),
            f"doc_precision@{config.top_k}": mean([r[f"doc_precision@{config.top_k}"] for r in graded]),
            f"ndcg@{config.top_k}": mean([r[f"ndcg@{config.top_k}"] for r in graded]),
            "mrr": mean([r["mrr"] for r in graded]),
            "context_precision": mean([r["context_precision"] for r in graded]),
            "context_recall": mean([r["context_recall"] for r in graded]),
            "invalid_extra_docs": mean([r["invalid_extra"] for r in graded]),
            "factuality": mean([r["facts_supported"] for r in graded]),
            "questions": len(rows),
            "graded_questions": len(graded),
        }
        correctness = [r["correctness"] for r in graded if r.get("correctness") is not None]
        metrics["correctness"] = mean(correctness) if correctness else None
        metrics.update(citation_metrics(results))
        if no_gt:
            metrics["refusal_rate_no_ground_truth"] = mean(
                [1.0 if r.get("refused") else 0.0 for r in no_gt]
            )
        metrics.update(latency_summary([result.latency_ms for result in results]))
        metrics["total_seconds"] = round(time.perf_counter() - started, 1)
        metrics["judge"] = rows[0].get("judge", "n/a") if rows else "n/a"
        report[mode] = metrics

        if config.answers_dir:
            config.answers_dir.mkdir(parents=True, exist_ok=True)
            path = config.answers_dir / f"answers-{mode}.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(
                        json.dumps(
                            {
                                "question_id": row["question_id"],
                                "answer": row["answer"],
                                "document_ids": row["document_ids"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            report[mode]["answers_file"] = str(path)

    config.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "questions": str(config.questions_path),
            "limit": config.limit,
            "top_k": config.top_k,
            "modes": config.modes,
            "question_types": config.question_types,
            "embedder": service.embedder.name,
            "reranker": service.reranker.name,
            "generator": service.generator.name,
            "chunking": {
                "strategy": settings.chunk_strategy,
                "size": settings.chunk_size,
                "overlap": settings.chunk_overlap,
            },
            "access_groups": config.groups,
            "indexed_chunks": service.store.count(),
        },
        "metrics": report,
    }
    out = config.out_dir / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["report_path"] = str(out)
    return payload


def to_markdown(payload: dict) -> str:
    """One table row per metric, one column per mode. Per-stage latencies stay in the JSON."""
    metrics = payload["metrics"]
    modes = list(metrics)
    keys: list[str] = []
    for mode in modes:
        keys.extend(key for key in metrics[mode] if key not in keys)

    def cell(value: object) -> str:
        if value is None:
            return "–"
        if isinstance(value, float):
            return f"{value:.3f}" if abs(value) <= 1 else str(value)
        return str(value)

    lines = ["| metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for key in keys:
        if key in ("judge", "answers_file") or re.fullmatch(r"p95_\w+_ms", key):
            continue
        lines.append(f"| {key} | " + " | ".join(cell(metrics[m].get(key)) for m in modes) + " |")
    return "\n".join(lines)
