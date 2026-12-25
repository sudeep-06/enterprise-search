"""Command line: ingest, search, ask, eval, health, serve."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .access import Principal
from .chunking import chunk_document
from .config import get_settings
from .eval.run import EvalConfig, evaluate, load_questions, to_markdown
from .models import RetrievedChunk
from .service import SearchService


def _fmt(chunk: RetrievedChunk) -> str:
    return (
        f"  [{chunk.chunk_index}] {chunk.source_type} | {chunk.title[:70]} | doc={chunk.doc_id}\n"
        f"      score={chunk.score:.4f} text={chunk.text[:160].replace(chr(10), ' ')}…"
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import ingest

    settings = get_settings()
    if args.strategy:
        settings.chunk_strategy = args.strategy
    if args.size:
        settings.chunk_size = args.size
    if args.overlap is not None:
        settings.chunk_overlap = args.overlap
    summary = ingest(
        [Path(p) for p in args.path],
        settings,
        recreate=args.recreate,
        max_documents=args.limit,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_preview_chunks(args: argparse.Namespace) -> int:
    """Show how one document is cut, without touching the index."""
    from .loaders import load_corpus

    settings = get_settings()
    strategy = args.strategy or settings.chunk_strategy
    for i, doc in enumerate(load_corpus(Path(args.path))):
        chunks = chunk_document(doc, strategy=strategy, size=args.size, overlap=args.overlap)
        print(f"{doc.doc_id} ({doc.source_type}) -> {len(chunks)} chunks")
        for chunk in chunks[: args.show]:
            print(f"--- chunk {chunk.index} ({len(chunk.text)} chars) ---")
            print(chunk.text[:600])
        if i + 1 >= args.docs:
            break
    return 0


def _principal(groups: list[str] | None) -> Principal:
    return Principal(subject="cli", groups=frozenset(groups or ["group:all"]))


def cmd_search(args: argparse.Namespace) -> int:
    service = SearchService(get_settings())
    chunks, timings = service.search(
        args.query,
        mode=args.mode,
        top_k=args.top_k,
        source_types=args.source,
        rerank=not args.no_rerank,
        principal=_principal(args.groups),
    )
    print(f"{len(chunks)} results in {timings}")
    for chunk in chunks:
        print(_fmt(chunk))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    service = SearchService(get_settings())
    result = service.answer(
        args.query,
        mode=args.mode,
        top_k=args.top_k,
        source_types=args.source,
        rerank=not args.no_rerank,
        principal=_principal(args.groups),
    )
    if args.json:
        print(
            json.dumps(
                {
                    "question": result.question,
                    "answer": result.answer,
                    "citations": [asdict(c) for c in result.citations],
                    "latency_ms": result.latency_ms,
                    "model": result.model,
                    "mode": result.mode,
                    "unverified": result.unverified,
                    "refused": result.refused,
                    "usage": result.usage,
                },
                indent=2,
            )
        )
        return 0
    print(result.answer or "(empty answer)")
    print("\nSources:")
    for citation in result.citations:
        print(f"  [{citation.marker}] {citation.source_type} | {citation.title} | {citation.doc_id}")
    print(f"\n{result.latency_ms}  total={result.total_latency_ms} ms  model={result.model}")
    if result.unverified:
        print("WARNING: no valid citation in the answer")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    config = EvalConfig(
        questions_path=Path(args.questions),
        limit=args.limit,
        modes=[m.strip() for m in args.modes.split(",") if m.strip()],
        top_k=args.top_k,
        question_types=[t.strip() for t in args.types.split(",")] if args.types else None,
        out_dir=Path(args.out),
        answers_dir=Path(args.answers) if args.answers else None,
        warmup=args.warmup,
        groups=args.groups or ["group:all"],
    )
    questions = load_questions(config.questions_path, config.limit, config.question_types)
    payload = evaluate(questions, config=config, settings=get_settings())
    print(to_markdown(payload))
    print(f"\nreport: {payload['report_path']}")
    return 0


def cmd_health(args: argparse.Namespace) -> int:
    service = SearchService(get_settings())
    print(json.dumps(service.health(), indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("entsearch.api:app", host=args.host, port=args.port, workers=args.workers)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the Streamlit interface (the primary deployment surface)."""
    import os
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "streamlit_app.py"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.address",
        args.host,
        "--server.port",
        str(args.port),
    ]
    if args.headless:
        command += ["--server.headless", "true"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(Path(__file__).parents[1]), os.environ.get("PYTHONPATH")]))}
    return subprocess.call(command, env=env)


def _add_query_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("query")
    parser.add_argument("--mode", choices=["keyword", "semantic", "hybrid"])
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--source", action="append", help="filter by source type (repeatable)")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--groups", action="append", help="groups the caller belongs to (repeatable)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="entsearch", description="Enterprise search over company docs")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="chunk, embed and index documents")
    p.add_argument("--path", action="append", required=True, help="file or directory (repeatable)")
    p.add_argument("--recreate", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="max documents")
    p.add_argument("--strategy", choices=["fixed", "recursive", "record"])
    p.add_argument("--size", type=int)
    p.add_argument("--overlap", type=int)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("chunks", help="preview chunks for one file or directory")
    p.add_argument("--path", required=True)
    p.add_argument("--strategy", choices=["fixed", "recursive", "record"])
    p.add_argument("--size", type=int, default=1200)
    p.add_argument("--overlap", type=int, default=150)
    p.add_argument("--docs", type=int, default=2)
    p.add_argument("--show", type=int, default=5)
    p.set_defaults(func=cmd_preview_chunks)

    p = sub.add_parser("search", help="retrieve chunks")
    _add_query_args(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="answer with citations")
    _add_query_args(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="run retrieval, answer and latency evals")
    p.add_argument("--questions", default="data/questions.jsonl")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--modes", default="hybrid")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--types", default=None, help="comma separated question types")
    p.add_argument("--out", default="results")
    p.add_argument("--answers", default=None, help="directory for benchmark-format answers")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--groups", action="append", help="groups the eval caller belongs to")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("health", help="index and provider status")
    p.set_defaults(func=cmd_health)

    p = sub.add_parser("serve", help="run the JSON API (FastAPI)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("ui", help="run the Streamlit interface")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true")
    p.set_defaults(func=cmd_ui)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
