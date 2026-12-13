"""Fetch the EnterpriseRAG-Bench pieces this project needs.

The full corpus is 1.25 GB / ~500k documents. For development you do not need all of it.
This script builds a working slice:

  1. questions.jsonl        the 500 benchmark questions (with gold doc ids)
  2. gold_docs.jsonl        every document the questions point at, fetched by doc id
  3. slices/                two real source slices (GitHub, Confluence, ...) as background

The gold documents make the eval valid; the slices make retrieval hard, because the right
document has to beat thousands of similar company documents.

Usage:
    python scripts/fetch_data.py --all
    python scripts/fetch_data.py --all --sources github confluence slack --slices-per-source 1
    python scripts/fetch_data.py --questions --gold
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

DATASET = "onyx-dot-app/EnterpriseRAG-Bench"
ROWS_API = "https://datasets-server.huggingface.co/filter"
RAW = f"https://raw.githubusercontent.com/{DATASET}/main"
RELEASES = f"https://api.github.com/repos/{DATASET}/releases/latest"


def fetch_questions(target: Path) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        response = client.get(f"{RAW}/questions.jsonl")
        response.raise_for_status()
        target.write_bytes(response.content)
    count = sum(1 for line in target.read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"questions: {count} -> {target}")
    return count


def _fetch_doc(client: httpx.Client, doc_id: str, attempts: int = 6) -> dict | None:
    """Fetch one document by id from the Hugging Face dataset viewer.

    The viewer rate-limits, and an empty result can mean "not indexed yet" as well as
    "no such document", so retry with backoff and treat only repeated empty answers as
    missing.
    """
    where = f'"doc_id"=\'{doc_id}\''
    for attempt in range(attempts):
        try:
            response = client.get(
                ROWS_API,
                params={
                    "dataset": DATASET,
                    "config": "documents",
                    "split": "test",
                    "where": where,
                    "length": 1,
                },
                timeout=60,
            )
            if response.status_code == 200:
                rows = response.json().get("rows") or []
                if rows:
                    return rows[0]["row"]
        except httpx.HTTPError:
            pass
        time.sleep(min(1.5 * (attempt + 1), 8.0))
    return None


def fetch_gold_docs(questions_path: Path, target: Path, workers: int = 8) -> int:
    questions = [
        json.loads(line)
        for line in questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    doc_ids = sorted({d for q in questions for d in q.get("expected_doc_ids") or []})
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        have = {
            json.loads(line)["doc_id"]
            for line in target.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        doc_ids = [d for d in doc_ids if d not in have]
        print(f"resuming: {len(have)} already fetched, {len(doc_ids)} to go", flush=True)
    print(f"gold documents to fetch: {len(doc_ids)}", flush=True)

    found = 0
    missing: list[str] = []
    with (
        httpx.Client() as client,
        target.open("a", encoding="utf-8") as out,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = {pool.submit(_fetch_doc, client, doc_id): doc_id for doc_id in doc_ids}
        for i, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            if row is None:
                missing.append(futures[future])
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            found += 1
            if i % 50 == 0:
                print(f"  {i}/{len(doc_ids)}", flush=True)
    print(f"gold documents: {found}/{len(doc_ids)} -> {target}", flush=True)
    if missing:
        print(f"missing (deleted upstream?): {len(missing)}")
    return found


def _release_assets() -> dict[str, str]:
    with httpx.Client(timeout=60) as client:
        response = client.get(RELEASES)
        response.raise_for_status()
        return {asset["name"]: asset["browser_download_url"] for asset in response.json()["assets"]}


def fetch_slices(sources: list[str], per_source: int, target: Path) -> int:
    assets = _release_assets()
    target.mkdir(parents=True, exist_ok=True)
    total = 0
    with httpx.Client(timeout=300, follow_redirects=True) as client:
        for source in sources:
            names = sorted(
                name
                for name in assets
                if name.startswith(f"{source}_slice_") and name.endswith(".zip")
            )[:per_source]
            if not names:
                print(f"no slices for {source}, skipping")
                continue
            for name in names:
                print(f"downloading {name}…")
                response = client.get(assets[name])
                response.raise_for_status()
                out_dir = target / source
                out_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    members = [m for m in archive.namelist() if m.endswith(".txt")]
                    for member in members:
                        dest = out_dir / Path(member).name
                        dest.write_bytes(archive.read(member))
                total += len(members)
                print(f"  {len(members)} documents -> {out_dir}")
    print(f"slices: {total} documents -> {target}")
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch EnterpriseRAG-Bench data")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--questions", action="store_true")
    parser.add_argument("--gold", action="store_true")
    parser.add_argument("--slices", action="store_true")
    parser.add_argument("--sources", nargs="+", default=["github", "confluence"])
    parser.add_argument("--slices-per-source", type=int, default=1)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data = Path(args.data_dir)
    do_all = args.all or not (args.questions or args.gold or args.slices)
    if args.questions or do_all:
        fetch_questions(data / "questions.jsonl")
    if args.gold or do_all:
        fetch_gold_docs(data / "questions.jsonl", data / "raw" / "gold_docs.jsonl", args.workers)
    if args.slices or do_all:
        fetch_slices(args.sources, args.slices_per_source, data / "raw" / "slices")
    print("\nnext: entsearch ingest --path data/raw/gold_docs.jsonl --path data/raw/slices --recreate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
