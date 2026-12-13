"""Document loading: jsonl rows and the exported .txt files of the benchmark."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from .models import Document

DSID = re.compile(r"(dsid_[0-9a-f]{32})")


def iter_jsonl(path: Path) -> Iterator[Document]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            yield _from_row(row)


def _from_row(row: dict) -> Document:
    groups = row.get("allowed_groups") or row.get("acl")
    return Document(
        doc_id=str(row.get("doc_id") or row.get("id") or ""),
        source_type=str(row.get("source_type") or row.get("source") or "unknown"),
        title=str(row.get("title") or ""),
        content=str(row.get("content") or row.get("text") or ""),
        allowed_groups=[str(g) for g in groups] if groups else None,
    )


def iter_txt_dir(root: Path) -> Iterator[Document]:
    """Exported EnterpriseRAG-Bench .txt files: <dsid_...>_<name>.txt under <source>/."""
    for path in sorted(root.rglob("*.txt")):
        match = DSID.search(path.name)
        if not match:
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        title = lines[0].strip() if lines else ""
        content = "\n".join(lines[1:]).strip() if len(lines) > 1 else raw.strip()
        yield Document(
            doc_id=match.group(1),
            source_type=path.parent.name.lower(),
            title=title,
            content=content,
        )


def load_corpus(path: Path) -> Iterator[Document]:
    if path.is_dir():
        yield from iter_txt_dir(path)
    elif path.suffix in {".jsonl", ".json"}:
        yield from iter_jsonl(path)
    else:
        raise ValueError(f"unsupported corpus path: {path}")
