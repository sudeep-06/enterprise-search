"""Document loading: jsonl rows, exported benchmark .txt files and plain uploads."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path

from .models import Document

DSID = re.compile(r"(dsid_[0-9a-f]{32})")
TEXT_SUFFIXES = frozenset({".txt", ".md", ".markdown"})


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


def _title_from_text(path: Path, raw: str) -> str:
    for line in raw.splitlines():
        first = line.strip()
        if not first:
            continue
        if first.startswith("#"):
            heading = first.lstrip("#").strip()
            if heading:
                return heading[:200]
        return path.stem.replace("_", " ").replace("-", " ").strip()[:200] or path.name
    return path.name


def iter_upload(path: Path) -> Iterator[Document]:
    """A plain text or Markdown file uploaded from the UI or CLI.

    The doc id is content-addressed, so re-uploading the same file overwrites its
    chunks instead of duplicating them.
    """
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return
    doc_id = "upload_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    yield Document(
        doc_id=doc_id,
        source_type="upload",
        title=_title_from_text(path, raw),
        content=raw,
    )


def load_corpus(path: Path) -> Iterator[Document]:
    path = Path(path)
    if path.is_dir():
        yield from iter_txt_dir(path)
    elif path.suffix.lower() in {".jsonl", ".json"}:
        yield from iter_jsonl(path)
    elif path.suffix.lower() in TEXT_SUFFIXES:
        yield from iter_upload(path)
    else:
        raise ValueError(f"unsupported corpus path: {path}")
