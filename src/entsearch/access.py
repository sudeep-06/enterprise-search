"""Per-user document access control.

Two layers, both required:

1. Retrieval filter. Each chunk carries an `acl` list of groups in its Qdrant payload,
   and the query filters on it, so a hidden document never enters the candidate set.
2. Post-retrieval check. Every retrieved chunk is checked again against the caller's
   groups before it reaches the prompt or the citation list. If a filter is ever dropped
   by mistake, this layer still stops the leak.

`group:all` in a caller's groups is the admin marker: it bypasses the filter. `group:all`
in a document's acl marks the document public, so every caller can read it. No caller needs
the marker in their own groups to read public documents.

EnterpriseRAG-Bench has no real permissions, so the acl comes from a policy file that maps
source type to groups, plus an optional per-document `allowed_groups` field that wins over
the policy. Swap the policy for the connector's own permission sync in production.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

ALL_GROUPS = "group:all"


@dataclass(frozen=True)
class Principal:
    subject: str
    groups: frozenset[str] = frozenset()

    @property
    def sees_everything(self) -> bool:
        return ALL_GROUPS in self.groups

    def can_read(self, acl: Iterable[str]) -> bool:
        allowed = set(acl)
        if self.sees_everything or ALL_GROUPS in allowed:
            return True
        return bool(self.groups & allowed)

    @property
    def store_groups(self) -> list[str] | None:
        """Groups to push into the vector store filter. None means no filter (admin)."""
        if self.sees_everything:
            return None
        return sorted(set(self.groups) | {ALL_GROUPS})


ADMIN = Principal(subject="admin", groups=frozenset({ALL_GROUPS}))


class TokenError(ValueError):
    """Raised when the token config or a presented token is malformed."""


def parse_access_tokens(raw: str) -> dict[str, Principal]:
    """Parse `ACCESS_TOKENS`.

    Format: `token=subject:group|group;token=subject:group`. Groups keep their colons, so
    only the first `=` and the first `:` are separators.
    """
    tokens: dict[str, Principal] = {}
    for record in raw.split(";"):
        record = record.strip()
        if not record:
            continue
        if "=" not in record:
            raise TokenError(f"token record needs '=': {record!r}")
        token, rest = record.split("=", 1)
        token = token.strip()
        subject, _, group_part = rest.partition(":")
        subject = subject.strip()
        groups = frozenset(g.strip() for g in group_part.split("|") if g.strip())
        if not token or not subject:
            raise TokenError(f"token record needs a token and a subject: {record!r}")
        tokens[token] = Principal(subject=subject, groups=groups)
    return tokens


@dataclass
class AccessPolicy:
    default_groups: tuple[str, ...] = (ALL_GROUPS,)
    source_type_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None) -> AccessPolicy:
        if not path:
            return cls()
        file = Path(path)
        if not file.exists():
            return cls()
        data = json.loads(file.read_text(encoding="utf-8"))
        return cls(
            default_groups=tuple(data.get("default_groups") or (ALL_GROUPS,)),
            source_type_groups={
                source.lower(): tuple(groups)
                for source, groups in (data.get("source_type_groups") or {}).items()
            },
        )

    def acl_for(self, source_type: str, explicit: list[str] | None = None) -> list[str]:
        """Explicit document permissions win; otherwise the source type decides."""
        if explicit:
            return sorted({group.strip() for group in explicit if group.strip()})
        groups = self.source_type_groups.get(source_type.lower(), self.default_groups)
        return sorted(groups)
