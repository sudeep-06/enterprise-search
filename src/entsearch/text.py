"""Text helpers: tokenizer shared by sparse retrieval and the fallback embedder."""

from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9][a-z0-9_\-\.']*")
_STOP = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is "
    "it its me my no not of on or our she so than that the their them then there these they this to was we "
    "were what when where which who why will with would you your".split()
)


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    tokens = _WORD.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in _STOP and len(t) > 1]
    return tokens


def term_frequencies(text: str) -> Counter[str]:
    return Counter(tokenize(text, drop_stopwords=True))


def truncate(text: str, limit: int = 400) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "…"
