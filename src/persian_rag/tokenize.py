"""Tokenisation for Persian retrieval.

The tokenizer is intentionally simple and transparent: it normalises, then
splits on anything that is not a letter, digit or ZWNJ, so ZWNJ-joined
compounds such as «کتاب‌ها» stay single tokens while a ZWNJ-split variant is
also emitted. Emitting both forms is what makes BM25 robust to the
inconsistent ZWNJ usage found in real Persian corpora.
"""
from __future__ import annotations

import re

from .normalize import ZWNJ, normalize

_TOKEN_RE = re.compile(r"[^\w" + ZWNJ + r"]+", re.UNICODE)

#: Small, high-precision Persian stopword set (function words only).
STOPWORDS: frozenset[str] = frozenset({
    "و", "در", "به", "از", "که", "این", "را", "با", "است", "برای", "آن",
    "یک", "خود", "تا", "کرد", "بر", "هم", "نیز", "یا", "اما", "اگر", "چه",
    "چون", "پس", "پیش", "بین", "روی", "زیر", "بود", "شد", "شده", "می‌شود",
    "هستند", "هست", "نیست", "دارد", "دارند", "خواهد", "باید", "هر", "همه",
})


def tokenize(text: str, *, stopwords: bool = False, split_zwnj: bool = True) -> list[str]:
    """Tokenise Persian text.

    Args:
        text: Raw or normalised text (normalisation is applied internally).
        stopwords: Drop the bundled function-word stopwords.
        split_zwnj: Also emit the ZWNJ-separated parts of compound tokens,
            e.g. «کتاب‌ها» yields ``کتاب‌ها``, ``کتاب`` and ``ها``.

    Returns:
        List of tokens, in order, duplicates preserved.
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.split(normalize(text)):
        tok = raw.strip(ZWNJ)
        if not tok:
            continue
        tokens.append(tok)
        if split_zwnj and ZWNJ in tok:
            tokens.extend(part for part in tok.split(ZWNJ) if part)
    if stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens
