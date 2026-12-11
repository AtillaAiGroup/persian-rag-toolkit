"""Citation-grounded answer assembly.

An LLM answer without verifiable citations is not acceptable in legal,
medical or financial Persian deployments. This module provides the
extractive, fully-auditable baseline: it selects the sentences from the
retrieved chunks that actually support an answer, attaches numbered
citations, and — critically — refuses to answer when retrieval found no
supporting evidence, instead of hallucinating.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .retrieval import SearchResult
from .tokenize import tokenize

_SENTENCE_RE = re.compile(r"[^.!؟?]+[.!؟?]?")
NO_EVIDENCE_FA = "بر اساس اسناد موجود، پاسخ مستندی برای این پرسش یافت نشد."


@dataclass(frozen=True)
class Citation:
    """A verifiable pointer from an answer sentence to its source chunk."""

    number: int
    chunk_id: str
    doc_id: str
    excerpt: str


@dataclass(frozen=True)
class Answer:
    """A grounded answer: text, its citations, and whether it is grounded."""

    text: str
    citations: tuple[Citation, ...]
    grounded: bool


def assemble_answer(
    query: str,
    results: list[SearchResult],
    *,
    max_sentences: int = 3,
    min_overlap: int = 1,
) -> Answer:
    """Build an extractive answer with numbered citations.

    Sentences are ranked by content-word overlap with the query. If no
    sentence reaches ``min_overlap``, the result is an explicit
    no-evidence answer with ``grounded=False``.
    """
    query_terms = set(tokenize(query, stopwords=True))
    scored: list[tuple[int, int, str, SearchResult]] = []
    for pos, result in enumerate(results):
        for sent in _SENTENCE_RE.findall(result.chunk.text):
            sent = sent.strip()
            if len(sent) < 8:
                continue
            overlap = len(query_terms & set(tokenize(sent, stopwords=True)))
            if overlap >= min_overlap:
                scored.append((overlap, -pos, sent, result))
    if not scored:
        return Answer(NO_EVIDENCE_FA, (), grounded=False)
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    chosen, seen = [], set()
    for _overlap, _pos, sent, result in scored:
        if sent in seen:
            continue
        seen.add(sent)
        chosen.append((sent, result))
        if len(chosen) >= max_sentences:
            break
    citations: list[Citation] = []
    number_by_chunk: dict[str, int] = {}
    parts: list[str] = []
    for sent, result in chosen:
        cid = result.chunk.id
        if cid not in number_by_chunk:
            number_by_chunk[cid] = len(citations) + 1
            citations.append(Citation(number_by_chunk[cid], cid,
                                      result.chunk.doc_id, result.chunk.text[:240]))
        parts.append(f"{sent} [{number_by_chunk[cid]}]")
    return Answer(" ".join(parts), tuple(citations), grounded=True)
