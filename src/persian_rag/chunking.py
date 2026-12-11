"""Sentence-aware chunking for Persian documents.

Fixed-size character windows cut Persian sentences (and ZWNJ compounds) in
half, which damages both embedding quality and citation readability. This
chunker packs whole sentences up to a character budget, falls back to
clause/word boundaries for over-long sentences, and records character
offsets so every chunk can be traced back to its source span.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_RE = re.compile(r"[^.!؟?\n]+(?:[.!؟?]+|$)")


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with provenance."""

    id: str
    text: str
    start: int
    end: int
    doc_id: str = ""


def _sentences(text: str) -> list[tuple[int, int, str]]:
    out = []
    for m in _SENTENCE_RE.finditer(text):
        s = m.group(0).strip()
        if s:
            out.append((m.start(), m.end(), s))
    return out


def chunk_text(
    text: str,
    *,
    doc_id: str = "",
    max_chars: int = 900,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Split ``text`` into sentence-packed chunks.

    Args:
        text: Document text (normalise first for best results).
        doc_id: Identifier copied onto every chunk for citation.
        max_chars: Soft character budget per chunk. A single sentence longer
            than the budget is hard-split at word boundaries.
        overlap_sentences: Sentences repeated at the start of the next chunk
            so answers spanning a boundary remain retrievable.

    Returns:
        Chunks in document order with ``{doc_id}#{n}`` ids.
    """
    if max_chars < 50:
        raise ValueError("max_chars must be >= 50")
    sents = _sentences(text)
    chunks: list[Chunk] = []
    i = 0
    while i < len(sents):
        start, end, parts = sents[i][0], sents[i][1], [sents[i][2]]
        j = i + 1
        while j < len(sents) and (sents[j][1] - start) <= max_chars:
            end = sents[j][1]
            parts.append(sents[j][2])
            j += 1
        body = " ".join(parts)
        if len(body) > max_chars and len(parts) == 1:
            # One over-long sentence: hard-split at word boundaries.
            words, buf, buf_start = body.split(), [], start
            for word in words:
                if buf and sum(len(x) + 1 for x in buf) + len(word) > max_chars:
                    piece = " ".join(buf)
                    chunks.append(Chunk(f"{doc_id}#{len(chunks)}", piece,
                                        buf_start, buf_start + len(piece), doc_id))
                    buf_start += len(piece) + 1
                    buf = []
                buf.append(word)
            if buf:
                piece = " ".join(buf)
                chunks.append(Chunk(f"{doc_id}#{len(chunks)}", piece,
                                    buf_start, buf_start + len(piece), doc_id))
            i = j
            continue
        chunks.append(Chunk(f"{doc_id}#{len(chunks)}", body, start, end, doc_id))
        # Advance, keeping the requested sentence overlap.
        i = max(j - overlap_sentences, i + 1) if j < len(sents) else j
    return chunks
