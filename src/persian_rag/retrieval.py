"""Hybrid retrieval: BM25 + pluggable dense embeddings, fused with RRF.

Design principles:

* **Embedding-agnostic.** Anything implementing :class:`Embedder` works —
  a hosted API, a local sentence-transformer, or the bundled deterministic
  hashing baseline. The toolkit never forces a model download.
* **Lexical + dense.** Persian morphology and ZWNJ variation make pure dense
  retrieval brittle on exact terms (names, codes, amounts); BM25 covers
  those, dense covers paraphrase. Reciprocal Rank Fusion (RRF) merges the
  two rankings without score calibration.
* **Pure-Python core.** No numpy required for BM25 or the hashing embedder.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence

from .chunking import Chunk
from .normalize import normalize
from .tokenize import tokenize


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk with its fused score and per-system ranks."""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class Embedder(Protocol):
    """Anything that maps texts to fixed-length float vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class HashingEmbedder:
    """Deterministic character n-gram hashing embedder (baseline).

    This is a dependency-free baseline for tests, demos and offline use —
    not a substitute for a trained Persian embedding model. Vectors are
    L2-normalised; similarity is cosine.
    """

    def __init__(self, dim: int = 512, ngram_range: tuple[int, int] = (3, 5)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        lo, hi = self.ngram_range
        for text in texts:
            vec = [0.0] * self.dim
            padded = f" {normalize(text)} "
            for n in range(lo, hi + 1):
                for i in range(len(padded) - n + 1):
                    gram = padded[i:i + n]
                    h = int.from_bytes(hashlib.md5(gram.encode("utf-8")).digest()[:4], "little")
                    vec[h % self.dim] += 1.0 if (h >> 31) == 0 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class BM25Index:
    """Okapi BM25 over Persian tokens (k1=1.5, b=0.75 by default)."""

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(c.text)) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {
            term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return ``(chunk_index, score)`` pairs, best first, score > 0."""
        terms = tokenize(query)
        scores: dict[int, float] = {}
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self._len[idx] / (self._avg_len or 1))
                scores[idx] = scores.get(idx, 0.0) + idf * f * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(i, s) for i, s in ranked[:top_k] if s > 0]


class DenseIndex:
    """Brute-force cosine index over embedder vectors (exact, small corpora)."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self._vectors = embedder.embed([c.text for c in self.chunks])

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q = self.embedder.embed([query])[0]
        scored = [
            (i, sum(a * b for a, b in zip(q, v))) for i, v in enumerate(self._vectors)
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:top_k]


class HybridRetriever:
    """BM25 + dense retrieval fused by Reciprocal Rank Fusion.

    Example:
        >>> from persian_rag import HybridRetriever, chunk_text
        >>> chunks = chunk_text("تهران پایتخت ایران است. تبریز شهری در آذربایجان شرقی است.", doc_id="geo")
        >>> retriever = HybridRetriever(chunks)
        >>> retriever.search("پایتخت ایران کجاست؟", top_k=1)[0].chunk.doc_id
        'geo'
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None = None,
        *,
        rrf_k: int = 60,
    ) -> None:
        if not chunks:
            raise ValueError("HybridRetriever needs at least one chunk")
        self.chunks = list(chunks)
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(self.chunks, embedder or HashingEmbedder())
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 5, *, candidates: int = 50) -> list[SearchResult]:
        """Retrieve the ``top_k`` chunks for ``query`` with RRF fusion."""
        fused: dict[int, float] = {}
        bm25_rank: dict[int, int] = {}
        dense_rank: dict[int, int] = {}
        for rank, (idx, _s) in enumerate(self.bm25.search(query, candidates), start=1):
            bm25_rank[idx] = rank
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (idx, _s) in enumerate(self.dense.search(query, candidates), start=1):
            dense_rank[idx] = rank
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            SearchResult(self.chunks[idx], score, bm25_rank.get(idx), dense_rank.get(idx))
            for idx, score in ordered
        ]
