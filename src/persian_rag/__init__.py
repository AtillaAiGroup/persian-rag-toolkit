"""Persian-first RAG building blocks by AtillAI.

Quickstart:
    >>> from persian_rag import HybridRetriever, assemble_answer, chunk_text, normalize
    >>> doc = normalize("قرارداد در تاريخ 1403/05/12 امضا شد و مبلغ آن 500 ميليون تومان است.")
    >>> retriever = HybridRetriever(chunk_text(doc, doc_id="contract-1"))
    >>> results = retriever.search("مبلغ قرارداد چقدر است؟")
    >>> answer = assemble_answer("مبلغ قرارداد چقدر است؟", results)
    >>> answer.grounded
    True
"""
from .answer import Answer, Citation, assemble_answer
from .chunking import Chunk, chunk_text
from .normalize import normalize, unify_digits
from .retrieval import BM25Index, DenseIndex, Embedder, HashingEmbedder, HybridRetriever, SearchResult
from .tokenize import STOPWORDS, tokenize

__version__ = "0.1.0"
__all__ = [
    "Answer", "BM25Index", "Chunk", "Citation", "DenseIndex", "Embedder",
    "HashingEmbedder", "HybridRetriever", "STOPWORDS", "SearchResult",
    "assemble_answer", "chunk_text", "normalize", "tokenize", "unify_digits",
]
