# Persian RAG Toolkit

**Persian-first retrieval-augmented generation building blocks: normalisation,
sentence-aware chunking, hybrid BM25 + dense retrieval, and citation-grounded
answers that refuse when the evidence is not there.**

[![CI](https://github.com/AtillaAiGroup/persian-rag-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/persian-rag-toolkit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![AtillAI](https://img.shields.io/badge/by-AtillAI-orange)](https://atillai.ir)

![Retrieval results on the labelled Persian fixture: BM25, dense hashing baseline and hybrid RRF](docs/assets/results.svg)

![Architecture: normalisation and chunking feeding parallel BM25 and dense lanes, fused by RRF into cited answers](docs/assets/architecture.svg)

*Figures are generated from live measurements, not illustrations — regenerate with
`PYTHONPATH=src python3 scripts/plot_results.py` (12-document / 18-query labelled
fixture; the dense leg is the bundled offline hashing baseline).*

Most RAG tutorials assume English. Persian breaks their assumptions in four
places: Arabic/Persian code-point mixing (ي/ی, ك/ک), three digit systems,
inconsistent ZWNJ usage, and morphology that makes exact-term matching both
essential and brittle. This toolkit fixes those four things with a
dependency-free, fully testable core — bring your own embedding model and
your own LLM.

## Why this exists

- **Normalisation first.** `normalize("مي خواهم كتاب ها را بخوانم")` →
  `"می‌خواهم کتاب‌ها را بخوانم"`. Deterministic, idempotent, conservative:
  it collapses orthographic variants, never guesses at meaning.
- **Hybrid retrieval.** BM25 catches exact terms (names, codes, amounts);
  dense vectors catch paraphrase. Reciprocal Rank Fusion merges them
  without score calibration.
- **Embedding-agnostic.** Anything implementing the `Embedder` protocol
  works — a hosted API, a local sentence-transformer, or the bundled
  deterministic hashing baseline for offline use and tests.
- **Grounded answers.** The answer assembler attaches numbered citations to
  every sentence and returns an explicit no-evidence answer instead of
  hallucinating when retrieval finds no support.

## Architecture

```mermaid
flowchart LR
    A[Raw documents] --> B[normalize<br/>code points · digits · ZWNJ]
    B --> C[chunk_text<br/>sentence-packed, offsets kept]
    C --> D[BM25Index]
    C --> E[DenseIndex<br/>your Embedder]
    Q[User query] --> B2[normalize]
    B2 --> D
    B2 --> E
    D --> F[HybridRetriever<br/>RRF fusion]
    E --> F
    F --> G[assemble_answer<br/>citations or refusal]
```

## Install

```bash
pip install git+https://github.com/AtillaAiGroup/persian-rag-toolkit.git
```

Python 3.10+. The core has **zero runtime dependencies**.

## Quickstart

```python
from persian_rag import HybridRetriever, assemble_answer, chunk_text, normalize

documents = {
    "contract-1403": "قرارداد همكاری در تاريخ 1403/05/12 امضا شد. "
                     "مبلغ قرارداد 500 ميليون تومان است و پرداخت در سه مرحله انجام مي شود.",
    "policy": "مرخصی سالانه کارکنان 26 روز کاری است.",
}

chunks = []
for doc_id, text in documents.items():
    chunks.extend(chunk_text(normalize(text), doc_id=doc_id))

retriever = HybridRetriever(chunks)          # swap in your own Embedder here
question = "مبلغ قرارداد چقدر است؟"
answer = assemble_answer(question, retriever.search(question, top_k=3))
print(answer.text)        # مبلغ قرارداد 500 میلیون تومان است ... [1]
print(answer.grounded)    # True
```

Ask something the documents do not support and the toolkit says so, in
Persian, with `grounded=False` — the behaviour legal, medical and financial
deployments actually need. Runnable version: [`examples/quickstart.py`](examples/quickstart.py).

### Using a real embedding model

```python
class MyEmbedder:                      # any model, hosted or local
    def embed(self, texts):            # -> list[list[float]]
        return my_model.encode(list(texts)).tolist()

retriever = HybridRetriever(chunks, embedder=MyEmbedder())
```

## API

| Symbol | Purpose |
|---|---|
| `normalize(text)` | Persian orthographic normalisation (idempotent) |
| `unify_digits(text)` | Persian/Arabic-Indic digits → ASCII |
| `tokenize(text, stopwords=False)` | ZWNJ-aware tokens (+ split parts) |
| `chunk_text(text, doc_id, max_chars=900)` | Sentence-packed chunks with offsets |
| `BM25Index(chunks)` | Okapi BM25 over Persian tokens |
| `DenseIndex(chunks, embedder)` | Exact cosine index |
| `HashingEmbedder(dim=512)` | Deterministic offline baseline embedder |
| `HybridRetriever(chunks, embedder=None)` | RRF-fused hybrid search |
| `assemble_answer(query, results)` | Extractive answer + citations, or refusal |

## Design principles & honest limits

- The bundled `HashingEmbedder` is a **baseline** for tests and offline
  demos, not a trained Persian embedding model. Retrieval quality in
  production comes from the embedder you plug in.
- `assemble_answer` is extractive by design: every sentence is traceable to
  a source chunk. If you generate with an LLM, keep the citation contract —
  require `[n]` markers and verify them against the retrieved chunks.
- `DenseIndex` is exact brute force: right for corpora up to ~10⁵ chunks.
  Beyond that, put the same `Embedder` behind a vector database.

## Roadmap

- [ ] Reranker interface (cross-encoder) behind the same `SearchResult` type
- [ ] Query expansion with Persian synonym/morphology variants
- [ ] Evaluation harness: Recall@k / MRR on a public Persian QA set
- [ ] Async embedder protocol for hosted APIs

## Production version & enterprise support

This open-source core is complete and usable as-is — it is not a crippled
demo. What AtillAI offers commercially, for teams that need to ship to
production rather than experiment, is the layer around it:

- Fine-tuned Persian embedding and reranker models, evaluated on your corpus
- Document ingestion at scale (OCR, layout, tables) feeding this retrieval core
- Hosted, access-controlled RAG API with audit logs and citation verification
- On-premise deployment for legal/medical/financial data that cannot leave your network

Engagements start with a technical assessment of your data and constraints,
not a sales call. Contact: **[atillai.ir](https://atillai.ir)**.

## Citation

```bibtex
@software{atillai_persian_rag,
  author  = {AtillAI (Fardis Data Pardazan Atilla)},
  title   = {Persian RAG Toolkit},
  year    = {2026},
  url     = {https://github.com/AtillaAiGroup/persian-rag-toolkit}
}
```

## License

MIT — see [LICENSE](LICENSE). Built and maintained by
[AtillAI](https://atillai.ir), Tabriz, Iran.


## خلاصه فارسی

جعبه‌ابزار متن‌باز «بازیابی افزوده با تولید» (RAG) برای زبان فارسی:
نرمال‌سازی متن (ی/ک عربی، ارقام، نیم‌فاصله)، تکه‌بندی جمله‌محور اسناد،
بازیابی ترکیبی BM25 و برداری با ادغام RRF، و پاسخ مستند با ارجاع شماره‌دار
که وقتی شواهد کافی در اسناد نیست، صریحاً از پاسخ‌دادن خودداری می‌کند.
هستهٔ کتابخانه بدون هیچ وابستگی خارجی کار می‌کند و مدل تعبیه‌سازی
(Embedding) دلخواه شما به آن متصل می‌شود. نسخهٔ سازمانی و پشتیبانی
تخصصی از طریق [atillai.ir](https://atillai.ir) ارائه می‌شود.
