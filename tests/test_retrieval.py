import pytest
from persian_rag import BM25Index, HashingEmbedder, HybridRetriever, assemble_answer, chunk_text, normalize

DOCS = {
    "geo": "تهران پایتخت ایران است. تبریز مرکز استان آذربایجان شرقی است و در شمال غرب کشور قرار دارد.",
    "contract": "مبلغ قرارداد پانصد میلیون تومان است. قرارداد در تاریخ 1403/05/12 امضا شد و مدت آن دوازده ماه است.",
    "health": "فشار خون بالا یکی از عوامل خطر بیماری قلبی است. اندازه‌گیری منظم فشار خون توصیه می‌شود.",
}

@pytest.fixture()
def chunks():
    out = []
    for doc_id, text in DOCS.items():
        out.extend(chunk_text(normalize(text), doc_id=doc_id, max_chars=200))
    return out

def test_chunking_preserves_sentences_and_ids():
    chunks = chunk_text(DOCS["geo"], doc_id="geo", max_chars=60)
    assert chunks and all(c.doc_id == "geo" for c in chunks)
    assert chunks[0].id == "geo#0"

def test_chunking_rejects_tiny_budget():
    with pytest.raises(ValueError):
        chunk_text("متن", max_chars=10)

def test_bm25_finds_exact_term(chunks):
    index = BM25Index(chunks)
    top = index.search("مبلغ قرارداد", top_k=1)
    assert chunks[top[0][0]].doc_id == "contract"

def test_hashing_embedder_deterministic_and_normalised():
    emb = HashingEmbedder(dim=128)
    a, b = emb.embed(["سلام دنیا"]), emb.embed(["سلام دنیا"])
    assert a == b
    assert abs(sum(v * v for v in a[0]) - 1.0) < 1e-9

def test_hybrid_retrieval_top_hit(chunks):
    retriever = HybridRetriever(chunks)
    results = retriever.search("پایتخت ایران کجاست؟", top_k=2)
    assert results[0].chunk.doc_id == "geo"
    assert results[0].bm25_rank is not None

def test_hybrid_requires_chunks():
    with pytest.raises(ValueError):
        HybridRetriever([])

def test_grounded_answer_has_citations(chunks):
    retriever = HybridRetriever(chunks)
    q = "مبلغ قرارداد چقدر است؟"
    answer = assemble_answer(q, retriever.search(q, top_k=3))
    assert answer.grounded
    assert "[1]" in answer.text
    assert answer.citations[0].doc_id == "contract"

def test_no_evidence_answer_refuses(chunks):
    retriever = HybridRetriever(chunks)
    q = "قیمت سهام شرکت فولاد در بورس چقدر شد؟"
    answer = assemble_answer(q, retriever.search(q, top_k=3), min_overlap=3)
    assert not answer.grounded
    assert answer.citations == ()
