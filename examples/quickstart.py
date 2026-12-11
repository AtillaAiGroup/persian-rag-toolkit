"""End-to-end demo: normalise -> chunk -> hybrid retrieve -> cited answer."""
from persian_rag import HybridRetriever, assemble_answer, chunk_text, normalize

DOCUMENTS = {
    "contract-1403": (
        "قرارداد همكاری در تاريخ 1403/05/12 امضا شد. مبلغ قرارداد 500 ميليون تومان است "
        "و پرداخت در سه مرحله انجام مي شود. مدت قرارداد دوازده ماه است."
    ),
    "policy": (
        "مرخصی سالانه کارکنان 26 روز کاری است. درخواست مرخصی باید دست‌کم یک هفته "
        "پیش از شروع آن ثبت شود."
    ),
}

def main() -> None:
    chunks = []
    for doc_id, text in DOCUMENTS.items():
        chunks.extend(chunk_text(normalize(text), doc_id=doc_id))
    retriever = HybridRetriever(chunks)
    for question in ["مبلغ قرارداد چقدر است؟", "مرخصی سالانه چند روز است؟",
                     "قیمت دلار امروز چقدر است؟"]:
        answer = assemble_answer(question, retriever.search(question, top_k=3))
        print(f"Q: {question}")
        print(f"A: {answer.text}  (grounded={answer.grounded})")
        for c in answer.citations:
            print(f"   [{c.number}] {c.doc_id}: {c.excerpt[:80]}...")
        print()

if __name__ == "__main__":
    main()
