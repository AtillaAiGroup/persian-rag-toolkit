#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from live measurements.

The retrieval numbers are computed here, at run time, on the small labelled
Persian corpus defined below (12 documents, 18 queries, one relevant
document per query). They describe this fixture -- with the bundled hashing
embedder as the dense leg -- not a production embedding model. Swap in a
real Embedder and re-run to see your own numbers.

Stdlib only. Usage:  PYTHONPATH=src python3 scripts/plot_results.py
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_rag import (  # noqa: E402
    BM25Index, DenseIndex, HashingEmbedder, HybridRetriever,
    assemble_answer, chunk_text, normalize,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"

DOCUMENTS = {
    "contract": "قرارداد همکاری در تاریخ 1403/05/12 امضا شد. مبلغ قرارداد 500 میلیون تومان است و پرداخت در سه مرحله انجام می‌شود. مدت قرارداد دوازده ماه است.",
    "leave": "مرخصی سالانه کارکنان 26 روز کاری است. درخواست مرخصی باید دست‌کم یک هفته پیش از شروع آن ثبت شود.",
    "salary": "حقوق پایه ماهانه در پایان هر ماه به حساب بانکی کارکنان واریز می‌شود. اضافه‌کاری با ضریب یک و نیم محاسبه می‌گردد.",
    "remote": "کار از راه دور دو روز در هفته مجاز است. حضور در جلسات هفتگی تیم به صورت برخط انجام می‌شود.",
    "insurance": "بیمه تکمیلی درمان هزینه‌های بستری و جراحی را تا سقف مشخصی پوشش می‌دهد. فرانشیز خدمات سرپایی ده درصد است.",
    "travel": "هزینه سفر کاری شامل بلیت، اقامت و غذای روزانه است. مأموریت خارج از شهر نیازمند تأیید مدیر دارد.",
    "security": "رمز عبور باید دست‌کم دوازده نویسه باشد و هر نود روز تغییر کند. ورود دومرحله‌ای برای همه حساب‌ها فعال است.",
    "training": "دوره آموزشی سالانه برای هر کارمند چهل ساعت در نظر گرفته شده است. هزینه دوره‌های تخصصی با تأیید مدیر پرداخت می‌شود.",
    "equipment": "لپ‌تاپ سازمانی هر سه سال یک بار تعویض می‌شود. تجهیزات آسیب‌دیده باید به واحد فناوری اطلاعات تحویل داده شود.",
    "meeting": "جلسه هماهنگی هفتگی دوشنبه ساعت ده صبح برگزار می‌شود. صورت‌جلسه حداکثر یک روز بعد منتشر می‌گردد.",
    "invoice": "فاکتور فروش باید شامل شماره اقتصادی، تاریخ صدور و مبلغ مالیات بر ارزش افزوده باشد. مهلت پرداخت فاکتور سی روز است.",
    "support": "پشتیبانی فنی در روزهای کاری از ساعت هشت تا هفده پاسخ‌گو است. درخواست‌های فوری با اولویت بالا بررسی می‌شوند.",
}

QUERIES = [
    ("مبلغ قرارداد چقدر است؟", "contract"), ("مدت قرارداد چند ماه است؟", "contract"),
    ("مرخصی سالانه چند روز است؟", "leave"), ("حقوق چه زمانی واریز می‌شود؟", "salary"),
    ("اضافه‌کاری چگونه محاسبه می‌شود؟", "salary"), ("چند روز می‌توان دورکاری کرد؟", "remote"),
    ("بیمه تکمیلی چه هزینه‌هایی را پوشش می‌دهد؟", "insurance"),
    ("فرانشیز خدمات سرپایی چقدر است؟", "insurance"),
    ("سفر کاری چه هزینه‌هایی دارد؟", "travel"),
    ("رمز عبور هر چند روز باید عوض شود؟", "security"),
    ("ورود دومرحله‌ای برای چه حساب‌هایی فعال است؟", "security"),
    ("آموزش سالانه چند ساعت است؟", "training"),
    ("لپ‌تاپ هر چند سال تعویض می‌شود؟", "equipment"),
    ("جلسه هفتگی چه روزی برگزار می‌شود؟", "meeting"),
    ("مهلت پرداخت فاکتور چقدر است؟", "invoice"),
    ("مالیات بر ارزش افزوده در فاکتور چگونه است؟", "invoice"),
    ("پشتیبانی فنی تا چه ساعتی پاسخ‌گو است؟", "support"),
    ("درخواست مرخصی چند روز قبل باید ثبت شود؟", "leave"),
]

# Persian-tile palette: deep teal, turquoise, terracotta on warm sand.
INK, TEAL, TURQ, TERRA, SAND, PAPER = "#173F35", "#0E6B5C", "#2AA198", "#C75B39", "#E9DCC3", "#FBF6EA"
SERIF = "Georgia, 'Times New Roman', serif"
SANS = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"


def measure() -> dict:
    chunks = []
    for doc_id, text in DOCUMENTS.items():
        chunks.extend(chunk_text(normalize(text), doc_id=doc_id))
    bm25, dense, hybrid = BM25Index(chunks), DenseIndex(chunks, HashingEmbedder()), HybridRetriever(chunks)
    systems = {
        "BM25 only": lambda q: [chunks[i].doc_id for i, _ in bm25.search(normalize(q), 10)],
        "Dense (hashing)": lambda q: [chunks[i].doc_id for i, _ in dense.search(normalize(q), 10)],
        "Hybrid · RRF": lambda q: [r.chunk.doc_id for r in hybrid.search(q, top_k=10)],
    }
    out = {}
    for name, rank in systems.items():
        rankings = [(rank(q), expected) for q, expected in QUERIES]
        n = len(rankings)
        out[name] = {
            "Recall@1": sum(bool(r) and r[0] == e for r, e in rankings) / n,
            "Recall@3": sum(e in r[:3] for r, e in rankings) / n,
            "MRR": sum(1 / (r.index(e) + 1) if e in r else 0.0 for r, e in rankings) / n,
        }
    probes = ["قیمت دلار امروز چقدر است؟", "آب و هوای فردا چگونه است؟", "مبلغ قرارداد چقدر است؟"]
    out["_grounded"] = [assemble_answer(q, hybrid.search(q, top_k=3)).grounded for q in probes]
    out["_n_chunks"] = len(chunks)
    return out


def tile_band(y: float, width: int = 1200) -> str:
    """Row of rotated-square tile motifs."""
    cells = []
    for x in range(28, width - 20, 44):
        colour = TURQ if (x // 44) % 2 else TERRA
        cells.append(f'<rect x="{x}" y="{y}" width="13" height="13" fill="{colour}" opacity="0.85" '
                     f'transform="rotate(45 {x + 6.5} {y + 6.5})"/>')
    return "".join(cells)


def results_svg(m: dict) -> str:
    systems = ["BM25 only", "Dense (hashing)", "Hybrid · RRF"]
    metrics = ["Recall@1", "Recall@3", "MRR"]
    colours = {"BM25 only": TEAL, "Dense (hashing)": TURQ, "Hybrid · RRF": TERRA}
    x0, x1, top, row_h, bar_h = 300, 1010, 196, 118, 26
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="640" viewBox="0 0 1200 640" role="img">',
        f'<rect width="1200" height="640" fill="{PAPER}"/>',
        f'<rect width="1200" height="118" fill="{INK}"/>', tile_band(96),
        f'<text x="56" y="52" font-family="{SERIF}" font-size="34" fill="{PAPER}">Persian RAG Toolkit</text>',
        f'<text x="56" y="84" font-family="{SANS}" font-size="16" fill="{SAND}">'
        f'Retrieval on a labelled fixture · {len(DOCUMENTS)} documents · {len(QUERIES)} queries · '
        f'{m["_n_chunks"]} chunks · one relevant document per query</text>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + tick * (x1 - x0)
        parts.append(f'<line x1="{x:.0f}" y1="{top - 18}" x2="{x:.0f}" y2="{top + 3 * row_h - 34}" '
                     f'stroke="{SAND}" stroke-width="1.5"/>')
        parts.append(f'<text x="{x:.0f}" y="{top - 28}" text-anchor="middle" font-family="{SANS}" '
                     f'font-size="13" fill="{INK}">{tick:.2f}</text>')
    for i, metric in enumerate(metrics):
        y = top + i * row_h
        parts.append(f'<text x="56" y="{y + 52}" font-family="{SERIF}" font-size="23" fill="{INK}">{metric}</text>')
        for j, system in enumerate(systems):
            value = m[system][metric]
            by = y + j * (bar_h + 7)
            parts.append(f'<rect x="{x0}" y="{by}" width="{value * (x1 - x0):.1f}" height="{bar_h}" '
                         f'rx="4" fill="{colours[system]}"/>')
            parts.append(f'<text x="{x0 + value * (x1 - x0) + 12:.0f}" y="{by + 19}" '
                         f'font-family="{SANS}" font-size="15" font-weight="600" fill="{INK}">{value:.3f}</text>')
    legend_y = top + 3 * row_h - 6
    for j, system in enumerate(systems):
        lx = 300 + j * 240
        parts.append(f'<rect x="{lx}" y="{legend_y}" width="18" height="18" rx="3" fill="{colours[system]}"/>')
        parts.append(f'<text x="{lx + 26}" y="{legend_y + 15}" font-family="{SANS}" font-size="15" '
                     f'fill="{INK}">{escape(system)}</text>')
    grounded = m["_grounded"]
    parts.append(
        f'<text x="56" y="592" font-family="{SANS}" font-size="14.5" fill="{INK}">'
        f'Grounded-answer probes: supported question grounded = {grounded[2]}; '
        f'two unsupported questions refused (grounded = {grounded[0]}, {grounded[1]}).</text>')
    parts.append(
        f'<text x="56" y="618" font-family="{SANS}" font-size="14.5" fill="{INK}">'
        f'Dense leg is the offline hashing baseline — plug in a real embedder for production.</text>')
    parts.append(f'<text x="1144" y="618" text-anchor="end" font-family="{SANS}" font-size="13" '
                 f'fill="{TERRA}">atillai.ir</text></svg>')
    return "\n".join(parts)


def architecture_svg() -> str:
    boxes = [
        (48, 150, 196, 92, INK, PAPER, "Raw documents", "Arabic/Persian code points"),
        (292, 150, 196, 92, TEAL, PAPER, "normalize()", "code points · ZWNJ · digits"),
        (536, 150, 196, 92, TURQ, PAPER, "chunk_text()", "sentence-packed · offsets"),
    ]
    lanes = [
        (780, 84, 196, 78, TEAL, "BM25Index", "exact terms, codes, amounts"),
        (780, 238, 196, 78, TURQ, "DenseIndex", "your Embedder · paraphrase"),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="470" viewBox="0 0 1200 470" role="img">',
        f'<rect width="1200" height="470" fill="{PAPER}"/>', tile_band(24), tile_band(428),
        f'<text x="48" y="82" font-family="{SERIF}" font-size="30" fill="{INK}">Architecture — two retrieval lanes, one fused answer</text>',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{TERRA}"/></marker></defs>',
    ]
    for x, y, w, h, fill, fg, title, sub in boxes:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}"/>')
        parts.append(f'<text x="{x + w / 2}" y="{y + 40}" text-anchor="middle" font-family="{SERIF}" '
                     f'font-size="20" fill="{fg}">{escape(title)}</text>')
        parts.append(f'<text x="{x + w / 2}" y="{y + 66}" text-anchor="middle" font-family="{SANS}" '
                     f'font-size="13" fill="{fg}">{escape(sub)}</text>')
    for x, y, w, h, fill, title, sub in lanes:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="39" fill="{fill}"/>')
        parts.append(f'<text x="{x + w / 2}" y="{y + 34}" text-anchor="middle" font-family="{SERIF}" '
                     f'font-size="19" fill="{PAPER}">{escape(title)}</text>')
        parts.append(f'<text x="{x + w / 2}" y="{y + 57}" text-anchor="middle" font-family="{SANS}" '
                     f'font-size="12.5" fill="{PAPER}">{escape(sub)}</text>')
    # merge + answer, right column
    parts.append(f'<rect x="1004" y="150" width="150" height="92" rx="10" fill="{TERRA}"/>')
    parts.append(f'<text x="1079" y="190" text-anchor="middle" font-family="{SERIF}" font-size="19" '
                 f'fill="{PAPER}">RRF fusion</text>')
    parts.append(f'<text x="1079" y="214" text-anchor="middle" font-family="{SANS}" font-size="12.5" '
                 f'fill="{PAPER}">no score calibration</text>')
    parts.append(f'<rect x="430" y="330" width="620" height="64" rx="10" fill="{INK}"/>')
    parts.append(f'<text x="740" y="358" text-anchor="middle" font-family="{SERIF}" font-size="19" '
                 f'fill="{PAPER}">assemble_answer() — citations [n], or an explicit refusal</text>')
    parts.append(f'<text x="740" y="381" text-anchor="middle" font-family="{SANS}" font-size="13" '
                 f'fill="{SAND}">every sentence traceable to a chunk · grounded=False when unsupported</text>')
    arrows = [(244, 196, 286, 196), (488, 196, 530, 196), (732, 180, 774, 132),
              (732, 212, 774, 262), (976, 123, 1006, 168), (976, 277, 1006, 224),
              (1079, 242, 1079, 362), (1079, 362, 1056, 362)]
    for x1, y1, x2, y2 in arrows:
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{TERRA}" '
                     f'stroke-width="2.5" marker-end="url(#arr)"/>')
    parts.append(f'<text x="48" y="348" font-family="{SANS}" font-size="14.5" fill="{INK}">'
                 f'User query → normalize() → both lanes</text>')
    parts.append(f'<text x="48" y="376" font-family="{SANS}" font-size="14.5" fill="{INK}">'
                 f'Zero runtime dependencies ·</text>')
    parts.append(f'<text x="48" y="402" font-family="{SANS}" font-size="14.5" fill="{INK}">'
                 f'bring your own embedder and LLM</text></svg>')
    return "\n".join(parts)


def main() -> None:
    metrics = measure()
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "results.svg").write_text(results_svg(metrics), encoding="utf-8")
    (ASSETS / "architecture.svg").write_text(architecture_svg(), encoding="utf-8")
    for name in ("BM25 only", "Dense (hashing)", "Hybrid · RRF"):
        print(name, {k: round(v, 3) for k, v in metrics[name].items()})
    print("grounded probes:", metrics["_grounded"], "| chunks:", metrics["_n_chunks"])
    print("wrote", ASSETS / "results.svg", "and", ASSETS / "architecture.svg")


if __name__ == "__main__":
    main()
