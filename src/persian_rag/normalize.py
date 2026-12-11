"""Persian text normalisation.

Persian text arriving from OCR, keyboards and the web mixes Arabic and
Persian code points (ي/ی, ك/ک), three digit systems, optional diacritics and
inconsistent use of the zero-width non-joiner (ZWNJ, U+200C). Retrieval and
embedding models treat those variants as different tokens, so normalisation
is the single highest-leverage preprocessing step for Persian RAG.

The rules here are deliberately conservative and deterministic: they never
guess at meaning, they only collapse orthographic variants that are
unambiguous in modern written Persian.
"""
from __future__ import annotations

import re
import unicodedata

ZWNJ = "\u200c"

# Arabic -> Persian code-point unification.
_CHAR_MAP = {
    "\u064a": "\u06cc",  # ي -> ی
    "\u0649": "\u06cc",  # ى -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u0629": "\u0647",  # ة -> ه
    "\u0624": "\u0648",  # ؤ -> و
    "\u0625": "\u0627",  # إ -> ا
    "\u0623": "\u0627",  # أ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
    "\u06c0": "\u0647",  # ۀ -> ه
    "\u0640": "",          # tatweel (kashida) removed
}
# Arabic vowel marks / diacritics (fatha, damma, kasra, shadda, ...).
_DIACRITICS = re.compile("[\u064b-\u0652\u0670]")
_FA_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_DIGIT_MAP = {ord(c): str(i) for i, c in enumerate(_FA_DIGITS)}
_DIGIT_MAP.update({ord(c): str(i) for i, c in enumerate(_AR_DIGITS)})

# Verb prefixes that must join to the verb stem with ZWNJ, not a space.
_PREFIX_RE = re.compile(r"(?<![\w" + ZWNJ + r"])(ن?می)\s+(?=[\w])")
# Suffixes that must join to the preceding word with ZWNJ.
_SUFFIX_RE = re.compile(
    r"\s+(هایی|های|ها|ترین|تر|ام|ات|اش|مان|تان|شان)(?=[\s\.,;:!?؟،؛:»\)\]]|$)"
)
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([\.,;:!?؟،؛:»])")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_ZWNJ = re.compile(ZWNJ + "{2,}")


def unify_digits(text: str) -> str:
    """Convert Persian (۰-۹) and Arabic-Indic (٠-٩) digits to ASCII 0-9."""
    return text.translate(_DIGIT_MAP)


def normalize(
    text: str,
    *,
    digits: bool = True,
    diacritics: bool = True,
    zwnj: bool = True,
    punctuation_spacing: bool = True,
) -> str:
    """Normalise Persian text for indexing and querying.

    Args:
        text: Raw input text.
        digits: Convert Persian/Arabic-Indic digits to ASCII.
        diacritics: Strip Arabic vowel marks.
        zwnj: Repair ZWNJ usage around the verb prefixes می/نمی and common
            suffixes (ها، تر، ترین، ...), and collapse repeated ZWNJ.
        punctuation_spacing: Remove spaces before punctuation.

    Returns:
        The normalised text. The function is idempotent:
        ``normalize(normalize(x)) == normalize(x)``.

    Example:
        >>> normalize("مي خواهم كتاب ها را بخوانم")
        'می‌خواهم کتاب‌ها را بخوانم'
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    for src, dst in _CHAR_MAP.items():
        text = text.replace(src, dst)
    if diacritics:
        text = _DIACRITICS.sub("", text)
    if digits:
        text = unify_digits(text)
    # Normalise exotic spaces (NBSP, narrow NBSP, ...) to a plain space,
    # but keep ZWNJ, which is semantically meaningful in Persian.
    text = re.sub(r"[\u00a0\u202f\u2000-\u200a]", " ", text)
    if zwnj:
        text = _PREFIX_RE.sub(r"\1" + ZWNJ, text)
        text = _SUFFIX_RE.sub(ZWNJ + r"\1", text)
        text = _MULTI_ZWNJ.sub(ZWNJ, text)
        text = text.replace(" " + ZWNJ, ZWNJ).replace(ZWNJ + " ", ZWNJ)
    if punctuation_spacing:
        text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()
