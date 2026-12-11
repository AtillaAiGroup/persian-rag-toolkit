from persian_rag import normalize, tokenize, unify_digits

ZWNJ = "\u200c"

def test_arabic_codepoints_unified():
    # Arabic ي/ك become Persian ی/ک
    assert normalize("علي كريم") == "علی کریم"

def test_zwnj_prefix_and_suffix():
    assert normalize("مي خواهم كتاب ها را بخوانم") == f"می{ZWNJ}خواهم کتاب{ZWNJ}ها را بخوانم"
    assert normalize("نمی توانم") == f"نمی{ZWNJ}توانم"

def test_digits_unified():
    assert unify_digits("۱۴۰۳ و ١٢٣") == "1403 و 123"
    assert normalize("سال ۱۴۰۳") == "سال 1403"

def test_diacritics_and_tatweel_removed():
    assert normalize("کِتابـــ") == "کتاب"

def test_idempotent():
    samples = ["مي خواهم كتاب ها را در سال ۱۴۰۳ بخوانم .", "تهران ، پایتخت ایران است !"]
    for s in samples:
        assert normalize(normalize(s)) == normalize(s)

def test_punctuation_spacing():
    assert normalize("سلام ، دنیا !") == "سلام، دنیا!"

def test_tokenize_emits_zwnj_parts():
    toks = tokenize("کتاب‌ها را خواندم")
    assert "کتاب‌ها" in toks and "کتاب" in toks

def test_tokenize_stopwords():
    assert "را" not in tokenize("کتاب را خواندم", stopwords=True)
