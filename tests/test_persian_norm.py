"""Tests for Persian Unicode normalization, ZWNJ repair, and diacritic alignment."""

from fa_tts_dataset.validation.persian_norm import (
    count_persian_words,
    diacritic_density,
    normalize_persian_text,
    normalized_dedup_hash,
    strip_diacritics_for_alignment,
)


def test_arabic_chars_and_zwnj_repaired() -> None:
    raw = "من ميخواهم به خانهها و كتابهايم بروم?"
    cleaned, warnings = normalize_persian_text(raw, is_raw=True)
    assert "ك" not in cleaned
    assert "ي" not in cleaned
    assert "می\u200cخواهم" in cleaned
    assert "خانه\u200cها" in cleaned
    assert "کتاب\u200cهایم" in cleaned
    assert cleaned.endswith("؟")
    assert "normalized_arabic_letters" in warnings
    assert "repaired_missing_zwnj" in warnings
    assert "normalized_persian_question_mark" in warnings


def test_safe_zwnj_does_not_corrupt_non_prefix_mi_words() -> None:
    text = "میوه تازه روی میز میدان قرار دارد."
    cleaned, _ = normalize_persian_text(text)
    assert "میوه" in cleaned
    assert "میز" in cleaned
    assert "میدان" in cleaned
    assert "می\u200cوه" not in cleaned


def test_diacritic_alignment_handles_ezafe_and_tanwin() -> None:
    norm = "خانه ما و پای میز معمولا تمیز است."
    diac = "خانه‌یِ ما و پایِ میز مَعمولاً تَمیز اَست."
    assert strip_diacritics_for_alignment(norm) == strip_diacritics_for_alignment(diac)
    marks, wc, density = diacritic_density(diac)
    assert wc == 8
    assert marks >= 5
    assert density >= 0.5


def test_word_count_and_dedup_hash() -> None:
    t1 = "کتاب‌های جدید من روی میز است."
    t2 = "کتاب‌های جدید من، روی میز است!"
    assert count_persian_words(t1) == 6
    assert normalized_dedup_hash(t1) == normalized_dedup_hash(t2)
