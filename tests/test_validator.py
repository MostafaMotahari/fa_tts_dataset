"""Tests for end-to-end utterance validation across registers, tones, and categories."""

from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.schemas import GeneratedUtterance
from fa_tts_dataset.validation.validator import validate_utterance


def test_all_system_few_shots_pass_strict_validator() -> None:
    for ex in FEW_SHOT_EXAMPLES:
        res = validate_utterance(ex, expected_category=ex.category)
        assert res.is_valid, f"{ex.id} failed validation: {res.errors}"
        assert res.row is not None
        assert res.row.duration_sec > 2.0


def test_rejects_unexpanded_digits_or_english_in_normalized_text() -> None:
    bad = FEW_SHOT_EXAMPLES[4].model_copy(
        update={
            "normalized_text": "گزارش مالی ۱۴۰۵/۰۹/۲۴ با رشد سه و نیم درصد منتشر شد.",
        }
    )
    res = validate_utterance(bad)
    assert not res.is_valid
    assert "unexpanded_digits_in_normalized_text" in res.errors

    bad_cs = FEW_SHOT_EXAMPLES[5].model_copy(
        update={
            "normalized_text": "فایل PDF گزارش رو توی ای پی آی جدید آپلود کردم و لینکشو برات فرستادم.",
        }
    )
    res_cs = validate_utterance(bad_cs)
    assert not res_cs.is_valid
    assert "untransliterated_latin_in_normalized_text" in res_cs.errors


def test_rejects_register_leakage() -> None:
    formal_with_colloquial = GeneratedUtterance(
        id="narr_99",
        category="narrative",
        register="formal",
        tone="neutral",
        raw_text="او گفت که واسه فردا می‌رم خونه و استراحت می‌کنم.",
        normalized_text="او گفت که واسه فردا می‌رم خونه و استراحت می‌کنم.",
        diacritized_text="او گُفت کِه واسِه فَردا می‌رَم خونه و اِستِراحَت می‌کُنَم.",
        phonemes="ʔ u | ɡ o f t | k e | v ɒ s e | f æ ɾ d ɒ | m i ɾ æ m | x u n e | o | ʔ e s t e ɾ ɒ h æ t | m i k o n æ m .",
        word_count=10,
    )
    res = validate_utterance(formal_with_colloquial)
    assert not res.is_valid
    assert "colloquial_leak_in_formal_row" in res.errors

    # Ensure formal "رَوِش" (method) is NOT falsely flagged as colloquial "روش"
    formal_with_ravesh = GeneratedUtterance(
        id="narr_100",
        category="narrative",
        register="formal",
        tone="neutral",
        raw_text="این روش علمی برای آموزش زبان فارسی بسیار کارآمد است.",
        normalized_text="این روش علمی برای آموزش زبان فارسی بسیار کارآمد است.",
        diacritized_text="این رَوِشِ عِلمی بَرایِ آموزِشِ زَبانِ فارسی بِسیار کارآمَد اَست.",
        phonemes="ʔ i n | ɾ æ v e ʃ e | ʔ e l m i | b æ ɾ ɒ j e | ʔ ɒ m u z e ʃ e | z æ b ɒ n e | f ɒ ɾ s i | b e s j ɒ ɾ | k ɒ ɾ ɒ m æ d | ʔ æ s t .",
        word_count=10,
    )
    res_ok = validate_utterance(formal_with_ravesh)
    assert res_ok.is_valid, res_ok.errors


def test_rejects_colloquial_yes_no_with_aya_and_missing_wh() -> None:
    bad_yn = FEW_SHOT_EXAMPLES[2].model_copy(
        update={
            "raw_text": "آیا الان وقت داری بریم یه سر به خونه‌ی دایی بزنیم؟",
            "normalized_text": "آیا الان وقت داری بریم یه سر به خونه‌ی دایی بزنیم؟",
            "diacritized_text": "آیا اَلان وَقت داری بِریم یِه سَر بِه خونه‌یِ دایی بِزَنیم؟",
        }
    )
    res = validate_utterance(bad_yn)
    assert not res.is_valid
    assert "colloquial_yes_no_contains_aya" in res.errors

    bad_wh = FEW_SHOT_EXAMPLES[2].model_copy(
        update={"tone": "question_wh"}
    )
    res_wh = validate_utterance(bad_wh)
    assert not res_wh.is_valid
    assert "question_wh_missing_interrogative_word" in res_wh.errors


def test_rejects_diacritized_word_mismatch_and_low_diacritics() -> None:
    mismatch = FEW_SHOT_EXAMPLES[0].model_copy(
        update={
            "diacritized_text": "کِتاب‌هایِ جَدیدِ کِتابخانه با دِقَّتِ فَراوان دَر قَفَسه‌هایِ چوبی چیده شُده‌اَند.",
        }
    )
    res = validate_utterance(mismatch)
    assert not res.is_valid
    assert "diacritized_normalized_mismatch" in res.errors

    low_diac = FEW_SHOT_EXAMPLES[0].model_copy(
        update={
            "diacritized_text": "کتاب‌های قدیمی کتابخانه با دقت فراوان در قفسه‌های چوبی چیده شده‌اند.",
        }
    )
    res2 = validate_utterance(low_diac)
    assert not res2.is_valid
    assert any(e.startswith("insufficient_diacritics") for e in res2.errors)


def test_rejects_word_count_out_of_bounds() -> None:
    too_short = GeneratedUtterance(
        id="conv_00002",
        category="dialogue",
        register="colloquial",
        tone="neutral",
        raw_text="الان میام خونه.",
        normalized_text="الان میام خونه.",
        diacritized_text="اَلان میام خونه.",
        phonemes="ʔ æ l ɒ n | m i j ɒ m | x u n e .",
        word_count=3,
    )
    res = validate_utterance(too_short)
    assert not res.is_valid
    assert "word_count_out_of_bounds:3" in res.errors
