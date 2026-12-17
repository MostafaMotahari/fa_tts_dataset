"""Tests for strict 29-phoneme IPA validation and Persian G2P rules."""

from fa_tts_dataset.validation.phonemes import ALLOWED_PHONEMES, validate_phonemes


def test_inventory_count_is_exact_29() -> None:
    assert len(ALLOWED_PHONEMES) == 29


def test_valid_phoneme_sequence_passes() -> None:
    ok, cleaned, errors, warnings = validate_phonemes(
        "h u ʃ e | m æ s n u ʔ i | x o b | ʔ æ s t ."
    )
    assert ok
    assert not errors
    assert not warnings
    assert cleaned.endswith(".")


def test_ascii_g_is_repaired_to_ipa_script_g() -> None:
    ok, cleaned, errors, warnings = validate_phonemes("g o l e | z æ ɾ d .")
    assert ok
    assert not errors
    assert "repaired_ascii_g_to_ipa" in warnings
    assert cleaned.startswith("ɡ ")


def test_forbidden_digraphs_and_trill_r_rejected() -> None:
    for bad in [
        "sh æ b | o | ɾ u z .",
        "s æ l ɒ m | ch e t o r i ?",
        "x o b | r æ f t .",
        "gh æ z ɒ | x o ɾ d .",
    ]:
        ok, _, errors, _ = validate_phonemes(bad)
        assert not ok
        assert errors


def test_silent_vav_after_khe_rejected_if_v_emitted() -> None:
    ok, _, errors, _ = validate_phonemes(
        "x v ɒ b e | x u b .",
        normalized_text="خواب خوب.",
    )
    assert not ok
    assert "silent_vav_after_khe_pronounced_as_v" in errors


def test_tashdid_gemination_enforced() -> None:
    ok, _, errors, _ = validate_phonemes(
        "t æ l æ f o z e | d o ɾ o s t .",
        normalized_text="تلفظ درست.",
        diacritized_text="تَلَفُّظِ دُرُست.",
    )
    assert not ok
    assert "missing_tashdid_gemination:ف" in errors

    ok2, _, errors2, _ = validate_phonemes(
        "t æ l æ f f o z e | d o ɾ o s t .",
        normalized_text="تلفظ درست.",
        diacritized_text="تَلَفُّظِ دُرُست.",
    )
    assert ok2
    assert not errors2
