"""Tests for phoneme-weighted Persian TTS duration estimation."""

from fa_tts_dataset.duration import estimate_duration_sec
from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES


def test_duration_bounds_for_few_shot_examples() -> None:
    for ex in FEW_SHOT_EXAMPLES:
        dur = estimate_duration_sec(ex.phonemes)
        assert 2.5 <= dur <= 10.5, f"{ex.id} duration {dur} out of expected TTS range"


def test_empty_phonemes_returns_zero() -> None:
    assert estimate_duration_sec("") == 0.0
    assert estimate_duration_sec("   ") == 0.0


def test_pauses_increase_duration() -> None:
    plain = "s æ l ɒ m | x u b i ."
    with_comma = "s æ l ɒ m , | x u b i ."
    assert estimate_duration_sec(with_comma) > estimate_duration_sec(plain)
