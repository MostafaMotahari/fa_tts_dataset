"""Phoneme-weighted Persian speech duration estimation."""

from fa_tts_dataset.schemas import CONSONANTS, PAUSE_TOKENS, VOWELS

VOWEL_DURATION_SEC = 0.095
CONSONANT_DURATION_SEC = 0.068
WORD_BOUNDARY_SEC = 0.020
COMMA_PAUSE_SEC = 0.240
TERMINAL_PAUSE_SEC = 0.300
UTTERANCE_PADDING_SEC = 0.200


def estimate_duration_sec(phonemes: str) -> float:
    """Estimate natural spoken duration in seconds from validated phoneme tokens.

    Calibrated so 5-22 word Persian utterances (~28-120 phonemes) span ~2.5-10.0s.
    """
    tokens = [tok for tok in phonemes.strip().split() if tok]
    if not tokens:
        return 0.0

    total = UTTERANCE_PADDING_SEC
    for tok in tokens:
        if tok in VOWELS:
            total += VOWEL_DURATION_SEC
        elif tok in CONSONANTS:
            total += CONSONANT_DURATION_SEC
        elif tok == "|":
            total += WORD_BOUNDARY_SEC
        elif tok == ",":
            total += COMMA_PAUSE_SEC
        elif tok in (".", "?", "!"):
            total += TERMINAL_PAUSE_SEC
        elif tok in PAUSE_TOKENS:
            total += COMMA_PAUSE_SEC
        else:
            # Defensive fallback for unexpected tokens if called before strict validation
            total += CONSONANT_DURATION_SEC

    return round(total, 2)
