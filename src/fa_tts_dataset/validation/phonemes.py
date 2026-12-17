"""Strict Persian 29-phoneme IPA inventory and G2P consistency verification."""

import re

from fa_tts_dataset.schemas import (
    ALL_ALLOWED_PHONEME_TOKENS,
    ALLOWED_PHONEMES,
    BOUNDARY_TOKEN,
    CONSONANTS,
    PAUSE_TOKENS,
    VOWELS,
)

__all__ = [
    "ALL_ALLOWED_PHONEME_TOKENS",
    "ALLOWED_PHONEMES",
    "BOUNDARY_TOKEN",
    "CONSONANTS",
    "PAUSE_TOKENS",
    "VOWELS",
    "normalize_phonemes",
    "validate_phonemes",
]

# Explicit forbidden English digraphs or wrong IPA symbols
FORBIDDEN_TOKEN_PATTERNS: frozenset[str] = frozenset(
    {"sh", "ch", "kh", "gh", "zh", "aa", "ee", "oo", "r", "a", "y", "w", "'", "ɑ"}
)

# Map Persian consonant letters carrying tashdid (ـّ) to expected IPA consonant(s)
PERSIAN_CONSONANT_TO_IPA: dict[str, tuple[str, ...]] = {
    "ب": ("b",),
    "پ": ("p",),
    "ت": ("t",),
    "ط": ("t",),
    "ث": ("s",),
    "س": ("s",),
    "ص": ("s",),
    "ج": ("dʒ",),
    "چ": ("tʃ",),
    "ح": ("h",),
    "ه": ("h",),
    "خ": ("x",),
    "د": ("d",),
    "ذ": ("z",),
    "ز": ("z",),
    "ض": ("z",),
    "ظ": ("z",),
    "ر": ("ɾ",),
    "ژ": ("ʒ",),
    "ش": ("ʃ",),
    "غ": ("q",),
    "ق": ("q",),
    "ف": ("f",),
    "ک": ("k",),
    "گ": ("ɡ",),
    "ل": ("l",),
    "م": ("m",),
    "ن": ("n",),
    "و": ("v",),
    "ی": ("j",),
    "ع": ("ʔ",),
}

# Known silent-و roots after خ where 'x v' must NOT appear
SILENT_KHV_RE = re.compile(r"خو(ا|یش|ش)")

_ATTACHED_PUNCT_RE = re.compile(r"^(.+?)([.,?!]+)$")


def normalize_phonemes(phonemes: str) -> tuple[str, list[str]]:
    """Normalize harmless formatting confusables in phoneme sequences.

    - Maps ASCII 'g' (U+0067) to IPA 'ɡ' (U+0261) with a warning.
    - Detaches trailing punctuation glued to a token (e.g. 'ɾ i?' -> 'ɾ i ?').
    - Strips leading/trailing '|' or redundant '|' adjacent to terminal punctuation.
    """
    warnings: list[str] = []
    raw_tokens = phonemes.strip().split()
    if not raw_tokens:
        return "", warnings

    cleaned_tokens: list[str] = []
    repaired_ascii_g = False
    detached_punct = False

    for tok in raw_tokens:
        if "g" in tok:
            tok = tok.replace("g", "ɡ")
            repaired_ascii_g = True

        # Split e.g. "i?" into ["i", "?"] if punctuation got attached
        m = _ATTACHED_PUNCT_RE.match(tok)
        if m and tok not in PAUSE_TOKENS:
            prefix, suffix = m.group(1), m.group(2)
            cleaned_tokens.append(prefix)
            cleaned_tokens.extend(list(suffix))
            detached_punct = True
        else:
            cleaned_tokens.append(tok)

    if repaired_ascii_g:
        warnings.append("repaired_ascii_g_to_ipa")
    if detached_punct:
        warnings.append("detached_phoneme_punctuation")

    # Remove leading/trailing '|' and '|' directly preceding terminal punctuation
    while cleaned_tokens and cleaned_tokens[0] == BOUNDARY_TOKEN:
        cleaned_tokens.pop(0)
    while cleaned_tokens and cleaned_tokens[-1] == BOUNDARY_TOKEN:
        cleaned_tokens.pop()

    collapsed: list[str] = []
    for tok in cleaned_tokens:
        if tok in (".", "?", "!") and collapsed and collapsed[-1] == BOUNDARY_TOKEN:
            collapsed.pop()
        if tok == BOUNDARY_TOKEN and collapsed and collapsed[-1] == BOUNDARY_TOKEN:
            continue
        collapsed.append(tok)

    return " ".join(collapsed), warnings


def validate_phonemes(
    phonemes: str,
    *,
    normalized_text: str = "",
    diacritized_text: str = "",
) -> tuple[bool, str, list[str], list[str]]:
    """Validate normalized phoneme string against inventory and Persian G2P invariants.

    Returns (is_valid, cleaned_phonemes, errors, warnings).
    """
    cleaned, warnings = normalize_phonemes(phonemes)
    errors: list[str] = []

    if not cleaned:
        return False, cleaned, ["empty_phonemes"], warnings

    tokens = cleaned.split(" ")

    bad_tokens: list[str] = []
    forbidden_hits: list[str] = []
    for tok in tokens:
        if tok in ALL_ALLOWED_PHONEME_TOKENS:
            continue
        if tok.lower() in FORBIDDEN_TOKEN_PATTERNS or any(
            dig in tok.lower() for dig in ("sh", "ch", "kh", "gh", "zh", "aa", "ee", "oo")
        ):
            forbidden_hits.append(tok)
        else:
            bad_tokens.append(tok)

    if forbidden_hits:
        errors.append(f"forbidden_phoneme_tokens:{','.join(sorted(set(forbidden_hits)))}")
    if bad_tokens:
        errors.append(f"unknown_phoneme_tokens:{','.join(sorted(set(bad_tokens)))}")

    # Ensure at least one actual phoneme token exists (not just punctuation/pipes)
    phoneme_only = [tok for tok in tokens if tok in ALLOWED_PHONEMES]
    if not phoneme_only:
        errors.append("no_valid_phonemes")

    # Silent-و after خ check (e.g., خواب / خواهر / خوش must never emit 'x v')
    if normalized_text and SILENT_KHV_RE.search(normalized_text):
        for i in range(len(tokens) - 1):
            if tokens[i] == "x" and tokens[i + 1] == "v":
                errors.append("silent_vav_after_khe_pronounced_as_v")
                break

    # Gemination (tashdid ـّ) verification against phoneme sequence
    if diacritized_text and "\u0651" in diacritized_text:
        for idx, ch in enumerate(diacritized_text):
            if ch != "\u0651":
                continue
            # Scan backwards past any short vowel to find the geminated consonant letter
            j = idx - 1
            while j >= 0 and diacritized_text[j] in "\u064e\u064f\u0650\u0652":
                j -= 1
            if j >= 0 and diacritized_text[j] in PERSIAN_CONSONANT_TO_IPA:
                expected_ipas = PERSIAN_CONSONANT_TO_IPA[diacritized_text[j]]
                # Ignore word-final tashdid which can occasionally degeminate in casual forms
                is_word_end = idx + 1 >= len(diacritized_text) or diacritized_text[idx + 1] in " \u200c.,!؟"
                if is_word_end:
                    continue
                found_geminate = any(
                    tokens[k] == ipa and tokens[k + 1] == ipa
                    for ipa in expected_ipas
                    for k in range(len(tokens) - 1)
                )
                if not found_geminate:
                    errors.append(f"missing_tashdid_gemination:{diacritized_text[j]}")

    # Check word-boundary count sanity: '|' count shouldn't wildly diverge from word count
    if normalized_text and not errors:
        word_segments = cleaned.count(BOUNDARY_TOKEN) + 1
        norm_words = len([w for w in normalized_text.split() if w.strip(".,!؟?،؛")])
        if norm_words >= 5 and abs(word_segments - norm_words) > max(3, norm_words // 2):
            warnings.append(f"boundary_count_skew:pipes={word_segments},words={norm_words}")

    return len(errors) == 0, cleaned, errors, warnings
