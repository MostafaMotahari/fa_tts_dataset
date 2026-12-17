"""Multi-stage linguistic, register, prosody, and schema validator for Persian TTS rows."""

import re
from typing import Any

from pydantic import ValidationError

from fa_tts_dataset.duration import estimate_duration_sec
from fa_tts_dataset.schemas import DatasetRow, GeneratedUtterance, ValidationResult
from fa_tts_dataset.validation.persian_norm import (
    DIGIT_RE,
    LATIN_RE,
    SYMBOL_RE,
    count_persian_words,
    diacritic_density,
    normalize_persian_text,
    strip_diacritics_for_alignment,
    tokenize_persian_words,
)
from fa_tts_dataset.validation.phonemes import validate_phonemes

MIN_WORDS = 5
MAX_WORDS = 22
MIN_DIACRITIC_DENSITY = 0.45

# Unambiguous colloquial markers that must NOT appear in formal rows
COLLOQUIAL_MARKERS_RE = re.compile(
    r"(?:^|\s)(?:"
    r"می\u200c?رم|می\u200c?ری|می\u200c?ره|می\u200c?ریم|می\u200c?رین|می\u200c?رن|"
    r"نمی\u200c?رم|نمی\u200c?ری|نمی\u200c?ره|"
    r"می\u200c?شم|می\u200c?شی|می\u200c?شه|نمی\u200c?شه|"
    r"می\u200c?خوام|می\u200c?خوای|می\u200c?خواد|نمی\u200c?خوام|"
    r"می\u200c?گم|می\u200c?گی|می\u200c?گه|نمی\u200c?گم|"
    r"می\u200c?دونم|می\u200c?دونی|می\u200c?دونه|نمی\u200c?دونم|"
    r"می\u200c?تونم|می\u200c?تونی|می\u200c?تونه|نمی\u200c?تونم|"
    r"می\u200c?اد|نمی\u200c?اد|"
    r"بهم|بهت|بهش|بهمون|بهتون|بهشون|واسه|واسم|واست|واسش|خونه|چطوری|آره|دیگه|کدوم|"
    r"توش|ازش|باهاش|باهام|باهات|چیزه|همینه|بذار"
    r")(?:$|\s|[،.؟!])"
)

# Unambiguous literary/formal verb/conjunction forms that must NOT leak into colloquial rows
FORMAL_MARKERS_RE = re.compile(
    r"(?:^|\s)(?:"
    r"می\u200c?روم|می\u200c?روی|می\u200c?رود|می\u200c?رویم|می\u200c?روند|"
    r"نمی\u200c?روم|نمی\u200c?رود|"
    r"می\u200c?شوم|می\u200c?شود|نمی\u200c?شود|"
    r"می\u200c?خواهم|می\u200c?خواهی|می\u200c?خواهد|نمی\u200c?خواهم|"
    r"می\u200c?گویم|می\u200c?گویی|می\u200c?گوید|"
    r"می\u200c?دانم|می\u200c?دانی|می\u200c?داند|"
    r"می\u200c?توانم|می\u200c?توانی|می\u200c?تواند|"
    r"می\u200c?باشد|می\u200c?باشند|می\u200c?گردد|می\u200c?نماید|"
    r"چنانچه|بدین|لذا|زیرا"
    r")(?:$|\s|[،.؟!])"
)

WH_WORDS_RE = re.compile(
    r"(?:^|\s)(?:چرا|چطور|چطوری|کی|کجا|چی|چه|چند|چقدر|کدام|کدوم|چگونه|کیست|چیست)(?:$|\s|[،.؟!])"
)

CORRECTIVE_CUES_RE = re.compile(
    r"(?:^|\s)(?:نه|نخیر|نه\u200cخیر|منظورم|اشتباه|گفتم|بلکه|یعنی|در\s+واقع|عوضش|برعکس)(?:$|\s|[،.؟!])"
)


def validate_utterance(
    payload: GeneratedUtterance | dict[str, Any],
    *,
    expected_category: str | None = None,
    assigned_id: str | None = None,
) -> ValidationResult:
    """Run all schema, Unicode, normalization, diacritization, G2P, register, and prosody checks."""
    if not isinstance(payload, (GeneratedUtterance, dict)):
        return ValidationResult(is_valid=False, errors=["schema_error:expected_object"], raw_payload={"item": payload})
    raw_dict = payload.model_dump() if isinstance(payload, GeneratedUtterance) else dict(payload)

    try:
        item = (
            payload
            if isinstance(payload, GeneratedUtterance)
            else GeneratedUtterance.model_validate(payload)
        )
    except ValidationError as exc:
        return ValidationResult(
            is_valid=False,
            errors=[f"schema_error:{exc.errors()[0]['msg']}"],
            raw_payload=raw_dict,
        )

    errors: list[str] = []
    warnings: list[str] = []

    if expected_category and item.category != expected_category:
        errors.append(f"category_mismatch:expected={expected_category},got={item.category}")

    # 1. Normalize Persian Unicode & whitespace safely
    raw_text, w_raw = normalize_persian_text(item.raw_text, is_raw=True)
    norm_text, w_norm = normalize_persian_text(item.normalized_text, is_raw=False)
    diac_text, w_diac = normalize_persian_text(item.diacritized_text, is_raw=False)
    warnings.extend(w_raw + w_norm + w_diac)

    if not raw_text or not norm_text or not diac_text:
        errors.append("empty_text_field")

    # 2. Normalized text must be 100% spoken Persian (no digits, no Latin, no symbols)
    if DIGIT_RE.search(norm_text):
        errors.append("unexpanded_digits_in_normalized_text")
    if LATIN_RE.search(norm_text):
        errors.append("untransliterated_latin_in_normalized_text")
    if SYMBOL_RE.search(norm_text):
        errors.append("unexpanded_symbol_in_normalized_text")

    if DIGIT_RE.search(diac_text):
        errors.append("digits_in_diacritized_text")
    if LATIN_RE.search(diac_text):
        errors.append("latin_in_diacritized_text")

    # 3. Word count bounds (5 to 22 words on spoken form)
    actual_wc = count_persian_words(norm_text)
    if actual_wc < MIN_WORDS or actual_wc > MAX_WORDS:
        errors.append(f"word_count_out_of_bounds:{actual_wc}")
    elif item.word_count != actual_wc:
        warnings.append(f"synced_word_count:model={item.word_count},actual={actual_wc}")

    # 4. Diacritized vs Normalized structural alignment & diacritic density
    norm_skeleton = strip_diacritics_for_alignment(norm_text)
    diac_skeleton = strip_diacritics_for_alignment(diac_text)
    if norm_skeleton != diac_skeleton:
        errors.append("diacritized_normalized_mismatch")

    marks, diac_wc, density = diacritic_density(diac_text)
    if diac_wc > 0 and (marks < 2 or density < MIN_DIACRITIC_DENSITY):
        errors.append(f"insufficient_diacritics:marks={marks},density={density:.2f}")

    # 5. Phoneme inventory & G2P rules
    phon_ok, cleaned_phonemes, phon_errors, phon_warnings = validate_phonemes(
        item.phonemes,
        normalized_text=norm_text,
        diacritized_text=diac_text,
    )
    errors.extend(phon_errors)
    warnings.extend(phon_warnings)

    # 6. Register consistency checks
    if item.register == "formal":
        if COLLOQUIAL_MARKERS_RE.search(norm_text):
            errors.append("colloquial_leak_in_formal_row")
    else:
        if FORMAL_MARKERS_RE.search(norm_text):
            errors.append("formal_leak_in_colloquial_row")

    # 7. Tone & punctuation alignment checks
    if item.tone in ("question_yes_no", "question_wh"):
        if not norm_text.endswith("؟"):
            errors.append("question_missing_persian_qmark")
        if cleaned_phonemes and not cleaned_phonemes.endswith("?"):
            errors.append("question_phonemes_missing_qmark")
        if (
            item.tone == "question_yes_no"
            and item.register == "colloquial"
            and "آیا" in tokenize_persian_words(norm_text)
        ):
            errors.append("colloquial_yes_no_contains_aya")
        if item.tone == "question_wh" and not WH_WORDS_RE.search(norm_text):
            errors.append("question_wh_missing_interrogative_word")
    elif item.tone == "corrective" and not (
        CORRECTIVE_CUES_RE.search(norm_text) or "،" in norm_text or "," in norm_text
    ):
        warnings.append("corrective_weak_contrast_cue")

    # 8. Category-specific sanity checks
    if item.category == "numeric" and not (DIGIT_RE.search(raw_text) or SYMBOL_RE.search(raw_text)):
        errors.append("numeric_raw_text_missing_digits_or_symbols")
    if item.category == "code_switch" and not LATIN_RE.search(raw_text):
        errors.append("code_switch_raw_text_missing_english_token")

    if errors:
        return ValidationResult(
            is_valid=False,
            errors=errors,
            warnings=sorted(set(warnings)),
            raw_payload=raw_dict,
        )

    duration_sec = estimate_duration_sec(cleaned_phonemes)
    final_row = DatasetRow(
        id=assigned_id or item.id,
        category=item.category,
        register=item.register,
        tone=item.tone,
        raw_text=raw_text,
        normalized_text=norm_text,
        diacritized_text=diac_text,
        phonemes=cleaned_phonemes,
        word_count=actual_wc,
        duration_sec=duration_sec,
    )
    return ValidationResult(
        is_valid=True,
        row=final_row,
        errors=[],
        warnings=sorted(set(warnings)),
        raw_payload=raw_dict,
    )
