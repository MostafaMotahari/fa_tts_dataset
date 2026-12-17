"""Persian Unicode hygiene, ZWNJ repair helpers, and diacritic-alignment utilities."""

import hashlib
import re

ZWNJ = "\u200c"

# Standard Persian diacritics & tashdid / sukun / tanwin / superscript alef / hamza above
DIACRITIC_CHARS = frozenset(
    {
        "\u064b",  # fathatan
        "\u064c",  # dammatan
        "\u064d",  # kasratan
        "\u064e",  # fatha (ـَ)
        "\u064f",  # damma (ـُ)
        "\u0650",  # kasra (ـِ)
        "\u0651",  # shadda / tashdid (ـّ)
        "\u0652",  # sukun (ـْ)
        "\u0654",  # hamza above (ٔ)
        "\u0670",  # superscript alef
    }
)
SHORT_VOWEL_AND_TASHDID_RE = re.compile(r"[\u064e\u064f\u0650\u0651]")
ALL_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")

ARABIC_TO_PERSIAN_MAP = str.maketrans(
    {
        "\u0643": "\u06a9",  # ك -> ک
        "\u064a": "\u06cc",  # ي -> ی
        "\u0649": "\u06cc",  # ى -> ی
        "\u06c0": "\u0647\u200c\u06cc",  # ۀ -> ه‌ی
        "\u06c1": "\u0647",  # ہ -> ه
        "\u06d5": "\u0647",  # ە -> ه
    }
)

ARABIC_INDIC_TO_PERSIAN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")

# Safe, high-precision missing-ZWNJ verb prefixes (می / نمی + inflected verb forms)
_END = r"(?:م|ی|د|یم|ید|ند)"
_COLLOQ_END = r"(?:م|ی|ه|یم|ین|ن)"
_MI_VERB_STEMS = (
    rf"خواه{_END}|خواست(?:{_END})?|خوا(?:م|ی|د|یم|ین|ن)|"
    rf"رو{_END}|رم|ره|ریم|رن|"
    rf"شو{_END}|شد(?:{_END})?|شم|شه|شیم|شن|"
    rf"گوی{_END}|گم|گه|گیم|گن|"
    rf"توان(?:{_END})?|تون{_COLLOQ_END}|"
    rf"دان{_END}|دون{_COLLOQ_END}|"
    rf"بین{_END}|کن{_END}|ده{_END}|گیر{_END}|"
    rf"آی{_END}|بر{_END}|گذار{_END}|زار{_END}|گذر{_END}|"
    rf"فرست{_END}|نویس{_END}|خور{_END}|پوش{_END}|فهم{_END}|"
    rf"شناس{_END}|مان{_END}|مون{_COLLOQ_END}|رس{_END}|گرد{_END}|"
    rf"یاب{_END}|پذیر{_END}|خر{_END}|فروش{_END}|"
    rf"خند{_END}|ساز{_END}|سپار{_END}|شمار{_END}|فرمای{_END}|"
    rf"نشین{_END}|ایست{_END}"
)
MISSING_MI_ZWNJ_RE = re.compile(
    rf"(?<![\u0621-\u06ff\u200c])(ن?می)({_MI_VERB_STEMS})\b"
)

# Silent-ه followed immediately by plural suffix ها/های/هایم... without ZWNJ (e.g., خانهها -> خانه‌ها)
MISSING_HEH_PLURAL_ZWNJ_RE = re.compile(
    r"([\u0621-\u06ff]*\u0647)(ها(?:ی(?:[متش]|مان|تان|شان)?)?)\b"
)

# Silent-ه followed immediately by ezafe یِ without ZWNJ (خانهیِ -> خانه‌یِ)
MISSING_HEH_EZAFE_ZWNJ_RE = re.compile(r"(\u0647)(\u06cc\u0650)")

# Common words ending in consonants where plural ها is frequently glued without ZWNJ in LLM output
_COMMON_NOUN_PLURAL_ZWNJ_RE = re.compile(
    r"\b(کتاب|ماشین|درخت|دوست|روز|شهر|کودک|مادر|پدر|برادر|خواهر|دانشگاه|خیابان|اتاق|گوشی|عکس|فیلم|ساعت|مسئله|پروژه)(ها(?:ی(?:[متش]|مان|تان|شان)?)?)\b"
)

DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06f0-\u06f9]")
LATIN_RE = re.compile(r"[A-Za-z]")
SYMBOL_RE = re.compile(r"[%٪/$€£¥@#+=*\\^~<>{}[\]|]")
PUNCT_ONLY_RE = re.compile(r"^[.,!؟?\u060c\u061b:؛«»\"'()\-—–…]+$")
STRIP_PUNCT_RE = re.compile(r"[.,!؟?\u060c\u061b:؛«»\"'()\-—–…]+")
MULTISPACE_RE = re.compile(r"\s+")

# Persian question mark normalization in Persian text fields
ASCII_QMARK_BETWEEN_PERSIAN_RE = re.compile(r"([\u0621-\u06ff\u064b-\u065f])\s*\?")


def normalize_persian_text(
    text: str,
    *,
    is_raw: bool = False,
    repair_zwnj: bool = True,
) -> tuple[str, list[str]]:
    """Apply safe, deterministic Persian Unicode and whitespace normalization.

    Returns (cleaned_text, warnings).
    """
    warnings: list[str] = []
    cleaned = text.strip()

    # Replace zero-width joiners/spaces/LRM/RLM artifacts except legitimate ZWNJ
    cleaned = cleaned.replace("\u200b", "").replace("\u200e", "").replace("\u200f", "")
    cleaned = cleaned.replace("\ufeff", "")
    # Remove stray tatweel (kashida) unless isolated
    if "\u0640" in cleaned:
        cleaned = cleaned.replace("\u0640", "")
        warnings.append("stripped_tatweel")

    translated = cleaned.translate(ARABIC_TO_PERSIAN_MAP)
    if translated != cleaned:
        warnings.append("normalized_arabic_letters")
        cleaned = translated

    if is_raw:
        digit_translated = cleaned.translate(ARABIC_INDIC_TO_PERSIAN_DIGITS)
        if digit_translated != cleaned:
            warnings.append("normalized_arabic_indic_digits")
            cleaned = digit_translated

    # Normalize comma to standard Persian comma inside Persian sentences
    # (keep ASCII comma if inside numeric/code-switch? Actually section 6 uses Persian ، or ,)
    # Normalize trailing or Persian-attached ASCII '?' to Persian '؟'
    q_fixed = ASCII_QMARK_BETWEEN_PERSIAN_RE.sub(r"\1؟", cleaned)
    if q_fixed != cleaned:
        warnings.append("normalized_persian_question_mark")
        cleaned = q_fixed
    elif cleaned.endswith("?") and not LATIN_RE.search(cleaned[-5:]):
        cleaned = cleaned[:-1] + "؟"
        warnings.append("normalized_persian_question_mark")

    if repair_zwnj:
        before_zwnj = cleaned
        cleaned = MISSING_MI_ZWNJ_RE.sub(rf"\1{ZWNJ}\2", cleaned)
        cleaned = MISSING_HEH_PLURAL_ZWNJ_RE.sub(rf"\1{ZWNJ}\2", cleaned)
        cleaned = MISSING_HEH_EZAFE_ZWNJ_RE.sub(rf"\1{ZWNJ}\2", cleaned)
        cleaned = _COMMON_NOUN_PLURAL_ZWNJ_RE.sub(rf"\1{ZWNJ}\2", cleaned)
        if cleaned != before_zwnj:
            warnings.append("repaired_missing_zwnj")

    # Collapse spaces and normalize space before Persian punctuation
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s+([،؛؟.!])", r"\1", cleaned)
    return cleaned, warnings


def tokenize_persian_words(text: str) -> list[str]:
    """Tokenize spoken-form Persian text into words (excluding pure punctuation)."""
    tokens: list[str] = []
    for raw_tok in text.strip().split():
        stripped = STRIP_PUNCT_RE.sub("", raw_tok)
        if stripped:
            tokens.append(stripped)
    return tokens


def count_persian_words(text: str) -> int:
    """Count words in normalized Persian text (ZWNJ-joined words count as one)."""
    return len(tokenize_persian_words(text))


def strip_diacritics_for_alignment(text: str) -> list[str]:
    """Produce diacritic-free word skeletons for comparing normalized vs diacritized text."""
    s = text.translate(ARABIC_TO_PERSIAN_MAP)
    s = s.replace("\u0654", "")  # hamza above (e.g. خانهٔ -> خانه)
    s = ALL_DIACRITICS_RE.sub("", s)
    s = s.replace(ZWNJ, "")
    s = s.replace("\u060c", " ").replace(",", " ")
    tokens: list[str] = []
    for tok in s.split():
        core = STRIP_PUNCT_RE.sub("", tok)
        if not core:
            continue
        # Handle optional ezafe-ye attached after vowel-ending stems (ا/و/ه/ی):
        # e.g., normalized "پای میز" vs diacritized "پایِ میز", or "خانه ما" vs "خانه‌یِ ما"
        if len(core) >= 3 and core.endswith("ی") and core[-2] in ("ا", "و", "ه"):
            core = core[:-1]
        tokens.append(core)
    return tokens


def diacritic_density(diacritized_text: str) -> tuple[int, int, float]:
    """Return (diacritic_mark_count, word_count, marks_per_word)."""
    marks = len(SHORT_VOWEL_AND_TASHDID_RE.findall(diacritized_text))
    wc = count_persian_words(diacritized_text)
    ratio = marks / wc if wc > 0 else 0.0
    return marks, wc, ratio


def normalized_dedup_hash(normalized_text: str) -> str:
    """Compute canonical SHA-256 hash for exact/near-punctuation deduplication."""
    tokens = strip_diacritics_for_alignment(normalized_text)
    canonical = " ".join(tokens)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_opener_ngram(normalized_text: str, n: int = 3) -> str:
    """Return the first n words of normalized_text to track repetitive openers."""
    words = tokenize_persian_words(normalized_text)
    return " ".join(words[:n])
