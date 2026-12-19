"""Audio signal, duration-ratio, and Live output-transcription QA checks."""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from fa_tts_dataset.audio.pcm_utils import TARGET_SAMPLE_RATE, AudioMetrics, compute_audio_metrics
from fa_tts_dataset.validation.persian_norm import (
    ALL_DIACRITICS_RE,
    ARABIC_TO_PERSIAN_MAP,
    MULTISPACE_RE,
    STRIP_PUNCT_RE,
    ZWNJ,
)

# Common assistant filler/refusal openings when a conversational model breaks read-aloud framing.
_FILLER_PREFIXES: tuple[str, ...] = (
    "حتما",
    "البته",
    "بله",
    "چشم",
    "بفرمایید",
    "متاسفانه",
    "متأسفانه",
    "نمی توانم",
    "نمیتوانم",
    "پوزش",
    "ببخشید",
    "در ادامه",
    "این متن",
    "sure",
    "certainly",
    "okay",
    "here is",
    "i cannot",
    "i can't",
    "sorry",
)


@dataclass(frozen=True, slots=True)
class AudioQAConfig:
    """Thresholds controlling audio signal, duration, and transcript verification."""

    min_abs_duration_sec: float = 0.25
    min_rms_dbfs: float = -46.0
    min_peak_dbfs: float = -36.0
    min_duration_ratio: float = 0.38
    max_duration_ratio: float = 2.5
    max_extra_duration_sec: float = 4.5
    check_transcript: bool = True
    min_transcript_similarity: float = 0.45


@dataclass(frozen=True, slots=True)
class AudioQAResult:
    """Validation verdict and computed diagnostics for a single synthesized utterance."""

    passed: bool
    metrics: AudioMetrics
    error_code: str | None = None
    detail: str = ""
    transcript_similarity: float | None = None


def normalize_for_transcript_compare(text: str) -> str:
    """Normalize Persian/English transcript text for ASR vs target text comparison."""
    cleaned = text.strip().lower().translate(ARABIC_TO_PERSIAN_MAP)
    cleaned = ALL_DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.replace(ZWNJ, " ")
    cleaned = STRIP_PUNCT_RE.sub(" ", cleaned)
    return MULTISPACE_RE.sub(" ", cleaned).strip()


def compute_transcript_similarity(expected_text: str, transcript: str) -> float:
    """Compute a blended character + token overlap similarity score in [0.0, 1.0]."""
    exp_norm = normalize_for_transcript_compare(expected_text)
    act_norm = normalize_for_transcript_compare(transcript)
    if not exp_norm or not act_norm:
        return 0.0

    # Collapse spaces for character ratio so spacing/ZWNJ splits in ASR don't unfairly penalize.
    char_ratio = SequenceMatcher(None, exp_norm.replace(" ", ""), act_norm.replace(" ", "")).ratio()

    exp_tokens = Counter(exp_norm.split())
    act_tokens = Counter(act_norm.split())
    overlap = sum((exp_tokens & act_tokens).values())
    total_exp = sum(exp_tokens.values())
    total_act = sum(act_tokens.values())
    token_f1 = (2.0 * overlap / (total_exp + total_act)) if (total_exp + total_act) > 0 else 0.0

    return round(0.5 * char_ratio + 0.5 * token_f1, 4)


def validate_generated_audio(
    expected_text: str,
    expected_duration_sec: float,
    pcm_bytes: bytes,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    transcript: str | None = None,
    config: AudioQAConfig | None = None,
) -> AudioQAResult:
    """Validate synthesized PCM audio against signal energy, expected duration, and transcript."""
    cfg = config or AudioQAConfig()
    metrics = compute_audio_metrics(pcm_bytes, sample_rate=sample_rate)

    if metrics.num_samples == 0 or metrics.duration_sec < cfg.min_abs_duration_sec:
        return AudioQAResult(
            passed=False,
            metrics=metrics,
            error_code="audio_empty_or_too_short",
            detail=f"actual={metrics.duration_sec:.2f}s (<{cfg.min_abs_duration_sec:.2f}s)",
        )

    if metrics.rms_dbfs < cfg.min_rms_dbfs or metrics.peak_dbfs < cfg.min_peak_dbfs:
        return AudioQAResult(
            passed=False,
            metrics=metrics,
            error_code="audio_silent",
            detail=f"rms={metrics.rms_dbfs:.1f}dBFS peak={metrics.peak_dbfs:.1f}dBFS",
        )

    if expected_duration_sec > 0:
        min_allowed = max(cfg.min_abs_duration_sec, expected_duration_sec * cfg.min_duration_ratio)
        max_allowed = max(
            expected_duration_sec * cfg.max_duration_ratio,
            expected_duration_sec + cfg.max_extra_duration_sec,
        )
        if metrics.duration_sec < min_allowed:
            return AudioQAResult(
                passed=False,
                metrics=metrics,
                error_code="audio_too_short",
                detail=f"actual={metrics.duration_sec:.2f}s < min={min_allowed:.2f}s (expected={expected_duration_sec:.2f}s)",
            )
        if metrics.duration_sec > max_allowed:
            return AudioQAResult(
                passed=False,
                metrics=metrics,
                error_code="audio_too_long",
                detail=f"actual={metrics.duration_sec:.2f}s > max={max_allowed:.2f}s (expected={expected_duration_sec:.2f}s)",
            )

    similarity: float | None = None
    if cfg.check_transcript and transcript is not None and transcript.strip():
        exp_norm = normalize_for_transcript_compare(expected_text)
        act_norm = normalize_for_transcript_compare(transcript)

        for prefix in _FILLER_PREFIXES:
            if (act_norm == prefix or act_norm.startswith(prefix + " ")) and not (
                exp_norm == prefix or exp_norm.startswith(prefix + " ") or f" {prefix} " in f" {exp_norm} "
            ):
                return AudioQAResult(
                    passed=False,
                    metrics=metrics,
                    error_code="transcript_filler_prefix",
                    detail=f"prefix='{prefix}' transcript='{act_norm[:80]}'",
                    transcript_similarity=compute_transcript_similarity(expected_text, transcript),
                )

        similarity = compute_transcript_similarity(expected_text, transcript)
        if similarity < cfg.min_transcript_similarity:
            return AudioQAResult(
                passed=False,
                metrics=metrics,
                error_code="transcript_mismatch",
                detail=(
                    f"similarity={similarity:.2f} < {cfg.min_transcript_similarity:.2f} "
                    f"transcript='{act_norm[:80]}'"
                ),
                transcript_similarity=similarity,
            )

    return AudioQAResult(
        passed=True,
        metrics=metrics,
        transcript_similarity=similarity,
    )
