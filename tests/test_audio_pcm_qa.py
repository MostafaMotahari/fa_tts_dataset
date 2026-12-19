"""Tests for 24 kHz PCM/WAV utilities and audio QA validation."""

import io
import math
import wave
from array import array

import pytest

from fa_tts_dataset.audio.pcm_utils import (
    TARGET_SAMPLE_RATE,
    compute_audio_metrics,
    decode_audio_to_pcm24k,
    encode_wav_24k_mono,
    trim_edge_silence,
)
from fa_tts_dataset.audio.qa import AudioQAConfig, validate_generated_audio


def _sine_pcm(duration_sec: float, *, sample_rate: int = TARGET_SAMPLE_RATE, amp: int = 8000) -> bytes:
    n = int(duration_sec * sample_rate)
    samples = array("h", (int(amp * math.sin(2.0 * math.pi * 220.0 * i / sample_rate)) for i in range(n)))
    return samples.tobytes()


def test_wav_roundtrip_resample_and_stereo_downmix() -> None:
    pcm24 = _sine_pcm(0.5, sample_rate=24000)
    wav24 = encode_wav_24k_mono(pcm24, 24000)
    decoded, rate = decode_audio_to_pcm24k(wav24, "audio/wav")
    assert rate == 24000
    assert decoded == pcm24

    # 16 kHz mono WAV resamples cleanly to 24 kHz
    pcm16 = _sine_pcm(0.5, sample_rate=16000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16)
    resamp, rate16 = decode_audio_to_pcm24k(buf.getvalue(), "audio/wav")
    assert rate16 == 24000
    assert len(resamp) // 2 == pytest.approx(12000, abs=5)

    # Stereo WAV downmixes to mono
    stereo = array("h", [4000, 6000] * 100).tobytes()
    sbuf = io.BytesIO()
    with wave.open(sbuf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(stereo)
    mono, _ = decode_audio_to_pcm24k(sbuf.getvalue(), "audio/wav")
    assert array("h", mono)[0] == 5000

    # Raw L16 support
    l16_pcm, l16_rate = decode_audio_to_pcm24k(pcm24, "audio/l16;rate=24000")
    assert l16_rate == 24000
    assert l16_pcm == pcm24


def test_trim_edge_silence_and_metrics() -> None:
    lead_silence = b"\x00\x00" * 24000  # 1.0s silence
    speech = _sine_pcm(0.6)
    tail_silence = b"\x00\x00" * 24000  # 1.0s silence
    trimmed = trim_edge_silence(lead_silence + speech + tail_silence, pad_ms=100)
    metrics = compute_audio_metrics(trimmed)
    # 0.6s speech + ~0.2s padding = ~0.8s (far shorter than original 2.6s)
    assert 0.70 <= metrics.duration_sec <= 0.90
    assert metrics.rms_dbfs > -25.0


def test_audio_qa_accepts_clean_and_rejects_failures() -> None:
    text = "کتاب‌های قدیمی کتابخانه با دقت در قفسه چیده شده‌اند."
    pcm = _sine_pcm(3.2)

    ok = validate_generated_audio(
        text,
        3.5,
        pcm,
        transcript="کتاب های قدیمی کتابخانه با دقت در قفسه چیده شده اند",
    )
    assert ok.passed
    assert ok.transcript_similarity is not None and ok.transcript_similarity >= 0.85

    silent = validate_generated_audio(text, 3.5, b"\x00\x00" * 24000 * 3)
    assert not silent.passed and silent.error_code == "audio_silent"

    short = validate_generated_audio(text, 4.0, _sine_pcm(0.6))
    assert not short.passed and short.error_code == "audio_too_short"

    long_clip = validate_generated_audio(text, 2.0, _sine_pcm(10.0))
    assert not long_clip.passed and long_clip.error_code == "audio_too_long"

    filler = validate_generated_audio(
        text,
        3.5,
        pcm,
        transcript="حتما این متن را می‌خوانم کتاب‌های قدیمی کتابخانه",
    )
    assert not filler.passed and filler.error_code == "transcript_filler_prefix"

    # If the source sentence itself legitimately begins with البته, do not false-positive.
    legit = validate_generated_audio(
        "البته امروز هوا بسیار خوب است.",
        2.5,
        _sine_pcm(2.5),
        transcript="البته امروز هوا بسیار خوب است",
    )
    assert legit.passed

    unrelated = validate_generated_audio(
        text,
        3.5,
        pcm,
        transcript="سلام من یک هوش مصنوعی هستم چطور می‌توانم کمکتان کنم",
        config=AudioQAConfig(min_transcript_similarity=0.45),
    )
    assert not unrelated.passed and unrelated.error_code == "transcript_mismatch"
