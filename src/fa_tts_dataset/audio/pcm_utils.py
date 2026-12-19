"""Pure-stdlib 24 kHz 16-bit mono PCM/WAV decoding, trimming, and signal metrics."""

import io
import math
import re
import sys
import wave
from array import array
from dataclasses import dataclass

TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed little-endian PCM

_RATE_PARAM_RE = re.compile(r"rate=(\d+)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class AudioMetrics:
    """Signal-level metrics computed from 16-bit mono PCM frames."""

    num_samples: int
    duration_sec: float
    rms_dbfs: float
    peak_dbfs: float


def _to_int16_array(pcm_bytes: bytes) -> array:
    even_len = len(pcm_bytes) - (len(pcm_bytes) % TARGET_SAMPLE_WIDTH)
    samples = array("h")
    samples.frombytes(pcm_bytes[:even_len])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _from_int16_array(samples: array) -> bytes:
    if sys.byteorder == "big":
        out = array("h", samples)
        out.byteswap()
        return out.tobytes()
    return samples.tobytes()


def _resample_linear(samples: array, src_rate: int, dst_rate: int) -> array:
    if src_rate == dst_rate or not samples:
        return samples
    n_src = len(samples)
    n_dst = max(1, round(n_src * dst_rate / src_rate))
    out = array("h")
    ratio = src_rate / dst_rate
    for idx in range(n_dst):
        pos = idx * ratio
        i0 = int(pos)
        if i0 >= n_src - 1:
            out.append(samples[-1])
        else:
            frac = pos - i0
            val = round(samples[i0] * (1.0 - frac) + samples[i0 + 1] * frac)
            out.append(max(-32768, min(32767, val)))
    return out


def decode_audio_to_pcm24k(data: bytes, mime_type: str = "audio/wav") -> tuple[bytes, int]:
    """Decode WAV or raw PCM L16 bytes into canonical 24 kHz 16-bit LE mono PCM."""
    if not data:
        raise ValueError("Empty audio payload")

    normalized_mime = (mime_type or "").split(";", 1)[0].strip().lower()
    if normalized_mime in ("audio/wav", "audio/x-wav", "audio/wave") or data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            raw_frames = wf.readframes(wf.getnframes())
        if sampwidth != TARGET_SAMPLE_WIDTH:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit (expected 16-bit)")
        samples = _to_int16_array(raw_frames)
        if channels == 2:
            mono = array("h", ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples) - 1, 2)))
            samples = mono
        elif channels != 1:
            raise ValueError(f"Unsupported WAV channel count: {channels}")
        samples = _resample_linear(samples, framerate, TARGET_SAMPLE_RATE)
        return _from_int16_array(samples), TARGET_SAMPLE_RATE

    if normalized_mime in ("audio/l16", "audio/pcm", ""):
        match = _RATE_PARAM_RE.search(mime_type or "")
        src_rate = int(match.group(1)) if match else TARGET_SAMPLE_RATE
        samples = _to_int16_array(data)
        if not samples:
            raise ValueError("Empty PCM audio payload")
        samples = _resample_linear(samples, src_rate, TARGET_SAMPLE_RATE)
        return _from_int16_array(samples), TARGET_SAMPLE_RATE

    raise ValueError(f"Unsupported audio mime_type: {mime_type}")


def encode_wav_24k_mono(pcm_bytes: bytes, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Wrap raw 16-bit LE mono PCM bytes in a canonical RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def trim_edge_silence(
    pcm_bytes: bytes,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    threshold_dbfs: float = -48.0,
    pad_ms: int = 120,
) -> bytes:
    """Trim leading and trailing digital silence while keeping a natural onset/offset margin."""
    samples = _to_int16_array(pcm_bytes)
    n = len(samples)
    if n == 0:
        return pcm_bytes

    amp_thresh = max(1, int(32768.0 * (10.0 ** (threshold_dbfs / 20.0))))
    first = next((i for i, v in enumerate(samples) if abs(v) >= amp_thresh), None)
    if first is None:
        return pcm_bytes
    last = next(i for i in range(n - 1, first - 1, -1) if abs(samples[i]) >= amp_thresh)

    pad_samples = max(0, round(sample_rate * pad_ms / 1000.0))
    start = max(0, first - pad_samples)
    end = min(n, last + 1 + pad_samples)
    return _from_int16_array(samples[start:end])


def compute_audio_metrics(pcm_bytes: bytes, sample_rate: int = TARGET_SAMPLE_RATE) -> AudioMetrics:
    """Compute sample count, duration, RMS dBFS, and peak dBFS for 16-bit mono PCM."""
    samples = _to_int16_array(pcm_bytes)
    n = len(samples)
    if n == 0 or sample_rate <= 0:
        return AudioMetrics(num_samples=0, duration_sec=0.0, rms_dbfs=-96.0, peak_dbfs=-96.0)

    sum_sq = 0
    peak = 0
    for s in samples:
        a = -s if s < 0 else s
        if a > peak:
            peak = a
        sum_sq += s * s

    rms_norm = math.sqrt(sum_sq / n) / 32768.0
    peak_norm = peak / 32768.0
    rms_dbfs = round(20.0 * math.log10(max(rms_norm, 1e-5)), 2)
    peak_dbfs = round(20.0 * math.log10(max(peak_norm, 1e-5)), 2)
    duration_sec = round(n / sample_rate, 3)
    return AudioMetrics(
        num_samples=n,
        duration_sec=duration_sec,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
    )
