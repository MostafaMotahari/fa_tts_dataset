"""Pure-stdlib PCM/WAV audio utilities and generated audio QA validators."""

from fa_tts_dataset.audio.pcm_utils import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    AudioMetrics,
    compute_audio_metrics,
    decode_audio_to_pcm24k,
    encode_wav_24k_mono,
    trim_edge_silence,
)
from fa_tts_dataset.audio.qa import AudioQAConfig, AudioQAResult, validate_generated_audio

__all__ = [
    "TARGET_CHANNELS",
    "TARGET_SAMPLE_RATE",
    "TARGET_SAMPLE_WIDTH",
    "AudioMetrics",
    "AudioQAConfig",
    "AudioQAResult",
    "compute_audio_metrics",
    "decode_audio_to_pcm24k",
    "encode_wav_24k_mono",
    "trim_edge_silence",
    "validate_generated_audio",
]
