"""Gemini Live API (WebSocket) and Interactions API TTS clients for Persian speech synthesis."""

import asyncio
import base64
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from fa_tts_dataset.audio.pcm_utils import (
    decode_audio_to_pcm24k,
    trim_edge_silence,
)
from fa_tts_dataset.audio.qa import AudioQAConfig, AudioQAResult, validate_generated_audio
from fa_tts_dataset.config import TextFieldChoice, estimate_audio_cost_usd
from fa_tts_dataset.gemini.client import (
    AsyncRequestPacer,
    _extract_safe_api_error_reason,
    extract_interaction_usage,
)
from fa_tts_dataset.schemas import DatasetRow, Register, Tone

logger = logging.getLogger("fa_tts_dataset.audio_client")

_RETRY_AFTER_TEXT_RE = re.compile(r"retry_after=(\d+)")

_LIVE_READ_SYSTEM_PROMPT = (
    "You are a Persian single-speaker voice reader for a Text-to-Speech training dataset. "
    "Read ONLY the exact Persian text inside <text>...</text> aloud once in a natural, clear voice "
    "matching the requested speech register and tone. "
    "Do NOT greet, acknowledge, translate, explain, repeat, or speak any extra words before or after the text."
)

_TONE_STYLE_MAP: dict[Tone, str] = {
    "neutral": "clear, natural, balanced intonation",
    "question_yes_no": "natural rising yes-no question intonation",
    "question_wh": "natural inquisitive wh-question intonation",
    "empathetic": "warm, empathetic conversational tone",
    "corrective": "clear corrective emphasis on the contrast",
}

_REGISTER_STYLE_MAP: dict[Register, str] = {
    "formal": "formal standard Persian pronunciation",
    "colloquial": "natural spoken Tehran colloquial Persian pronunciation",
}


class TransientAudioError(RuntimeError):
    """Raised when an audio synthesis call fails transiently and should be retried."""


class AudioQAError(RuntimeError):
    """Raised when synthesized audio fails signal, duration, or transcript QA."""

    def __init__(
        self,
        error_code: str,
        detail: str,
        *,
        qa_result: AudioQAResult | None = None,
        transcript: str | None = None,
    ) -> None:
        self.error_code = error_code
        self.detail = detail
        self.qa_result = qa_result
        self.transcript = transcript
        super().__init__(f"{error_code}: {detail}" if detail else error_code)


@dataclass(frozen=True, slots=True)
class AudioSynthesisResult:
    """Validated 24 kHz 16-bit mono PCM result plus token, QA, and latency telemetry."""

    row_id: str
    model: str
    voice: str
    text_field: TextFieldChoice
    text_used: str
    pcm_bytes: bytes
    sample_rate: int
    duration_sec: float
    rms_dbfs: float
    peak_dbfs: float
    transcript: str | None
    transcript_similarity: float | None
    input_tokens: int
    output_tokens: int
    audio_output_tokens: int
    thought_tokens: int
    latency_ms: float
    cost_usd: float | None
    attempts: int


def is_live_audio_model(model: str) -> bool:
    """Return True when the model ID targets the Gemini Live WebSocket API."""
    return "live" in model.strip().lower()


def select_utterance_text(row: DatasetRow, text_field: TextFieldChoice) -> str:
    """Select the configured text field from a validated DatasetRow."""
    if text_field == "diacritized":
        return row.diacritized_text
    if text_field == "raw":
        return row.raw_text
    return row.normalized_text


def build_tts_style_cue(register: Register, tone: Tone) -> str:
    """Map row register and tone metadata to a concise speech_metadata style instruction."""
    return f"{_REGISTER_STYLE_MAP[register]}, {_TONE_STYLE_MAP[tone]}"


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers:
        raw = headers.get("retry-after", "")
        if str(raw).isdecimal():
            return float(int(raw))
    match = _RETRY_AFTER_TEXT_RE.search(str(exc))
    if match:
        return float(int(match.group(1)))
    return None


def _classify_live_exception(exc: Exception) -> tuple[bool, float | None, str]:
    """Return (is_transient, cooldown_seconds, sanitized_message) for a Live API error."""
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    reason = _extract_safe_api_error_reason(exc)
    raw_msg = " ".join(str(exc).split())
    lower = f"{reason} {raw_msg}".lower()
    retry_after = _extract_retry_after_seconds(exc)

    if status == 429 or status == 1013 or "rate_limited" in lower or "quota" in lower or "resource_exhausted" in lower:
        detail = reason or raw_msg[:160]
        return True, retry_after or 5.0, f"Live API rate limited ({status}): {detail}"

    if isinstance(status, int) and status in (408, 500, 502, 503, 504, 1006, 1011, 1012, 1014):
        return True, 2.0, f"Live API transient error ({status}): {reason or raw_msg[:160]}"

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True, 2.0, f"Live API connection error ({type(exc).__name__}): {raw_msg[:160]}"

    if status == 1008:
        permanent_markers = ("api key", "api_key", "invalid", "unauthorized", "permission", "unsupported", "not found")
        if any(m in lower for m in permanent_markers):
            return False, None, f"Live API error (1008): {reason or raw_msg[:160]}"
        return True, 2.0, f"Live API closed (1008): {reason or raw_msg[:160]}"

    if isinstance(status, int) and 400 <= status < 500:
        return False, None, f"Live API error (HTTP {status}): {reason or raw_msg[:160]}"

    return True, 2.0, f"Live API error ({status or type(exc).__name__}): {reason or raw_msg[:160]}"


def _extract_live_usage(usage_meta: Any) -> tuple[int, int, int, int, int]:
    """Extract (input_tokens, total_output_tokens, text_output_tokens, audio_output_tokens, thought_tokens)."""
    if usage_meta is None:
        return 0, 0, 0, 0, 0
    in_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
    resp_tok = int(getattr(usage_meta, "response_token_count", 0) or 0)
    thought_tok = int(getattr(usage_meta, "thoughts_token_count", 0) or 0)

    audio_tok = 0
    text_tok = 0
    for detail in getattr(usage_meta, "response_tokens_details", None) or []:
        mod = str(getattr(detail, "modality", "") or "").upper()
        cnt = int(getattr(detail, "token_count", 0) or 0)
        if "AUDIO" in mod:
            audio_tok += cnt
        elif "TEXT" in mod:
            text_tok += cnt
    if audio_tok == 0 and text_tok == 0 and resp_tok > 0:
        audio_tok = resp_tok
    total_out = resp_tok or (audio_tok + text_tok)
    return in_tok, total_out, text_tok, audio_tok, thought_tok


def _extract_tts_interaction_audio(interaction: Any) -> tuple[bytes, str]:
    """Extract decoded audio bytes and MIME type from an Interactions API response."""
    audio_obj = getattr(interaction, "output_audio", None)
    if audio_obj is None:
        for step in getattr(interaction, "steps", None) or []:
            if getattr(step, "type", None) != "model_output":
                continue
            for item in getattr(step, "content", None) or []:
                if getattr(item, "type", None) == "audio" and getattr(item, "data", None):
                    audio_obj = item
                    break
            if audio_obj is not None:
                break
    if audio_obj is None or not getattr(audio_obj, "data", None):
        raise TransientAudioError("Empty output_audio returned from TTS interaction")

    raw_data = audio_obj.data
    audio_bytes = base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
    mime_type = str(getattr(audio_obj, "mime_type", None) or "audio/wav")
    return audio_bytes, mime_type


def _extract_interactions_audio_tokens(interaction: Any, total_out_tok: int) -> tuple[int, int]:
    """Return (text_output_tokens, audio_output_tokens) from Interactions usage."""
    usage = getattr(interaction, "usage", None)
    text_tok = 0
    audio_tok = 0
    for item in getattr(usage, "output_tokens_by_modality", None) or []:
        mod = str(getattr(item, "modality", "") or "").lower()
        cnt = int(getattr(item, "tokens", 0) or 0)
        if "audio" in mod:
            audio_tok += cnt
        elif "text" in mod:
            text_tok += cnt
    if audio_tok == 0 and text_tok == 0 and total_out_tok > 0:
        audio_tok = total_out_tok
    return text_tok, audio_tok


class GeminiLiveAudioClient:
    """Single-turn Persian speech synthesizer backed by `gemini-4-live` WebSocket sessions."""

    def __init__(
        self,
        client: genai.Client,
        *,
        pacer: AsyncRequestPacer | None = None,
        max_retries: int = 5,
        utterance_timeout_seconds: float = 45.0,
        enable_output_transcription: bool = True,
    ) -> None:
        self._client = client
        self._pacer = pacer or AsyncRequestPacer()
        self._max_retries = max_retries
        self._utterance_timeout = utterance_timeout_seconds
        self._enable_output_transcription = enable_output_transcription

    async def synthesize_raw(
        self,
        row: DatasetRow,
        *,
        text: str,
        model: str,
        voice: str,
        language_code: str,
    ) -> tuple[bytes, str, str | None, int, int, int, int, float, float | None]:
        """Synthesize one utterance over a clean single-turn Live WebSocket session."""
        speech_cfg: types.SpeechConfig | None = None
        if voice or language_code:
            voice_cfg = (
                types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))
                if voice
                else None
            )
            speech_cfg = types.SpeechConfig(
                voice_config=voice_cfg,
                language_code=language_code or None,
            )

        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
            speech_config=speech_cfg,
            system_instruction=_LIVE_READ_SYSTEM_PROMPT,
            output_audio_transcription=types.AudioTranscriptionConfig() if self._enable_output_transcription else None,
        )
        user_prompt = f"Register: {row.register} | Tone: {row.tone}\n<text>{text}</text>"

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(TransientAudioError),
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential_jitter(initial=2.0, max=45.0),
            reraise=True,
        ):
            with attempt:
                await self._pacer.wait_for_start()
                t0 = time.perf_counter()
                pcm_chunks: list[bytes] = []
                transcript_parts: list[str] = []
                usage_meta = None

                try:
                    async with asyncio.timeout(self._utterance_timeout):
                        async with self._client.aio.live.connect(model=model, config=config) as session:
                            await session.send_client_content(
                                turns=types.Content(role="user", parts=[types.Part(text=user_prompt)]),
                                turn_complete=True,
                            )
                            async for message in session.receive():
                                if getattr(message, "usage_metadata", None) is not None:
                                    usage_meta = message.usage_metadata
                                sc = getattr(message, "server_content", None)
                                if sc is not None:
                                    model_turn = getattr(sc, "model_turn", None)
                                    if model_turn and getattr(model_turn, "parts", None):
                                        for part in model_turn.parts:
                                            inline = getattr(part, "inline_data", None)
                                            if inline and getattr(inline, "data", None):
                                                raw = inline.data
                                                chunk = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                                                pcm_chunks.append(chunk)
                                    out_tr = getattr(sc, "output_transcription", None)
                                    if out_tr and getattr(out_tr, "text", None):
                                        transcript_parts.append(str(out_tr.text))
                                    if getattr(sc, "interrupted", False):
                                        raise TransientAudioError("Live turn interrupted mid-utterance")
                                if getattr(message, "go_away", None) is not None and not pcm_chunks:
                                    raise TransientAudioError("Live server sent go_away before audio completed")
                except TransientAudioError:
                    raise
                except Exception as exc:
                    is_transient, cooldown, msg = _classify_live_exception(exc)
                    if cooldown:
                        self._pacer.push_cooldown(cooldown)
                    attempt_num = attempt.retry_state.attempt_number
                    if not is_transient:
                        logger.error("Permanent Live error row=%s model=%s: %s", row.id, model, msg)
                        raise RuntimeError(msg) from None
                    logger.warning(
                        "Retryable Live error attempt %d/%d row=%s model=%s: %s",
                        attempt_num,
                        self._max_retries,
                        row.id,
                        model,
                        msg,
                    )
                    raise TransientAudioError(msg) from None

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_pcm = b"".join(pcm_chunks)
                if not raw_pcm:
                    raise TransientAudioError(f"Empty audio returned from Live session for row={row.id}")

                in_tok, total_out_tok, text_out_tok, audio_out_tok, thought_tok = _extract_live_usage(usage_meta)
                cost = estimate_audio_cost_usd(model, in_tok, text_out_tok + thought_tok, audio_out_tok)
                transcript = "".join(transcript_parts).strip() or None
                return (
                    raw_pcm,
                    "audio/l16;rate=24000",
                    transcript,
                    in_tok,
                    total_out_tok,
                    audio_out_tok,
                    thought_tok,
                    latency_ms,
                    cost,
                )

        raise RuntimeError("Unreachable retry termination")


class GeminiTTSInteractionsClient:
    """Dedicated TTS synthesizer wrapping `v1beta` `client.aio.interactions.create`."""

    def __init__(
        self,
        client: genai.Client,
        *,
        pacer: AsyncRequestPacer | None = None,
        max_retries: int = 5,
    ) -> None:
        self._client = client
        self._pacer = pacer or AsyncRequestPacer()
        self._max_retries = max_retries

    async def synthesize_raw(
        self,
        row: DatasetRow,
        *,
        text: str,
        model: str,
        voice: str,
        language_code: str,
    ) -> tuple[bytes, str, str | None, int, int, int, int, float, float | None]:
        """Synthesize one utterance via POST /v1beta/interactions with speech_metadata."""
        speech_entry: dict[str, str] = {}
        if voice:
            speech_entry["voice"] = voice
        if language_code:
            speech_entry["language"] = language_code
        generation_cfg: dict[str, Any] = {"speech_config": [speech_entry]} if speech_entry else {}

        body_input = [
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": build_tts_style_cue(row.register, row.tone),
                            }
                        ],
                    }
                ],
            }
        ]

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(TransientAudioError),
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential_jitter(initial=2.0, max=45.0),
            reraise=True,
        ):
            with attempt:
                await self._pacer.wait_for_start()
                t0 = time.perf_counter()
                try:
                    interaction = await self._client.aio.interactions.create(
                        model=model,
                        api_version="v1beta",
                        input=body_input,
                        store=False,
                        response_format={"type": "audio", "mime_type": "audio/wav"},
                        generation_config=generation_cfg or None,
                    )
                except Exception as exc:
                    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                    if status == 429:
                        delay = _extract_retry_after_seconds(exc) or 2.0
                        self._pacer.push_cooldown(delay)
                    elif status in (500, 502, 503, 504):
                        self._pacer.push_cooldown(2.0)
                    detail = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
                    reason = _extract_safe_api_error_reason(exc)
                    msg = f"TTS Interactions API error: {detail}" + (f" ({reason})" if reason else "")
                    attempt_num = attempt.retry_state.attempt_number
                    if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
                        logger.error("Permanent TTS error row=%s model=%s: %s", row.id, model, msg)
                        raise RuntimeError(msg) from None
                    logger.warning(
                        "Retryable TTS error attempt %d/%d row=%s model=%s: %s",
                        attempt_num,
                        self._max_retries,
                        row.id,
                        model,
                        msg,
                    )
                    raise TransientAudioError(msg) from None

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_bytes, mime_type = _extract_tts_interaction_audio(interaction)
                in_tok, total_out_tok, thought_tok = extract_interaction_usage(interaction)
                text_out_tok, audio_out_tok = _extract_interactions_audio_tokens(interaction, total_out_tok)
                cost = estimate_audio_cost_usd(model, in_tok, text_out_tok + thought_tok, audio_out_tok)
                return (
                    raw_bytes,
                    mime_type,
                    None,
                    in_tok,
                    total_out_tok,
                    audio_out_tok,
                    thought_tok,
                    latency_ms,
                    cost,
                )

        raise RuntimeError("Unreachable retry termination")


class AudioSynthesizerRouter:
    """Routes each utterance to Live or TTS Interactions, normalizes PCM, and runs QA retries."""

    def __init__(
        self,
        *,
        live_client: GeminiLiveAudioClient | None = None,
        tts_client: GeminiTTSInteractionsClient | None = None,
        qa_config: AudioQAConfig | None = None,
        trim_silence: bool = True,
        max_qa_retries: int = 2,
    ) -> None:
        self._live_client = live_client
        self._tts_client = tts_client
        self._qa_config = qa_config or AudioQAConfig()
        self._trim_silence = trim_silence
        self._max_qa_retries = max(0, max_qa_retries)

    async def synthesize_utterance(
        self,
        row: DatasetRow,
        *,
        model: str,
        voice: str,
        language_code: str,
        text_field: TextFieldChoice = "normalized",
    ) -> AudioSynthesisResult:
        """Synthesize, decode to 24 kHz mono PCM, optionally trim silence, and validate QA."""
        text_used = select_utterance_text(row, text_field)
        is_live = is_live_audio_model(model)
        backend = self._live_client if is_live else self._tts_client
        if backend is None:
            kind = "Live WebSocket" if is_live else "TTS Interactions"
            raise RuntimeError(f"{kind} backend is not configured for model '{model}'")

        total_in = 0
        total_out = 0
        total_audio_out = 0
        total_thought = 0
        total_latency = 0.0
        total_cost: float | None = None
        last_qa_err: AudioQAError | None = None

        max_attempts = 1 + self._max_qa_retries
        for attempt_idx in range(1, max_attempts + 1):
            (
                raw_bytes,
                mime_type,
                transcript,
                in_tok,
                out_tok,
                audio_out_tok,
                thought_tok,
                latency_ms,
                cost,
            ) = await backend.synthesize_raw(
                row,
                text=text_used,
                model=model,
                voice=voice,
                language_code=language_code,
            )
            total_in += in_tok
            total_out += out_tok
            total_audio_out += audio_out_tok
            total_thought += thought_tok
            total_latency += latency_ms
            if cost is not None:
                total_cost = round((total_cost or 0.0) + cost, 6)

            try:
                pcm_bytes, sample_rate = decode_audio_to_pcm24k(raw_bytes, mime_type)
            except ValueError as exc:
                last_qa_err = AudioQAError("invalid_audio_encoding", str(exc), transcript=transcript)
                logger.warning(
                    "Audio decode failed attempt %d/%d row=%s model=%s: %s",
                    attempt_idx,
                    max_attempts,
                    row.id,
                    model,
                    exc,
                )
                continue

            if self._trim_silence:
                pcm_bytes = trim_edge_silence(pcm_bytes, sample_rate=sample_rate)

            qa = validate_generated_audio(
                text_used,
                row.duration_sec,
                pcm_bytes,
                sample_rate=sample_rate,
                transcript=transcript,
                config=self._qa_config,
            )
            if qa.passed:
                return AudioSynthesisResult(
                    row_id=row.id,
                    model=model,
                    voice=voice,
                    text_field=text_field,
                    text_used=text_used,
                    pcm_bytes=pcm_bytes,
                    sample_rate=sample_rate,
                    duration_sec=qa.metrics.duration_sec,
                    rms_dbfs=qa.metrics.rms_dbfs,
                    peak_dbfs=qa.metrics.peak_dbfs,
                    transcript=transcript,
                    transcript_similarity=qa.transcript_similarity,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    audio_output_tokens=total_audio_out,
                    thought_tokens=total_thought,
                    latency_ms=round(total_latency, 2),
                    cost_usd=total_cost,
                    attempts=attempt_idx,
                )

            last_qa_err = AudioQAError(
                qa.error_code or "qa_failed",
                qa.detail,
                qa_result=qa,
                transcript=transcript,
            )
            logger.warning(
                "Audio QA rejected attempt %d/%d row=%s model=%s reason=%s (%s)",
                attempt_idx,
                max_attempts,
                row.id,
                model,
                last_qa_err.error_code,
                last_qa_err.detail,
            )

        assert last_qa_err is not None
        raise last_qa_err
