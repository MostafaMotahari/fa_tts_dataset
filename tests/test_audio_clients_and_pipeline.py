"""Tests for Live ws:// relay client, v1beta TTS Interactions client, and audio pipeline."""

import base64
import json
import math
from array import array
from contextlib import closing
from pathlib import Path

import httpx2
import pytest
from websockets.asyncio.server import serve as ws_serve

from fa_tts_dataset.audio.pcm_utils import encode_wav_24k_mono
from fa_tts_dataset.audio.qa import AudioQAConfig
from fa_tts_dataset.audio_pipeline import run_audio_generation
from fa_tts_dataset.config import AppSettings
from fa_tts_dataset.gemini.audio_client import (
    AudioSynthesizerRouter,
    GeminiLiveAudioClient,
    GeminiTTSInteractionsClient,
    is_live_audio_model,
)
from fa_tts_dataset.gemini.client import build_live_client
from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.storage.audio_db import AudioStateDB
from fa_tts_dataset.storage.audio_exporter import AudioExporter
from fa_tts_dataset.storage.exporter import DatasetExporter
from fa_tts_dataset.storage.state_db import StateDB
from fa_tts_dataset.validation.validator import validate_utterance


def _tone_pcm(duration_sec: float = 2.0, amp: int = 8000) -> bytes:
    n = int(24000 * duration_sec)
    return array("h", (int(amp * math.sin(2.0 * math.pi * 220.0 * i / 24000)) for i in range(n))).tobytes()


@pytest.mark.asyncio
async def test_build_live_client_connects_over_plain_ws_relay(tmp_path: Path, monkeypatch) -> None:
    seen_headers: list[str | None] = []
    seen_paths: list[str] = []
    seen_setups: list[dict] = []

    pcm = _tone_pcm(3.5)
    pcm_b64 = base64.b64encode(pcm).decode("ascii")
    row = validate_utterance(FEW_SHOT_EXAMPLES[0]).row
    assert row is not None

    async def ws_handler(ws):
        seen_paths.append(ws.request.path)
        seen_headers.append(ws.request.headers.get("x-goog-api-key"))
        setup_msg = json.loads(await ws.recv())
        seen_setups.append(setup_msg)
        await ws.send(json.dumps({"setupComplete": {"sessionId": "s1"}}))
        _turn_msg = json.loads(await ws.recv())
        await ws.send(
            json.dumps(
                {
                    "serverContent": {
                        "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]},
                        "outputTranscription": {"text": row.normalized_text},
                        "turnComplete": True,
                    },
                    "usageMetadata": {
                        "promptTokenCount": 40,
                        "responseTokenCount": 120,
                        "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 110}, {"modality": "TEXT", "tokenCount": 10}],
                    },
                }
            )
        )

    async with ws_serve(ws_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        token_file = tmp_path / "relay_token.txt"
        token_file.write_text("relay-secret\n", encoding="utf-8")
        monkeypatch.setenv("FA_TTS_PROXY_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("FA_TTS_PROXY_TOKEN_FILE", str(token_file))
        monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:10808")

        settings = AppSettings()
        client = build_live_client(settings)
        live = GeminiLiveAudioClient(client)
        router = AudioSynthesizerRouter(live_client=live, trim_silence=False)
        res = await router.synthesize_utterance(
            row,
            model="gemini-4-live",
            voice="Kore",
            language_code="fa-IR",
            text_field="normalized",
        )

    assert seen_paths == ["/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"]
    assert seen_headers == ["relay-secret"]
    assert seen_setups[0]["setup"]["model"] == "models/gemini-4-live"
    assert seen_setups[0]["setup"]["generationConfig"]["speechConfig"]["voice_config"]["prebuilt_voice_config"]["voice_name"] == "Kore"
    assert seen_setups[0]["setup"]["generationConfig"]["thinkingConfig"]["thinking_level"] == "MINIMAL"
    assert res.pcm_bytes == pcm
    assert res.audio_output_tokens == 110
    assert res.cost_usd is not None and res.cost_usd > 0.0


@pytest.mark.asyncio
async def test_tts_interactions_client_v1beta_routing_and_qa_retry() -> None:
    row = validate_utterance(FEW_SHOT_EXAMPLES[3]).row  # g2p_trap
    assert row is not None
    good_wav = encode_wav_24k_mono(_tone_pcm(4.5), 24000)
    bad_short_wav = encode_wav_24k_mono(_tone_pcm(0.1), 24000)
    calls: list[dict] = []

    async def ahandler(req: httpx2.Request) -> httpx2.Response:
        calls.append({"url": str(req.url), "body": json.loads(req.content)})
        if len(calls) == 1:
            return httpx2.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "slow down"}})
        # Attempt 1 after 429 returns truncated audio (triggers QA retry); attempt 2 returns good WAV
        audio_bytes = bad_short_wav if len(calls) == 2 else good_wav
        return httpx2.Response(
            200,
            json={
                "id": f"int_{len(calls)}",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {"type": "audio", "mime_type": "audio/wav", "data": base64.b64encode(audio_bytes).decode()}
                        ],
                    }
                ],
                "usage": {
                    "total_input_tokens": 30,
                    "total_output_tokens": 100,
                    "total_tokens": 130,
                    "output_tokens_by_modality": [{"modality": "audio", "tokens": 100}],
                },
            },
        )

    from google import genai

    sdk = genai.Client(
        vertexai=False,
        api_key="tok",
        http_options={
            "base_url": "http://proxy-server:8000",
            "api_version": "v1",
            "client_args": {"trust_env": False},
            "async_client_args": {"trust_env": False, "transport": httpx2.MockTransport(ahandler)},
            "retry_options": {"attempts": 1},
        },
    )
    tts = GeminiTTSInteractionsClient(sdk, max_retries=3)
    router = AudioSynthesizerRouter(tts_client=tts, trim_silence=False, max_qa_retries=2)
    res = await router.synthesize_utterance(
        row,
        model="gemini-3.8-flash-tts",
        voice="Kore",
        language_code="fa-IR",
        text_field="normalized",
    )
    assert len(calls) == 3
    assert all(c["url"] == "http://proxy-server:8000/v1beta/interactions" for c in calls)
    assert calls[-1]["body"]["store"] is False
    assert calls[-1]["body"]["response_format"] == {"type": "audio", "mime_type": "audio/wav"}
    assert calls[-1]["body"]["generation_config"]["speech_config"] == [{"voice": "Kore", "language": "fa-IR"}]
    assert res.attempts == 2
    assert res.audio_output_tokens == 200  # Accumulated across both QA attempts
    assert res.cost_usd is not None and res.cost_usd > 0


@pytest.mark.asyncio
async def test_audio_pipeline_category_isolation_and_qa_quarantine(tmp_path: Path) -> None:
    run_dir = tmp_path / "cat_run"
    tdb = StateDB(run_dir / "state.db")
    texp = DatasetExporter(run_dir)
    valid = [validate_utterance(ex).row for ex in FEW_SHOT_EXAMPLES]
    acc, _ = tdb.register_validated_rows([r for r in valid if r is not None])
    texp.append_accepted(acc)
    tdb.close()

    assert is_live_audio_model("gemini-4-live")
    assert not is_live_audio_model("gemini-3.8-flash-tts")

    live_calls: list[str] = []
    tts_calls: list[str] = []

    class _FakeLive:
        async def synthesize_raw(self, row, *, text, model, voice, language_code):
            live_calls.append(row.id)
            return _tone_pcm(3.5), "audio/l16;rate=24000", text, 20, 80, 80, 0, 50.0, 0.001

    class _FakeTTS:
        async def synthesize_raw(self, row, *, text, model, voice, language_code):
            tts_calls.append(row.id)
            # Return dead silence to force QA quarantine on g2p_trap
            return encode_wav_24k_mono(b"\x00\x00" * 24000 * 4), "audio/wav", None, 20, 80, 80, 0, 40.0, 0.001

    router = AudioSynthesizerRouter(
        live_client=_FakeLive(),  # type: ignore[arg-type]
        tts_client=_FakeTTS(),  # type: ignore[arg-type]
        qa_config=AudioQAConfig(),
        trim_silence=False,
        max_qa_retries=1,
    )
    exporter = AudioExporter(run_dir)
    with closing(AudioStateDB(run_dir / "audio_state.db")) as adb:
        # Step 1: Run ONLY narrative with gemini-4-live
        st1 = await run_audio_generation(
            router,
            adb,
            exporter,
            run_dir=run_dir,
            text_db_path=run_dir / "state.db",
            default_model="gemini-4-live",
            voice="Kore",
            categories=["narrative"],
            concurrency=2,
        )
        assert live_calls == ["narr_000001"]
        assert tts_calls == []
        assert st1["total_completed"] == 1
        assert (run_dir / "audio/narrative/narr_000001.wav").is_file()

        # Step 2: Run ONLY g2p_trap with gemini-3.8-flash-tts (fails QA and lands in quarantine)
        st2 = await run_audio_generation(
            router,
            adb,
            exporter,
            run_dir=run_dir,
            text_db_path=run_dir / "state.db",
            default_model="gemini-3.8-flash-tts",
            voice="Kore",
            categories=["g2p_trap"],
            concurrency=2,
        )
        assert len(tts_calls) == 2  # 1 initial + 1 QA retry
        assert st2["total_completed"] == 1
        assert st2["total_failed"] == 1
        assert st2["top_errors"][0]["error_code"] == "audio_silent"
        assert exporter.quarantine_path.is_file()
        assert json.loads(exporter.quarantine_path.read_text(encoding="utf-8").splitlines()[0])["row_id"] == "g2p_000001"
