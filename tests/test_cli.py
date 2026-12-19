"""CLI smoke tests for validate, stats, export, and proxy-safe client construction."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from typer.testing import CliRunner

from fa_tts_dataset.cli import app
from fa_tts_dataset.gemini.client import GeminiInteractionsClient, build_genai_client
from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.storage.exporter import DatasetExporter
from fa_tts_dataset.storage.state_db import StateDB
from fa_tts_dataset.validation.validator import validate_utterance

runner = CliRunner()


def test_cli_validate_stats_and_export(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FA_TTS_OUTPUT_DIR", str(tmp_path))
    run_dir = tmp_path / "demo_run"
    db = StateDB(run_dir / "state.db")
    exporter = DatasetExporter(run_dir)

    rows = []
    for ex in FEW_SHOT_EXAMPLES:
        res = validate_utterance(ex)
        assert res.is_valid and res.row is not None
        rows.append(res.row)
    accepted, _ = db.register_validated_rows(rows)
    exporter.append_accepted(accepted)
    db.close()

    res_val = runner.invoke(app, ["validate", str(run_dir / "dataset.jsonl")])
    assert res_val.exit_code == 0, res_val.output
    assert "6/6 valid (100.0%)" in res_val.output

    db_ro = StateDB(run_dir / "state.db")
    db_ro.record_api_error(
        batch_key="narr_000002",
        model="custom-model",
        category="narrative",
        error_message="Interactions API error: HTTP 400 (Unknown model)",
    )
    db_ro.close()

    res_stats = runner.invoke(app, ["stats", "--run-name", "demo_run", "--preset", "pilot"])
    assert res_stats.exit_code == 0, res_stats.output
    assert "narrative" in res_stats.output
    assert "Most Occurred Errors" in res_stats.output
    assert "Unknown model" in res_stats.output

    res_exp = runner.invoke(
        app,
        ["export", "--run-name", "demo_run", "--train-ratio", "0.8", "--val-ratio", "0.1", "--test-ratio", "0.1"],
    )
    assert res_exp.exit_code == 0, res_exp.output
    manifest = json.loads((run_dir / "exports" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["train"]["rows"] == 6


def test_build_genai_client_handles_socks_scheme_proxy(monkeypatch) -> None:
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:10808")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:10808")
    client = build_genai_client(api_key="test_key_123")
    assert client is not None


def test_cli_generate_paced_run(tmp_path, monkeypatch):
    monkeypatch.setenv("FA_TTS_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("FA_TTS_REQUESTS_PER_MINUTE", "15")
    monkeypatch.setenv("GEMINI_API_KEY", "test_secret")
    response = SimpleNamespace(output_text=json.dumps({"items": [FEW_SHOT_EXAMPLES[0].model_dump()]}))
    create = AsyncMock(return_value=response)
    sdk = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=create)))
    command = ["generate", "--run-name", "paced", "--preset", "pilot", "--max-calls", "1"]
    with (
        patch("fa_tts_dataset.cli.build_interactions_client", return_value=sdk),
        patch("fa_tts_dataset.cli.GeminiInteractionsClient", wraps=GeminiInteractionsClient) as client,
    ):
        result = runner.invoke(app, command + ["--requests-per-minute", "30"])
        assert result.exit_code == 0, result.output
        assert client.call_args.kwargs["requests_per_minute"] == 30
        assert "test_secret" not in result.output
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
        assert client.call_args.kwargs["requests_per_minute"] == 15
        for flag in ("--requests-per-minute", "--concurrency", "--batch-size"):
            assert runner.invoke(app, command + [flag, "0"]).exit_code == 2
        assert create.await_count == 2

    stats = json.loads((tmp_path / "paced" / "stats.json").read_text())
    assert stats["total_rows"] == 1
    assert stats["api"]["duplicate_count"] == 1


def test_interactions_relay_uses_only_local_token(tmp_path, monkeypatch):
    from fa_tts_dataset.config import AppSettings
    from fa_tts_dataset.gemini.client import build_interactions_client

    token_path = tmp_path / "relay_token.txt"
    token_path.write_text("local-token\n", encoding="utf-8")
    monkeypatch.setenv("FA_TTS_PROXY_URL", "http://proxy-server:8000")
    monkeypatch.setenv("FA_TTS_PROXY_TOKEN_FILE", str(token_path))
    monkeypatch.setenv("GEMINI_API_KEY", "direct-key")
    with patch("fa_tts_dataset.gemini.client.genai.Client") as sdk:
        settings = AppSettings()
        build_interactions_client(settings)
        kwargs = sdk.call_args.kwargs
        assert kwargs["api_key"] == "local-token"
        assert "direct-key" not in str(kwargs)
        assert "local-token" not in repr(settings)
        options = kwargs["http_options"]
        assert options["base_url"] == "http://proxy-server:8000"
        assert options["async_client_args"] == {"trust_env": False, "follow_redirects": False}
        assert options["retry_options"]["attempts"] == 1


def test_cli_generate_audio_stats_backup_and_recover(tmp_path: Path, monkeypatch) -> None:
    import array
    import math

    monkeypatch.setenv("FA_TTS_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "test_secret")

    run_dir = tmp_path / "audio_cli_run"
    db = StateDB(run_dir / "state.db")
    exp = DatasetExporter(run_dir)
    valid = [validate_utterance(ex).row for ex in FEW_SHOT_EXAMPLES]
    acc, _ = db.register_validated_rows([r for r in valid if r is not None])
    exp.append_accepted(acc)
    db.close()

    pcm = array.array("h", (int(8000 * math.sin(2.0 * math.pi * 220.0 * i / 24000)) for i in range(24000 * 3))).tobytes()

    class _FakeLiveClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def synthesize_raw(self, row, *, text, model, voice, language_code):
            return pcm, "audio/l16;rate=24000", text, 15, 60, 60, 0, 25.0, 0.001

    with (
        patch("fa_tts_dataset.cli.build_live_client", return_value=SimpleNamespace()),
        patch("fa_tts_dataset.cli.GeminiLiveAudioClient", _FakeLiveClient),
    ):
        res_gen = runner.invoke(
            app,
            ["generate-audio", "--run-name", "audio_cli_run", "--category", "narrative", "--model", "gemini-4-live"],
        )
    assert res_gen.exit_code == 0, res_gen.output
    assert (run_dir / "audio" / "narrative" / "narr_000001.wav").is_file()
    assert (run_dir / "audio_manifest.jsonl").is_file()

    res_stats = runner.invoke(app, ["audio-stats", "--run-name", "audio_cli_run"])
    assert res_stats.exit_code == 0, res_stats.output
    assert "narrative" in res_stats.output

    res_bak = runner.invoke(app, ["audio-backup", "--run-name", "audio_cli_run"])
    assert res_bak.exit_code == 0, res_bak.output

    (run_dir / "audio_manifest.jsonl").unlink()
    res_rec = runner.invoke(app, ["audio-recover", "--run-name", "audio_cli_run"])
    assert res_rec.exit_code == 0, res_rec.output
    assert (run_dir / "audio_manifest.jsonl").is_file()
    assert runner.invoke(app, ["generate-audio", "--run-name", "missing_run"]).exit_code == 2
    assert runner.invoke(app, ["generate-audio", "--run-name", "audio_cli_run", "--category", "bogus"]).exit_code == 2
