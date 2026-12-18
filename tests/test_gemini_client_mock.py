"""Tests for Interactions API client, Batch API JSONL builder/collector, and benchmark runner."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from fa_tts_dataset.gemini.batch_api import (
    BatchJobManager,
    build_batch_request_line,
    parse_batch_output_line,
)
from fa_tts_dataset.gemini.client import (
    GeminiInteractionsClient,
    _extract_safe_api_error_reason,
    extract_interaction_usage,
)
from fa_tts_dataset.pipeline import run_interactive_generation, run_model_benchmark
from fa_tts_dataset.prompts.seeds import SeedPlanner
from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.schemas import Category, GeneratedBatch
from fa_tts_dataset.storage.exporter import DatasetExporter
from fa_tts_dataset.storage.state_db import StateDB


def _make_interaction_response(items: list[dict], *, in_tok: int = 1200, out_tok: int = 2400, thought_tok: int = 400):
    return SimpleNamespace(
        output_text=json.dumps({"items": items}, ensure_ascii=False),
        usage=SimpleNamespace(
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_thought_tokens=thought_tok,
            total_tokens=in_tok + out_tok + thought_tok,
        ),
    )


def test_extract_usage_avoids_double_counting() -> None:
    # Case 1: total_tokens includes separate thought tokens
    inter1 = _make_interaction_response([], in_tok=100, out_tok=200, thought_tok=50)
    assert extract_interaction_usage(inter1) == (100, 250, 50)

    # Case 2: total_tokens == input + output (output already includes thoughts)
    inter2 = SimpleNamespace(
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=250,
            total_thought_tokens=50,
            total_tokens=350,
        )
    )
    assert extract_interaction_usage(inter2) == (100, 250, 50)


@pytest.mark.asyncio
async def test_interactions_client_retries_and_uses_flex_tier() -> None:
    ex = FEW_SHOT_EXAMPLES[0].model_dump()
    mock_aio_create = AsyncMock(
        side_effect=[
            RuntimeError("Transient 503"),
            _make_interaction_response([ex]),
        ]
    )
    mock_client = SimpleNamespace(
        aio=SimpleNamespace(interactions=SimpleNamespace(create=mock_aio_create))
    )
    gen = GeminiInteractionsClient(mock_client, max_retries=3)  # type: ignore[arg-type]
    spec = SeedPlanner().build_batch_spec("narrative", 0, batch_size=1)

    resp = await gen.generate_batch(
        spec,
        model="gemini-3.5-flash-lite",
        mode="flex",
        thinking_level="low",
    )
    assert len(resp.items) == 1
    assert resp.input_tokens == 1200
    assert resp.output_tokens == 2800
    assert mock_aio_create.call_count == 2
    call_kwargs = mock_aio_create.call_args.kwargs
    assert call_kwargs["service_tier"] == "flex"
    assert call_kwargs["store"] is False
    assert call_kwargs["generation_config"] == {"thinking_level": "low"}
    assert call_kwargs["response_format"]["mime_type"] == "application/json"


@pytest.mark.asyncio
async def test_runner_and_benchmark_with_mocked_client(tmp_path: Path) -> None:
    by_cat: dict[Category, dict] = {ex.category: ex.model_dump() for ex in FEW_SHOT_EXAMPLES}

    async def _fake_create(**kwargs):
        # Infer category from batch seed line in input prompt
        prompt = kwargs["input"]
        for cat in by_cat:
            if "Category (for ALL" in prompt and f": {cat} (" in prompt:
                # Mutate text uniquely per batch seed ID so dedup accepts every batch
                seed_line = [ln for ln in prompt.splitlines() if "Batch seed ID:" in ln][0]
                idx_tag = seed_line.split("_")[-1]
                item = dict(by_cat[cat])
                # Only append Persian ordinal words when batch index > 0 so norm/diac match
                if idx_tag != "000000":
                    suffix_word = "امروز" if int(idx_tag) % 2 == 1 else "دوباره"
                    item["raw_text"] = item["raw_text"][:-1] + f" {suffix_word}" + item["raw_text"][-1]
                    item["normalized_text"] = item["normalized_text"][:-1] + f" {suffix_word}" + item["normalized_text"][-1]
                    item["diacritized_text"] = item["diacritized_text"][:-1] + f" {suffix_word}" + item["diacritized_text"][-1]
                return _make_interaction_response([item])
        raise AssertionError("Unknown category in prompt")

    mock_client = SimpleNamespace(
        aio=SimpleNamespace(interactions=SimpleNamespace(create=AsyncMock(side_effect=_fake_create)))
    )
    interactions_client = GeminiInteractionsClient(mock_client)  # type: ignore[arg-type]

    run_dir = tmp_path / "run_pilot"
    db = StateDB(run_dir / "state.db")
    exporter = DatasetExporter(run_dir)
    stats = await run_interactive_generation(
        interactions_client,
        db,
        exporter,
        run_dir=run_dir,
        total_hours=0.005,
        default_model="gemini-3.5-flash-lite",
        mode="flex",
        thinking_level="low",
        batch_size=1,
        concurrency=3,
        max_calls=6,
    )
    assert stats["total_rows"] == 6
    assert (run_dir / "dataset.jsonl").exists()
    db.close()

    bench = await run_model_benchmark(
        interactions_client,
        output_root=tmp_path,
        models=["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
        benchmark_hours=0.005,
        batch_size=1,
        concurrency=3,
    )
    assert "gemini-3.5-flash-lite" in bench["models"]
    assert "gemini-4-hydrogen" in bench["models"]
    assert (Path(bench["benchmark_dir"]) / "summary.json").exists()
    assert (Path(bench["benchmark_dir"]) / "samples.md").exists()


def test_batch_api_jsonl_build_and_collect(tmp_path: Path) -> None:
    planner = SeedPlanner()
    spec = planner.build_batch_spec("narrative", 0, batch_size=1)
    req_line = build_batch_request_line(spec, thinking_level="low")
    assert req_line["key"] == "narrative_000000"
    assert req_line["request"]["generationConfig"]["responseMimeType"] == "application/json"
    assert req_line["request"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}

    ex = FEW_SHOT_EXAMPLES[0].model_dump()
    out_line = {
        "key": "narrative_000000",
        "response": {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"items": [ex]}, ensure_ascii=False)}]}}],
            "usageMetadata": {
                "promptTokenCount": 500,
                "candidatesTokenCount": 800,
                "thoughtsTokenCount": 100,
                "totalTokenCount": 1400,
            },
        },
    }
    key, items, in_tok, out_tok, thought_tok, err = parse_batch_output_line(out_line)
    assert err is None
    assert key == "narrative_000000"
    assert len(items) == 1
    assert (in_tok, out_tok, thought_tok) == (500, 900, 100)

    # Mock submit + collect flow
    run_dir = tmp_path / "batch_run"
    db = StateDB(run_dir / "state.db")
    exporter = DatasetExporter(run_dir)

    mock_sdk = MagicMock()
    mock_sdk.files.upload.return_value = SimpleNamespace(name="files/in_123")
    mock_sdk.batches.create.return_value = SimpleNamespace(
        name="batches/job_123",
        state=SimpleNamespace(name="JOB_STATE_PENDING"),
    )
    mock_sdk.batches.get.return_value = SimpleNamespace(
        name="batches/job_123",
        model="models/gemini-3.5-flash-lite",
        state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
        dest=SimpleNamespace(file_name="files/out_123"),
    )

    def _fake_download(*, file: str, destination: str):
        Path(destination).write_text(json.dumps(out_line, ensure_ascii=False) + "\n", encoding="utf-8")

    mock_sdk.files.download.side_effect = _fake_download

    mgr = BatchJobManager(mock_sdk, run_dir, db, exporter)
    job_name = mgr.submit_specs([spec], model="gemini-3.5-flash-lite", display_name="chunk_0")
    assert job_name == "batches/job_123"
    summary = mgr.collect_job(job_name)
    assert summary.status == "JOB_STATE_SUCCEEDED"
    assert summary.accepted == 1
    assert summary.rejected == 0
    db.close()


def test_inline_schema_has_no_defs_and_error_reason_is_scrubbed() -> None:
    schema = GeneratedBatch.inline_json_schema()
    dumped = json.dumps(schema)
    assert "$defs" not in dumped
    assert "$ref" not in dumped
    assert schema["properties"]["items"]["items"]["type"] == "object"

    exc = RuntimeError("raw")
    exc.body = {  # type: ignore[attr-defined]
        "error": {
            "status": "FAILED_PRECONDITION",
            "message": "User location is not supported with AIzaSyDummySecretKey1234567890",
        }
    }
    reason = _extract_safe_api_error_reason(exc)
    assert "FAILED_PRECONDITION" in reason
    assert "AIzaSyDummy" not in reason
    assert "[REDACTED]" in reason

    # FastAPI proxy {"detail": ...} and plain text fallback
    proxy_exc = RuntimeError("raw")
    proxy_exc.response = SimpleNamespace(json=lambda: {"detail": "Provider connection failed"})  # type: ignore[attr-defined]
    assert _extract_safe_api_error_reason(proxy_exc) == "Provider connection failed"

    text_exc = RuntimeError("raw")
    text_exc.response = SimpleNamespace(json=None, text="Bad Gateway from upstream")  # type: ignore[attr-defined]
    assert _extract_safe_api_error_reason(text_exc) == "Bad Gateway from upstream"
