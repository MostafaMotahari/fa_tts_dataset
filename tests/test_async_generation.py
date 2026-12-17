"""Offline scheduling, quota, and request pacing tests."""

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from fa_tts_dataset.gemini import client as client_module
from fa_tts_dataset.gemini.client import GeminiInteractionsClient, GenerationResponse, TransientBatchError
from fa_tts_dataset.pipeline import run_interactive_generation
from fa_tts_dataset.prompts.seeds import SeedPlanner
from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.schemas import VALID_CATEGORIES
from fa_tts_dataset.storage import DatasetExporter, StateDB


async def run(tmp_path: Path, generate_batch, **options):
    db = StateDB(tmp_path / "state.db")
    try:
        async with asyncio.timeout(3):
            return await run_interactive_generation(
                SimpleNamespace(generate_batch=generate_batch),
                db,
                DatasetExporter(tmp_path),
                run_dir=tmp_path,
                default_model="default",
                mode="flex",
                thinking_level="low",
                **options,
            )
    finally:
        db.close()


async def test_slow_request_does_not_block_refill(tmp_path):
    release_first = asyncio.Event()
    started = []
    active = peak = 0

    async def generate(spec, *, model, **kwargs):
        nonlocal active, peak
        assert model == ("special" if spec.category == "numeric" else "default")
        started.append(spec.batch_key)
        active += 1
        peak = max(peak, active)
        if len(started) == 1:
            await release_first.wait()
        elif len(started) == 13:
            release_first.set()
        active -= 1
        return GenerationResponse([], 1, 2, 0, 0, None)

    stats = await run(
        tmp_path,
        generate,
        total_hours=500,
        concurrency=2,
        max_calls=14,
        category_models={"numeric": "special"},
    )
    assert peak == 2
    assert len(set(started)) == len(started) == stats["api"]["calls"] == 14
    assert stats["api"]["input_tokens"] == 14


async def test_inflight_reservations_backfill_and_resume(tmp_path):
    examples = {ex.category: ex for ex in FEW_SHOT_EXAMPLES}
    started = []

    async def generate(spec, **kwargs):
        started.append(spec.batch_key)
        await asyncio.sleep(0)
        # All targets are shorter than one example. Only a rejected row needs backfill.
        item = examples["dialogue"] if spec.batch_key == "numeric_000000" else examples[spec.category]
        return GenerationResponse([item], 0, 0, 0, 0, None)

    for _ in range(2):
        stats = await run(tmp_path, generate, total_hours=0.003, concurrency=16, max_calls=12)
        assert stats["total_rows"] == 6
        assert stats["api"]["rejected_count"] == 1
        assert stats["api"]["duplicate_count"] == 0
        assert started == [f"{cat}_000000" for cat in VALID_CATEGORIES] + ["numeric_000001"]


async def test_failed_request_drains_siblings_before_returning(tmp_path):
    stopped = asyncio.Event()

    async def generate(spec, **kwargs):
        if spec.category == "narrative":
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        raise RuntimeError("failed request")

    with pytest.raises(RuntimeError, match="failed request"):
        await run(tmp_path, generate, total_hours=1, concurrency=2)
    assert stopped.is_set()


async def test_pacing_is_shared_and_honors_retry_after(monkeypatch):
    now = 100.0

    async def advance(delay):
        nonlocal now
        now += delay

    monkeypatch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: now, perf_counter=time.perf_counter))
    monkeypatch.setattr(client_module, "asyncio", SimpleNamespace(Lock=asyncio.Lock, sleep=advance))
    starts = []
    error = RuntimeError("sensitive message")
    error.status_code = 429
    error.response = SimpleNamespace(headers={"retry-after": "9"})

    async def create(**kwargs):
        starts.append(now)
        if len(starts) == 1:
            raise error
        return SimpleNamespace(output_text='{"items": []}')

    sdk = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=create)))
    client = GeminiInteractionsClient(sdk, max_retries=1, requests_per_minute=30)
    spec = SeedPlanner().build_batch_spec("narrative", 0)
    with pytest.raises(RuntimeError, match="HTTP 429") as exc:
        await client.generate_batch(spec, model="default")
    assert "sensitive message" not in str(exc.value)
    await asyncio.gather(*(client.generate_batch(spec, model="default") for _ in range(3)))
    assert starts == [100, 109, 111, 113]


async def test_permanent_failure_does_not_retry():
    error = RuntimeError("sensitive message")
    error.code = 403
    create = AsyncMock(side_effect=error)
    sdk = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=create)))
    client = GeminiInteractionsClient(sdk)
    spec = SeedPlanner().build_batch_spec("narrative", 0)
    with pytest.raises(RuntimeError, match="HTTP 403") as exc:
        await client.generate_batch(spec, model="default")
    assert "sensitive message" not in str(exc.value)
    create.assert_awaited_once()


async def test_transient_503_errors_backoff_and_continue_to_completion(tmp_path):
    examples = {ex.category: ex for ex in FEW_SHOT_EXAMPLES}
    attempts = 0
    errors_seen = []

    async def generate(spec, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise TransientBatchError("Interactions API error: HTTP 503")
        return GenerationResponse([examples[spec.category]], 1, 2, 0, 0, None)

    stats = await run(
        tmp_path,
        generate,
        total_hours=0.001,
        concurrency=1,
        max_error_backoff_seconds=0.01,
        on_batch_error=lambda spec, exc, count, delay: errors_seen.append((spec.category, count)),
    )
    assert len(errors_seen) == 2
    assert errors_seen[0][1] == 1
    assert errors_seen[1][1] == 2
    assert stats["total_rows"] == 6


async def test_continue_on_all_errors_survives_non_transient_runtime_error(tmp_path):
    examples = {ex.category: ex for ex in FEW_SHOT_EXAMPLES}
    attempts = 0

    async def generate(spec, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("Interactions API error: HTTP 401")
        return GenerationResponse([examples[spec.category]], 1, 2, 0, 0, None)

    stats = await run(
        tmp_path,
        generate,
        total_hours=0.001,
        concurrency=1,
        continue_on_all_errors=True,
        max_error_backoff_seconds=0.01,
    )
    assert attempts >= 7
    assert stats["total_rows"] == 6
