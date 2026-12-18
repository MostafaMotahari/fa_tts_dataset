"""Shared ingestion, resumable quota runner, and multi-model benchmark pipeline."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fa_tts_dataset.config import (
    CATEGORY_SPECS,
    ExecutionMode,
    ThinkingLevel,
    compute_category_hour_targets,
    estimate_cost_usd,
)
from fa_tts_dataset.gemini.client import TransientBatchError
from fa_tts_dataset.prompts.seeds import BatchPromptSpec, SeedPlanner
from fa_tts_dataset.schemas import VALID_CATEGORIES, Category, DatasetRow, ValidationResult
from fa_tts_dataset.storage.durable import atomic_text
from fa_tts_dataset.storage.exporter import DatasetExporter, quarantine_record, write_stats_report
from fa_tts_dataset.storage.state_db import StateDB
from fa_tts_dataset.validation.validator import validate_utterance

if TYPE_CHECKING:
    from fa_tts_dataset.gemini.client import GeminiInteractionsClient

DEFAULT_AVG_UTTERANCE_SEC = 5.6
logger = logging.getLogger("fa_tts_dataset.pipeline")


@dataclass(frozen=True, slots=True)
class BatchIngestResult:
    """Counts and warning/error telemetry from validating and storing one API batch."""

    accepted: int
    rejected: int
    duplicates: int
    added_sec: float
    errors: list[str]
    warnings: list[str]
    accepted_rows: list[DatasetRow]


def ingest_batch_items(
    db: StateDB,
    exporter: DatasetExporter,
    *,
    batch_key: str,
    mode: ExecutionMode,
    model: str,
    category: Category | None,
    raw_items: list[Any],
    input_tokens: int,
    output_tokens: int,
    thought_tokens: int,
    latency_ms: float,
    batch_error: str | None = None,
) -> BatchIngestResult:
    """Validate, deduplicate, persist, and record telemetry for one batch response."""
    valid_rows: list[DatasetRow] = []
    rejected: list[ValidationResult] = []
    error_codes: list[str] = []
    warning_codes: list[str] = []

    if batch_error is not None:
        rejected.append(ValidationResult(is_valid=False, errors=[batch_error], raw_payload={"key": batch_key}))
        error_codes.append(batch_error)

    for item in raw_items:
        res = validate_utterance(item, expected_category=category)
        warning_codes.extend(res.warnings)
        if res.is_valid and res.row is not None:
            valid_rows.append(res.row)
        else:
            rejected.append(res)
            error_codes.extend(res.errors)

    with db.transaction():
        # A Batch API job can be downloaded again after only some lines committed.
        if db.has_api_call(batch_key):
            return BatchIngestResult(0, 0, 0, 0.0, [], [], [])
        accepted, duplicates = db.register_validated_rows(valid_rows)
        quarantine = rejected + [
            ValidationResult(
                is_valid=False,
                errors=["duplicate_normalized_text"],
                raw_payload=row.model_dump(),
            )
            for row in duplicates
        ]
        db.save_quarantine([quarantine_record(item) for item in quarantine])
        db.record_api_call(
            batch_key=batch_key,
            mode=mode,
            model=model,
            category=category or "unknown",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thought_tokens=thought_tokens,
            cost_usd=estimate_cost_usd(model, input_tokens, output_tokens, mode),
            accepted_count=len(accepted),
            rejected_count=len(rejected),
            duplicate_count=len(duplicates),
            latency_ms=latency_ms,
        )

    # Only publish committed data. A failed append can be reconstructed on reopen.
    exporter.append_accepted(accepted)
    exporter.append_quarantine(quarantine)
    db.maybe_backup()

    added_sec = sum(r.duration_sec for r in accepted)
    return BatchIngestResult(
        accepted=len(accepted),
        rejected=len(rejected),
        duplicates=len(duplicates),
        added_sec=round(added_sec, 2),
        errors=error_codes,
        warnings=warning_codes,
        accepted_rows=accepted,
    )


def build_pending_batch_specs(
    db: StateDB,
    planner: SeedPlanner,
    *,
    total_hours: float,
    batch_size: int = 25,
    overfill_factor: float = 1.05,
    max_batches: int | None = None,
) -> list[BatchPromptSpec]:
    """Build BatchPromptSpecs covering remaining duration shortfall across all categories."""
    targets_h = compute_category_hour_targets(total_hours)
    progress = db.get_progress_by_category()
    underrepresented = db.get_underrepresented_phonemes(limit=5)

    specs: list[BatchPromptSpec] = []
    est_batch_sec = batch_size * DEFAULT_AVG_UTTERANCE_SEC

    # Interleave categories proportionally by remaining work so progress stays balanced
    remaining_batches: dict[Category, int] = {}
    for cat in VALID_CATEGORIES:
        target_sec = targets_h[cat] * 3600.0
        done_sec = float(progress[cat]["duration_sec"])
        shortfall_sec = max(0.0, target_sec - done_sec)
        if shortfall_sec <= 0.0:
            remaining_batches[cat] = 0
        else:
            est_batches = math.ceil((shortfall_sec * overfill_factor) / est_batch_sec)
            remaining_batches[cat] = max(1, est_batches)

    openers_cache = {
        cat: db.get_overused_openers(cat, min_count=3, limit=6)
        for cat in VALID_CATEGORIES
    }

    while any(count > 0 for count in remaining_batches.values()):
        for cat in VALID_CATEGORIES:
            if remaining_batches[cat] <= 0:
                continue
            idx = db.reserve_batch_index(cat)
            specs.append(
                planner.build_batch_spec(
                    cat,
                    idx,
                    batch_size=batch_size,
                    underrepresented_phonemes=underrepresented,
                    overused_openers=openers_cache[cat],
                )
            )
            remaining_batches[cat] -= 1
            if max_batches is not None and len(specs) >= max_batches:
                return specs

    return specs


async def run_interactive_generation(
    client: GeminiInteractionsClient,
    db: StateDB,
    exporter: DatasetExporter,
    *,
    run_dir: Path,
    total_hours: float,
    default_model: str,
    mode: ExecutionMode,
    thinking_level: ThinkingLevel,
    batch_size: int = 25,
    concurrency: int = 8,
    seed: int = 2026,
    category_models: dict[Category, str] | None = None,
    max_calls: int | None = None,
    stop_requested: asyncio.Event | None = None,
    drain_seconds: float = 5.0,
    continue_on_transient_errors: bool = True,
    continue_on_all_errors: bool = False,
    max_error_backoff_seconds: float = 120.0,
    on_batch_done: Callable[[BatchPromptSpec, BatchIngestResult], None] | None = None,
    on_batch_error: Callable[[BatchPromptSpec, Exception, int, float], None] | None = None,
) -> dict[str, Any]:
    """Run resumable concurrent batch generation until every category reaches target hours."""
    if mode == "batch":
        raise ValueError("Use BatchJobManager for asynchronous Batch API mode.")

    if concurrency < 1 or batch_size < 1:
        raise ValueError("concurrency and batch_size must be positive")

    planner = SeedPlanner(base_seed=seed)
    targets = compute_category_hour_targets(total_hours)
    progress = db.get_progress_by_category()
    remaining_sec = {
        cat: round(targets[cat] * 3600 - progress[cat]["duration_sec"], 2)
        for cat in VALID_CATEGORIES
    }
    categories = deque(VALID_CATEGORIES)
    pending: set[asyncio.Task[None]] = set()
    in_flight: Counter[Category] = Counter()
    estimated_sec = batch_size * DEFAULT_AVG_UTTERANCE_SEC
    openers: dict[Category, list[str]] = {}
    calls_made = 0
    consecutive_errors = 0
    pause_until = 0.0

    def next_category() -> Category | None:
        # Count work already dispatched so a slow final batch doesn't cause extra requests.
        for _ in range(len(categories)):
            cat = categories[0]
            categories.rotate(-1)
            if remaining_sec[cat] > round(in_flight[cat] * estimated_sec, 2):
                return cat
        return None

    async def generate_and_save(spec: BatchPromptSpec) -> None:
        nonlocal consecutive_errors, pause_until
        cat = spec.category
        model = (category_models or {}).get(cat, default_model)
        try:
            resp = await client.generate_batch(spec, model=model, mode=mode, thinking_level=thinking_level)
        except Exception as exc:
            with contextlib.suppress(Exception):
                db.record_api_error(
                    batch_key=spec.batch_key,
                    model=model,
                    category=cat,
                    error_message=str(exc),
                )
            is_transient = isinstance(exc, TransientBatchError)
            should_continue = continue_on_all_errors or (is_transient and continue_on_transient_errors)
            if not should_continue:
                logger.error("Stopping on non-transient error batch=%s model=%s: %s", spec.batch_key, model, exc)
                raise
            in_flight[cat] -= 1
            consecutive_errors += 1
            delay = min(max_error_backoff_seconds, 2.0 * (1.5 ** min(consecutive_errors - 1, 10)))
            pause_until = max(pause_until, time.monotonic() + delay)
            logger.warning(
                "Error batch=%s model=%s consecutive=%d backoff=%.1fs: %s",
                spec.batch_key,
                model,
                consecutive_errors,
                delay,
                exc,
            )
            if on_batch_error is not None:
                on_batch_error(spec, exc, consecutive_errors, delay)
            return

        # Ingestion and bookkeeping are synchronous on the event loop, with one SQLite writer.
        ingest = ingest_batch_items(
            db,
            exporter,
            batch_key=spec.batch_key,
            mode=mode,
            model=model,
            category=cat,
            raw_items=resp.items,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            thought_tokens=resp.thought_tokens,
            latency_ms=resp.latency_ms,
        )
        consecutive_errors = 0
        pause_until = 0.0
        remaining_sec[cat] = round(remaining_sec[cat] - ingest.added_sec, 2)
        in_flight[cat] -= 1
        if ingest.accepted == 0 and ingest.rejected > 0:
            top_rej = Counter(e.split(":", 1)[0] for e in ingest.errors).most_common(3)
            logger.warning(
                "Batch %s yielded 0/%d accepted (model=%s); top rejections: %s",
                spec.batch_key,
                ingest.rejected + ingest.duplicates,
                model,
                top_rej,
            )
        if on_batch_done is not None:
            on_batch_done(spec, ingest)

    stop_task = asyncio.create_task(stop_requested.wait()) if stop_requested is not None else None
    try:
        while stop_requested is None or not stop_requested.is_set():
            has_more_work = any(
                remaining_sec[c] > round(in_flight[c] * estimated_sec, 2) for c in VALID_CATEGORIES
            )
            can_dispatch = has_more_work and (max_calls is None or calls_made < max_calls)
            if not pending and not can_dispatch:
                break

            now = time.monotonic()
            if can_dispatch and pause_until > now:
                wait_sec = pause_until - now
                if pending:
                    waiting = pending if stop_task is None else pending | {stop_task}
                    done, _ = await asyncio.wait(
                        waiting, timeout=wait_sec, return_when=asyncio.FIRST_COMPLETED
                    )
                    if stop_requested is not None and stop_requested.is_set():
                        done, _ = await asyncio.wait(pending, timeout=drain_seconds)
                    for task in done:
                        if task in pending:
                            pending.remove(task)
                            task.result()
                elif stop_requested is not None:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop_requested.wait(), timeout=wait_sec)
                else:
                    await asyncio.sleep(wait_sec)
                continue

            while len(pending) < concurrency and (max_calls is None or calls_made < max_calls):
                cat = next_category()
                if cat is None:
                    break
                # Refresh costly opener histograms periodically, without pausing for a whole wave.
                if calls_made % max(concurrency * 2, 12) == 0:
                    openers.clear()
                if cat not in openers:
                    openers[cat] = db.get_overused_openers(cat, min_count=3, limit=6)
                spec = planner.build_batch_spec(
                    cat,
                    db.reserve_batch_index(cat),
                    batch_size=batch_size,
                    underrepresented_phonemes=db.get_underrepresented_phonemes(limit=5),
                    overused_openers=openers[cat],
                )
                in_flight[cat] += 1
                calls_made += 1
                pending.add(asyncio.create_task(generate_and_save(spec)))

            if not pending:
                break
            waiting = pending if stop_task is None else pending | {stop_task}
            done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            if stop_requested is not None and stop_requested.is_set():
                # Stop scheduling immediately. Give completed responses a chance to commit.
                done, _ = await asyncio.wait(pending, timeout=drain_seconds)
            for task in done:
                pending.remove(task)
                task.result()
    finally:
        # Never let outstanding requests write after the caller closes the run database.
        cleanup = list(pending)
        if stop_task is not None:
            cleanup.append(stop_task)
        for task in cleanup:
            task.cancel()
        if cleanup:
            await asyncio.gather(*cleanup, return_exceptions=True)

    stats = db.get_summary_stats()
    stats["target_hours"] = total_hours
    stats["target_by_category"] = targets
    write_stats_report(run_dir, stats)
    if calls_made:
        db.maybe_backup(force=True)
    return stats


async def run_model_benchmark(
    client: GeminiInteractionsClient,
    *,
    output_root: Path,
    models: list[str],
    benchmark_hours: float = 0.25,
    mode: ExecutionMode = "flex",
    thinking_level: ThinkingLevel = "low",
    batch_size: int = 25,
    concurrency: int = 6,
    seed: int = 9999,
) -> dict[str, Any]:
    """Benchmark multiple Gemini models side-by-side on identical seeded batch prompts."""
    ts = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S_%f")
    bench_dir = output_root / f"benchmark_{ts}"
    bench_dir.mkdir(parents=True, exist_ok=True)

    # Build identical shared prompts for all models (at least 1 batch per category)
    planner = SeedPlanner(base_seed=seed)
    targets_h = compute_category_hour_targets(benchmark_hours)
    est_batch_sec = batch_size * DEFAULT_AVG_UTTERANCE_SEC
    shared_specs: list[BatchPromptSpec] = []
    for cat in VALID_CATEGORIES:
        n_batches = max(1, math.ceil((targets_h[cat] * 3600.0) / est_batch_sec))
        for idx in range(n_batches):
            shared_specs.append(planner.build_batch_spec(cat, idx, batch_size=batch_size))

    semaphore = asyncio.Semaphore(concurrency)
    model_reports: dict[str, Any] = {}
    samples_by_model: dict[str, dict[str, DatasetRow]] = {}

    for model_name in models:
        safe_model = model_name.replace("/", "_")
        m_dir = bench_dir / safe_model
        db = StateDB(m_dir / "state.db")
        exporter = DatasetExporter(m_dir)
        err_counter: Counter[str] = Counter()
        warn_counter: Counter[str] = Counter()
        latencies: list[float] = []
        model_samples: dict[str, DatasetRow] = {}
        db_lock = asyncio.Lock()

        async def _eval_spec(
            spec: BatchPromptSpec,
            *,
            _model: str = model_name,
            _db: StateDB = db,
            _exp: DatasetExporter = exporter,
            _errs: Counter[str] = err_counter,
            _warns: Counter[str] = warn_counter,
            _lats: list[float] = latencies,
            _samples: dict[str, DatasetRow] = model_samples,
            _lock: asyncio.Lock = db_lock,
        ) -> None:
            async with semaphore:
                try:
                    resp = await client.generate_batch(
                        spec,
                        model=_model,
                        mode=mode,
                        thinking_level=thinking_level,
                    )
                except Exception as exc:
                    with contextlib.suppress(Exception):
                        _db.record_api_error(
                            batch_key=spec.batch_key,
                            model=_model,
                            category=spec.category,
                            error_message=str(exc),
                        )
                    logger.warning("Benchmark error model=%s batch=%s: %s", _model, spec.batch_key, exc)
                    async with _lock:
                        _errs[str(exc)] += 1
                    return
            async with _lock:
                ingest = ingest_batch_items(
                    _db,
                    _exp,
                    batch_key=spec.batch_key,
                    mode=mode,
                    model=_model,
                    category=spec.category,
                    raw_items=resp.items,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    thought_tokens=resp.thought_tokens,
                    latency_ms=resp.latency_ms,
                )
                _lats.append(resp.latency_ms)
                for err in ingest.errors:
                    _errs[err.split(":")[0]] += 1
                for warn in ingest.warnings:
                    _warns[warn.split(":")[0]] += 1
                if spec.category not in _samples and ingest.accepted_rows:
                    _samples[spec.category] = ingest.accepted_rows[0]

        try:
            async with asyncio.TaskGroup() as group:
                for spec in shared_specs:
                    group.create_task(_eval_spec(spec))
            stats = db.get_summary_stats()
            write_stats_report(m_dir, stats)
        finally:
            db.close()

        hours_done = float(stats["total_hours"])
        cost_done = float(stats["api"]["cost_usd"])
        proj_80h = round((cost_done / hours_done) * 80.0, 2) if hours_done > 0 else None
        proj_500h = round((cost_done / hours_done) * 500.0, 2) if hours_done > 0 else None

        model_reports[model_name] = {
            "stats": stats,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "top_errors": err_counter.most_common(10),
            "top_warnings": warn_counter.most_common(10),
            "projected_80h_usd": proj_80h,
            "projected_500h_usd": proj_500h,
        }
        samples_by_model[model_name] = model_samples

    summary = {
        "benchmark_dir": str(bench_dir),
        "mode": mode,
        "thinking_level": thinking_level,
        "prompt_batches": len(shared_specs),
        "models": model_reports,
    }
    with atomic_text(bench_dir / "summary.json") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    # Generate side-by-side Persian sample inspection file
    md_lines = [f"# Benchmark Samples ({ts})", ""]
    for cat in VALID_CATEGORIES:
        md_lines.append(f"## Category: `{cat}` ({CATEGORY_SPECS[cat].bucket_label})")
        md_lines.append("")
        for m in models:
            row = samples_by_model.get(m, {}).get(cat)
            md_lines.append(f"### Model: `{m}`")
            if row is None:
                md_lines.append("_No valid row accepted in pilot batch._")
            else:
                md_lines.append(f"- **Register / Tone**: `{row.register}` / `{row.tone}` (`{row.word_count}` words, `{row.duration_sec}s`)")
                md_lines.append(f"- **Raw**: {row.raw_text}")
                md_lines.append(f"- **Normalized**: {row.normalized_text}")
                md_lines.append(f"- **Diacritized**: {row.diacritized_text}")
                md_lines.append(f"- **Phonemes**: `{row.phonemes}`")
            md_lines.append("")
    with atomic_text(bench_dir / "samples.md") as file:
        file.write("\n".join(md_lines))

    return summary
