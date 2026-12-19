"""Resumable concurrent audio synthesis pipeline over validated dataset categories."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from fa_tts_dataset.audio.pcm_utils import TARGET_CHANNELS, encode_wav_24k_mono
from fa_tts_dataset.config import TextFieldChoice
from fa_tts_dataset.gemini.audio_client import (
    AudioQAError,
    AudioSynthesisResult,
    AudioSynthesizerRouter,
    TransientAudioError,
    select_utterance_text,
)
from fa_tts_dataset.schemas import Category, DatasetRow
from fa_tts_dataset.storage.audio_db import AudioStateDB, load_text_rows
from fa_tts_dataset.storage.audio_exporter import AudioExporter, write_audio_stats_report

logger = logging.getLogger("fa_tts_dataset.audio_pipeline")


def filter_pending_audio_rows(
    rows: list[DatasetRow],
    audio_db: AudioStateDB,
    *,
    run_dir: Path,
    categories: Sequence[Category] | None = None,
    retry_failed: bool = False,
    overwrite: bool = False,
    max_items: int | None = None,
) -> list[DatasetRow]:
    """Select rows needing audio synthesis while honoring existing WAVs and resume rules."""
    if overwrite:
        selected = list(rows)
    else:
        existing = audio_db.get_existing_statuses(categories=categories)
        selected = []
        for row in rows:
            prev = existing.get(row.id)
            if prev is None:
                selected.append(row)
                continue
            status, wav_rel = prev
            if status == "completed":
                wav_path = run_dir / wav_rel
                if wav_rel and wav_path.is_file() and wav_path.stat().st_size > 44:
                    continue
                # WAV missing on disk; re-queue automatically.
                selected.append(row)
            elif status == "failed" and retry_failed:
                selected.append(row)
    if max_items is not None:
        return selected[:max_items]
    return selected


async def run_audio_generation(
    router: AudioSynthesizerRouter,
    audio_db: AudioStateDB,
    exporter: AudioExporter,
    *,
    run_dir: Path,
    text_db_path: Path,
    default_model: str,
    voice: str,
    language_code: str = "fa-IR",
    text_field: TextFieldChoice = "normalized",
    categories: Sequence[Category] | None = None,
    category_models: dict[Category, str] | None = None,
    concurrency: int = 4,
    max_items: int | None = None,
    retry_failed: bool = False,
    overwrite: bool = False,
    stop_requested: asyncio.Event | None = None,
    drain_seconds: float = 5.0,
    continue_on_transient_errors: bool = True,
    continue_on_all_errors: bool = False,
    max_error_backoff_seconds: float = 120.0,
    on_item_done: Callable[[DatasetRow, AudioSynthesisResult], None] | None = None,
    on_item_failed: Callable[[DatasetRow, AudioQAError], None] | None = None,
    on_api_error: Callable[[DatasetRow, Exception, int, float], None] | None = None,
) -> dict[str, Any]:
    """Synthesize WAV audio for pending utterances in selected categories with crash-safe resume."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if max_items is not None and max_items < 0:
        raise ValueError("max_items must be non-negative")

    all_rows = load_text_rows(text_db_path, categories=categories)
    pending_rows = filter_pending_audio_rows(
        all_rows,
        audio_db,
        run_dir=run_dir,
        categories=categories,
        retry_failed=retry_failed,
        overwrite=overwrite,
        max_items=max_items,
    )

    queue: deque[DatasetRow] = deque(pending_rows)
    pending_tasks: set[asyncio.Task[None]] = set()
    dispatched = 0
    consecutive_errors = 0
    pause_until = 0.0

    async def process_row(row: DatasetRow) -> None:
        nonlocal consecutive_errors, pause_until
        model = (category_models or {}).get(row.category, default_model)
        text_used = select_utterance_text(row, text_field)
        try:
            result = await router.synthesize_utterance(
                row,
                model=model,
                voice=voice,
                language_code=language_code,
                text_field=text_field,
            )
        except AudioQAError as qa_exc:
            consecutive_errors = 0
            pause_until = 0.0
            metrics = qa_exc.qa_result.metrics if qa_exc.qa_result else None
            q_rec = audio_db.record_failed_item(
                row=row,
                model=model,
                voice=voice,
                text_field=text_field,
                text_used=text_used,
                error_code=qa_exc.error_code,
                error_message=qa_exc.detail,
                transcript=qa_exc.transcript,
                actual_duration_sec=metrics.duration_sec if metrics else 0.0,
                rms_dbfs=metrics.rms_dbfs if metrics else -96.0,
                peak_dbfs=metrics.peak_dbfs if metrics else -96.0,
                transcript_similarity=(qa_exc.qa_result.transcript_similarity if qa_exc.qa_result else None),
            )
            exporter.append_quarantine(q_rec)
            audio_db.maybe_backup()
            if on_item_failed is not None:
                on_item_failed(row, qa_exc)
            return
        except Exception as exc:
            err_code = "transient_api_error" if isinstance(exc, TransientAudioError) else type(exc).__name__
            with contextlib.suppress(Exception):
                audio_db.record_transient_error(
                    row_id=row.id,
                    category=row.category,
                    model=model,
                    error_code=err_code,
                    error_message=str(exc),
                )
            is_transient = isinstance(exc, TransientAudioError)
            should_continue = continue_on_all_errors or (is_transient and continue_on_transient_errors)
            if not should_continue:
                logger.error("Stopping on non-transient error row=%s model=%s: %s", row.id, model, exc)
                raise
            consecutive_errors += 1
            delay = min(max_error_backoff_seconds, 2.0 * (1.5 ** min(consecutive_errors - 1, 10)))
            pause_until = max(pause_until, time.monotonic() + delay)
            logger.warning(
                "Error row=%s category=%s model=%s consecutive=%d backoff=%.1fs: %s",
                row.id,
                row.category,
                model,
                consecutive_errors,
                delay,
                exc,
            )
            if on_api_error is not None:
                on_api_error(row, exc, consecutive_errors, delay)
            return

        wav_bytes = encode_wav_24k_mono(result.pcm_bytes, sample_rate=result.sample_rate)
        exporter.write_wav(row.category, row.id, wav_bytes)
        wav_rel = exporter.wav_relpath(row.category, row.id)
        payload_json = audio_db.record_completed_item(
            row=row,
            model=result.model,
            voice=result.voice,
            text_field=result.text_field,
            text_used=result.text_used,
            wav_relpath=wav_rel,
            sample_rate=result.sample_rate,
            channels=TARGET_CHANNELS,
            actual_duration_sec=result.duration_sec,
            rms_dbfs=result.rms_dbfs,
            peak_dbfs=result.peak_dbfs,
            transcript=result.transcript,
            transcript_similarity=result.transcript_similarity,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            audio_output_tokens=result.audio_output_tokens,
            thought_tokens=result.thought_tokens,
            cost_usd=result.cost_usd,
            latency_ms=result.latency_ms,
            attempts=result.attempts,
        )
        exporter.append_completed(row.category, payload_json)
        audio_db.maybe_backup()
        consecutive_errors = 0
        pause_until = 0.0
        if on_item_done is not None:
            on_item_done(row, result)

    stop_task = asyncio.create_task(stop_requested.wait()) if stop_requested is not None else None
    try:
        while stop_requested is None or not stop_requested.is_set():
            if not pending_tasks and not queue:
                break

            now = time.monotonic()
            if queue and pause_until > now:
                wait_sec = pause_until - now
                if pending_tasks:
                    waiting = pending_tasks if stop_task is None else pending_tasks | {stop_task}
                    done, _ = await asyncio.wait(
                        waiting, timeout=wait_sec, return_when=asyncio.FIRST_COMPLETED
                    )
                    if stop_requested is not None and stop_requested.is_set():
                        done, _ = await asyncio.wait(pending_tasks, timeout=drain_seconds)
                    for task in done:
                        if task in pending_tasks:
                            pending_tasks.remove(task)
                            task.result()
                elif stop_requested is not None:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop_requested.wait(), timeout=wait_sec)
                else:
                    await asyncio.sleep(wait_sec)
                continue

            while queue and len(pending_tasks) < concurrency:
                row = queue.popleft()
                dispatched += 1
                pending_tasks.add(asyncio.create_task(process_row(row)))

            if not pending_tasks:
                break
            waiting = pending_tasks if stop_task is None else pending_tasks | {stop_task}
            done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            if stop_requested is not None and stop_requested.is_set():
                done, _ = await asyncio.wait(pending_tasks, timeout=drain_seconds)
            for task in done:
                pending_tasks.remove(task)
                task.result()
    finally:
        cleanup = list(pending_tasks)
        if stop_task is not None:
            cleanup.append(stop_task)
        for task in cleanup:
            task.cancel()
        if cleanup:
            await asyncio.gather(*cleanup, return_exceptions=True)

    stats = audio_db.get_summary_stats(text_db_path)
    stats["selected_categories"] = list(categories) if categories else None
    stats["pending_at_start"] = len(pending_rows)
    write_audio_stats_report(run_dir, stats)
    if dispatched:
        audio_db.maybe_backup(force=True)
    return stats
