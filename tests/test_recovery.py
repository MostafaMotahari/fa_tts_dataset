"""Exercise recovery at real process boundaries, including uncheckpointed WAL frames."""

import asyncio
import json
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from fa_tts_dataset.cli import app
from fa_tts_dataset.gemini.batch_api import BatchJobManager
from fa_tts_dataset.gemini.client import GenerationResponse
from fa_tts_dataset.pipeline import ingest_batch_items, run_interactive_generation
from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.storage import DatasetExporter, StateDB
from fa_tts_dataset.storage.durable import atomic_text


def ingest(db, exporter, key="narrative_000000"):
    return ingest_batch_items(
        db,
        exporter,
        batch_key=key,
        mode="batch",
        model="test",
        category="narrative",
        raw_items=[FEW_SHOT_EXAMPLES[0], FEW_SHOT_EXAMPLES[0], FEW_SHOT_EXAMPLES[1]],
        input_tokens=100,
        output_tokens=220,
        thought_tokens=20,
        latency_ms=1.0,
    )


def crash_child(root: Path, point: str):
    db = StateDB(root / "state.db")
    exporter = DatasetExporter(root)

    def crash(*args, **kwargs):
        if point == "after":
            exporter.dataset_path.write_bytes(b'{"id":')
        os.kill(os.getpid(), signal.SIGKILL)

    if point == "before":
        db.record_api_call = crash
    else:
        exporter.append_accepted = crash
    ingest(db, exporter)


@pytest.mark.parametrize("point", ["before", "after"])
def test_sigkill_around_commit_and_retry(tmp_path, point):
    child = subprocess.run([sys.executable, __file__, str(tmp_path), point], timeout=15, check=False)
    assert child.returncode == -signal.SIGKILL
    exporter = DatasetExporter(tmp_path)
    with closing(StateDB(tmp_path / "state.db")) as db:
        restored = db.get_summary_stats()
        assert restored["total_rows"] == restored["api"]["calls"] == int(point == "after")
        assert any(restored["phoneme_counts"].values()) == (point == "after")
        # If killed during commit, a retry saves the batch. A completed batch is a no-op.
        result = ingest(db, exporter)
        assert result.accepted == int(point == "before")
        assert ingest(db, exporter).accepted == 0
        stats = db.get_summary_stats()
        assert stats["total_rows"] == stats["api"]["calls"] == 1
        assert stats["api"]["input_tokens"] == 100
        assert stats["api"]["duplicate_count"] == stats["api"]["rejected_count"] == 1
        dataset = exporter.dataset_path.read_text()
        assert json.loads(dataset)["id"] == "narr_000001"
        assert json.loads(dataset)["phonemes"] == FEW_SHOT_EXAMPLES[0].phonemes
        assert (exporter.shards_dir / "narrative.jsonl").read_text() == dataset
        assert len(exporter.quarantine_path.read_text().splitlines()) == 2


def test_lock_readers_snapshot_and_recover(tmp_path, monkeypatch):
    monkeypatch.setenv("FA_TTS_OUTPUT_DIR", str(tmp_path))
    runner = CliRunner()
    run = tmp_path / "pilot"
    path = run / "state.db"
    with closing(StateDB(path)) as db:
        assert db._conn.execute("PRAGMA synchronous").fetchone()[0] == 2
        ingest(db, DatasetExporter(run))
        with pytest.raises(RuntimeError, match="Another writer"):
            StateDB(path)
        for command in ("stats", "backup"):
            result = runner.invoke(app, [command, "--run-name", "pilot"])
            assert result.exit_code == 0, result.exception
        assert runner.invoke(app, ["recover", "--run-name", "pilot"]).exit_code != 0
        for _ in range(3):
            db.backup(automatic=True)
        assert len(list((run / "backups").glob("auto-*.db"))) == 2

    (backup,) = (run / "backups").glob("manual-*.db")
    copy = tmp_path / "restored"
    restore = ["recover", "--run-name", "restored", "--from-backup", str(backup)]
    result = runner.invoke(app, restore)
    assert result.exit_code == 0, result.exception
    assert runner.invoke(app, restore).exit_code != 0
    (copy / "quarantine.jsonl").write_text("corrupt tail")
    result = runner.invoke(app, ["recover", "--run-name", "restored"])
    assert result.exit_code == 0, result.exception
    for name in ["dataset.jsonl", "quarantine.jsonl", "shards/narrative.jsonl"]:
        assert (run / name).read_bytes() == (copy / name).read_bytes()
    assert json.loads((copy / "stats.json").read_text())["total_rows"] == 1
    (copy / "dataset.jsonl").unlink()
    assert runner.invoke(app, ["export", "--run-name", "restored"]).exit_code == 0
    assert json.loads((copy / "exports/train.jsonl").read_text())["id"] == "narr_000001"


def test_rejected_batch_error_only(tmp_path):
    path = tmp_path / "state.db"
    with closing(StateDB(path)) as db:
        for _ in range(2):
            ingest_batch_items(
                db,
                DatasetExporter(tmp_path),
                batch_key="bad",
                mode="batch",
                model="test",
                category="narrative",
                raw_items=[],
                input_tokens=1,
                output_tokens=2,
                thought_tokens=0,
                latency_ms=0,
                batch_error="empty_response",
            )
        assert db.get_summary_stats()["api"]["calls"] == 1
    (tmp_path / "quarantine.jsonl").unlink()
    with closing(StateDB(path)):
        assert json.loads((tmp_path / "quarantine.jsonl").read_text())["errors"] == ["empty_response"]


def test_legacy_migration_uses_shards_or_stops_without_overwriting(tmp_path):
    path = tmp_path / "state.db"
    exporter = DatasetExporter(tmp_path)
    with closing(StateDB(path)) as db:
        ingest(db, exporter)
    payload = exporter.dataset_path.read_bytes()
    quarantine = exporter.quarantine_path.read_bytes()
    exporter.dataset_path.unlink()
    shard = exporter.shards_dir / "narrative.jsonl"
    shard.unlink()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("ALTER TABLE accepted_rows DROP COLUMN payload")
        conn.execute("DROP TABLE quarantine")

    with pytest.raises(ValueError, match="Missing legacy text"):
        StateDB(path)
    assert exporter.quarantine_path.read_bytes() == quarantine
    assert not exporter.dataset_path.exists()
    assert (tmp_path / "backups/before-migration.db").is_file()
    shard.write_bytes(payload)
    with closing(StateDB(path)) as db:
        assert db.get_summary_stats()["total_rows"] == 1
        assert exporter.dataset_path.read_bytes() == payload
        assert exporter.quarantine_path.read_bytes() == quarantine
    with closing(StateDB(path)):
        assert exporter.quarantine_path.read_bytes() == quarantine


def test_orphan_files_and_interrupted_replacement(tmp_path):
    path = tmp_path / "dataset.jsonl"
    path.write_text("existing")
    with pytest.raises(RuntimeError, match="without state.db"):
        StateDB(tmp_path / "state.db")
    with pytest.raises(OSError), atomic_text(path) as stream:
        stream.write("partial")
        raise OSError("simulated full disk")
    assert path.read_text() == "existing"


async def test_stop_drains_fast_requests_and_cancels_slow_ones(tmp_path):
    stop = asyncio.Event()
    started = []
    cancelled = asyncio.Event()

    async def generate(spec, **kwargs):
        started.append(spec.batch_key)
        if spec.category == "narrative":
            stop.set()
            await asyncio.sleep(0)
            return GenerationResponse([FEW_SHOT_EXAMPLES[0]], 1, 2, 0, 0, None)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    with closing(StateDB(tmp_path / "state.db")) as db:
        async with asyncio.timeout(3):
            stats = await run_interactive_generation(
                SimpleNamespace(generate_batch=generate),
                db,
                DatasetExporter(tmp_path),
                run_dir=tmp_path,
                total_hours=1,
                default_model="test",
                mode="standard",
                thinking_level="low",
                concurrency=2,
                stop_requested=stop,
                drain_seconds=0.05,
            )
        assert len(started) == 2
        assert cancelled.is_set()
        assert stats["total_rows"] == 1
        assert list((tmp_path / "backups").glob("auto-*.db"))


def test_incomplete_batch_collection_resumes_without_double_counting(tmp_path):
    sdk = MagicMock()
    sdk.batches.get.return_value = SimpleNamespace(
        state="JOB_STATE_SUCCEEDED",
        dest=SimpleNamespace(file_name="files/test"),
        model="test",
    )
    data = [{"key": "first", "error": "invalid batch"}]

    def download(*, file, destination):
        Path(destination).write_text("".join(json.dumps(line) + "\n" for line in data))

    sdk.files.download.side_effect = download
    path = tmp_path / "state.db"
    with closing(StateDB(path)) as db:
        db.register_batch_job(
            job_name="batches/test",
            model="test",
            display_name="test",
            status="pending",
            request_count=2,
            input_jsonl_path="input.jsonl",
            batch_keys=[("first", "narrative"), ("second", "narrative")],
        )
        manager = BatchJobManager(sdk, tmp_path, db, DatasetExporter(tmp_path))
        with pytest.raises(ValueError, match="Incomplete result"):
            manager.collect_job("batches/test")
        assert len(db.list_pending_batch_jobs()) == 1
    # Simulate a retry with the entire file, including the previously committed error line.
    text = json.dumps({"items": [None, FEW_SHOT_EXAMPLES[0].model_dump()]})
    data.append({"key": "second", "response": {"candidates": [{"content": {"parts": [{"text": text}]}}]}})
    with closing(StateDB(path)) as db:
        manager = BatchJobManager(sdk, tmp_path, db, DatasetExporter(tmp_path))
        result = manager.collect_job("batches/test")
        assert (result.accepted, result.rejected) == (1, 1)
        assert not db.list_pending_batch_jobs()
        assert db.get_summary_stats()["api"]["calls"] == 2
        assert len((tmp_path / "quarantine.jsonl").read_text().splitlines()) == 2


if __name__ == "__main__":
    crash_child(Path(sys.argv[1]), sys.argv[2])
