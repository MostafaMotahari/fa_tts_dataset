"""Tests for read-only state.db loading, AudioStateDB locking/backup, and AudioExporter."""

import json
from contextlib import closing
from pathlib import Path

import pytest

from fa_tts_dataset.audio.pcm_utils import encode_wav_24k_mono
from fa_tts_dataset.audio_pipeline import filter_pending_audio_rows
from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.storage.audio_db import AudioStateDB, load_text_rows
from fa_tts_dataset.storage.audio_exporter import AudioExporter
from fa_tts_dataset.storage.exporter import DatasetExporter
from fa_tts_dataset.storage.state_db import StateDB
from fa_tts_dataset.validation.validator import validate_utterance


def _seed_text_run(run_dir: Path):
    db = StateDB(run_dir / "state.db")
    exp = DatasetExporter(run_dir)
    valid = []
    for ex in FEW_SHOT_EXAMPLES:
        res = validate_utterance(ex)
        assert res.is_valid and res.row is not None
        valid.append(res.row)
    acc, _ = db.register_validated_rows(valid)
    exp.append_accepted(acc)
    return db, acc


def test_audio_storage_resumability_backup_and_readonly_text_access(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_audio"
    text_db, accepted = _seed_text_run(run_dir)
    try:
        # Even while text_db holds .writer.lock, load_text_rows reads state.db safely in read_only=True!
        narr_rows = load_text_rows(run_dir / "state.db", categories=["narrative"])
        assert [r.category for r in narr_rows] == ["narrative"]
        assert len(narr_rows) == 1

        all_rows = load_text_rows(run_dir / "state.db")
        assert len(all_rows) == len(accepted)
    finally:
        text_db.close()

    exporter = AudioExporter(run_dir)
    with closing(AudioStateDB(run_dir / "audio_state.db")) as adb:
        # Single-writer lock enforced on audio_state.db, while read_only works
        with pytest.raises(RuntimeError, match="Another audio writer"):
            AudioStateDB(run_dir / "audio_state.db")
        with closing(AudioStateDB(run_dir / "audio_state.db", read_only=True)) as ro:
            assert ro.get_summary_stats(run_dir / "state.db")["total_text_rows"] == len(accepted)

        row0 = all_rows[0]
        wav_bytes = encode_wav_24k_mono(b"\x10\x00" * 24000)
        wav_path = exporter.write_wav(row0.category, row0.id, wav_bytes)
        assert wav_path.is_file()
        payload_json = adb.record_completed_item(
            row=row0,
            model="gemini-4-live",
            voice="Kore",
            text_field="normalized",
            text_used=row0.normalized_text,
            wav_relpath=exporter.wav_relpath(row0.category, row0.id),
            sample_rate=24000,
            channels=1,
            actual_duration_sec=1.0,
            rms_dbfs=-20.0,
            peak_dbfs=-10.0,
            transcript=row0.normalized_text,
            transcript_similarity=0.98,
            input_tokens=50,
            output_tokens=100,
            audio_output_tokens=90,
            thought_tokens=0,
            cost_usd=0.0012,
            latency_ms=420.0,
            attempts=1,
        )
        exporter.append_completed(row0.category, payload_json)

        row1 = all_rows[1]
        q_rec = adb.record_failed_item(
            row=row1,
            model="gemini-4-live",
            voice="Kore",
            text_field="normalized",
            text_used=row1.normalized_text,
            error_code="audio_silent",
            error_message="rms=-80.0dBFS",
        )
        exporter.append_quarantine(q_rec)

        # Completed row is skipped, failed row skipped unless retry_failed=True
        pending_default = filter_pending_audio_rows(all_rows, adb, run_dir=run_dir)
        assert row0.id not in {r.id for r in pending_default}
        assert row1.id not in {r.id for r in pending_default}

        pending_retry = filter_pending_audio_rows(all_rows, adb, run_dir=run_dir, retry_failed=True)
        assert row1.id in {r.id for r in pending_retry}

        # Deleting the WAV file causes filter_pending_audio_rows to re-queue row0 automatically
        wav_path.unlink()
        pending_missing = filter_pending_audio_rows(all_rows, adb, run_dir=run_dir)
        assert row0.id in {r.id for r in pending_missing}

        snap = adb.backup()
        assert snap.is_file()

    # Delete manifests and verify AudioStateDB writer open rebuilds them identically
    exporter.manifest_path.unlink()
    exporter.quarantine_path.unlink()
    with closing(AudioStateDB(run_dir / "audio_state.db")) as adb2:
        stats = adb2.get_summary_stats(run_dir / "state.db")
        assert stats["total_completed"] == 1
        assert stats["total_failed"] == 1
        assert stats["top_errors"][0]["error_code"] == "audio_silent"
    manifest_lines = exporter.manifest_path.read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 1
    assert json.loads(manifest_lines[0])["audio_path"] == f"audio/{row0.category}/{row0.id}.wav"
