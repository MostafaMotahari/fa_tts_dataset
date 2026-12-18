"""Tests for SQLite StateDB deduplication, phoneme tracking, resume, and stratified export."""

import json
from pathlib import Path

from fa_tts_dataset.prompts.system_prompt import FEW_SHOT_EXAMPLES
from fa_tts_dataset.storage.exporter import DatasetExporter
from fa_tts_dataset.storage.state_db import StateDB
from fa_tts_dataset.validation.validator import validate_utterance


def test_state_db_dedup_sequential_ids_and_export(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    exporter = DatasetExporter(tmp_path)

    valid_rows = []
    for ex in FEW_SHOT_EXAMPLES:
        res = validate_utterance(ex)
        assert res.is_valid and res.row is not None
        valid_rows.append(res.row)

    # First registration accepts all 6 rows and assigns sequential 6-digit IDs
    accepted, dupes = db.register_validated_rows(valid_rows)
    assert len(accepted) == 6
    assert len(dupes) == 0
    assert accepted[0].id == "narr_000001"
    assert accepted[2].id == "intr_000001"

    exporter.append_accepted(accepted)

    # Second registration of identical normalized texts detects 6 duplicates
    accepted2, dupes2 = db.register_validated_rows(valid_rows)
    assert len(accepted2) == 0
    assert len(dupes2) == 6

    stats = db.get_summary_stats()
    assert stats["total_rows"] == 6
    assert stats["total_hours"] > 0.0
    assert len(stats["phoneme_counts"]) == 29

    # Add synthetic unique narrative rows so stratified export generates train/val/test
    extra_rows = []
    for i in range(20):
        row = accepted[0].model_copy(
            update={
                "normalized_text": f"کتاب‌های قدیمی شماره {i} کتابخانه در قفسه‌های چوبی چیده شده‌اند.",
                "raw_text": f"کتاب‌های قدیمی شماره {i} کتابخانه در قفسه‌های چوبی چیده شده‌اند.",
            }
        )
        extra_rows.append(row)
    acc_extra, _ = db.register_validated_rows(extra_rows)
    assert len(acc_extra) == 20
    assert acc_extra[0].id == "narr_000002"
    exporter.append_accepted(acc_extra)

    manifest = exporter.export_stratified_splits(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
    assert manifest["train"]["rows"] + manifest["val"]["rows"] + manifest["test"]["rows"] == 26
    assert Path(manifest["train"]["path"]).exists()
    assert json.loads((tmp_path / "exports" / "manifest.json").read_text())["train"]["rows"] > 0

    # API error and rejection error aggregation in summary stats
    for i in range(3):
        db.record_api_error(
            batch_key=f"narr_{i:06d}",
            model="custom-model",
            category="narrative",
            error_message="Interactions API error: HTTP 400 (INVALID_ARGUMENT: Unknown model)",
        )
    db.save_quarantine([{"errors": ["insufficient_diacritics:marks=0,density=0.00"], "payload": {}}])
    stats_with_errs = db.get_summary_stats()
    assert stats_with_errs["top_api_errors"][0]["count"] == 3
    assert "Unknown model" in stats_with_errs["top_api_errors"][0]["error"]
    assert stats_with_errs["top_rejection_errors"][0]["error"] == "insufficient_diacritics"
    assert len(stats_with_errs["recent_api_errors"]) == 3

    db.close()
