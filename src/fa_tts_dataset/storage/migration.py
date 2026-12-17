"""Backfill the payloads omitted by the original metadata-only schema."""

import json
import sqlite3
from pathlib import Path

from fa_tts_dataset.schemas import VALID_CATEGORIES, DatasetRow
from fa_tts_dataset.validation.persian_norm import normalized_dedup_hash


def legacy_files(root: Path) -> list[Path]:
    return [root / "dataset.jsonl", *(root / "shards" / f"{cat}.jsonl" for cat in VALID_CATEGORIES)]


def migrate_payloads(conn: sqlite3.Connection, root: Path) -> None:
    """Run inside one transaction. Never replace JSONL unless every row is accounted for."""
    conn.execute("ALTER TABLE accepted_rows ADD COLUMN payload TEXT")
    for path in legacy_files(root):
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    row = DatasetRow.model_validate_json(line)
                except ValueError:
                    raise ValueError(f"Invalid legacy row at {path}:{number}. Original files preserved.") from None
                existing = conn.execute("SELECT * FROM accepted_rows WHERE row_id = ?", (row.id,)).fetchone()
                payload = row.model_dump_json()
                if (
                    existing is None
                    or existing["norm_hash"] != normalized_dedup_hash(row.normalized_text)
                    or any(
                        existing[k] != getattr(row, k)
                        for k in ("category", "register", "tone", "word_count", "duration_sec")
                    )
                    or existing["payload"] not in (None, payload)
                ):
                    raise ValueError(f"Legacy data conflict at {path}:{number}. Original files preserved.")
                if existing["payload"] is None:
                    conn.execute("UPDATE accepted_rows SET payload = ? WHERE row_id = ?", (payload, row.id))

    missing = conn.execute("SELECT row_id FROM accepted_rows WHERE payload IS NULL LIMIT 1").fetchone()
    if missing:
        raise ValueError(f"Missing legacy text for {missing[0]}. Restore dataset.jsonl or its shard and retry.")

    quarantine = root / "quarantine.jsonl"
    if quarantine.exists():
        with quarantine.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                if not isinstance(json.loads(line), dict):
                    raise ValueError(f"Invalid legacy quarantine row at {quarantine}:{number}")
                conn.execute("INSERT INTO quarantine (payload) VALUES (?)", (line.strip(),))
