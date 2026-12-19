"""Read-only text dataset loader and durable SQLite WAL tracker for audio synthesis."""

import fcntl
import json
import logging
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from fa_tts_dataset.schemas import VALID_CATEGORIES, Category, DatasetRow
from fa_tts_dataset.storage.audio_exporter import AudioExporter
from fa_tts_dataset.storage.durable import snapshot
from fa_tts_dataset.storage.state_db import StateDB


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()


def load_text_rows(
    state_db_path: Path,
    *,
    categories: Sequence[Category] | None = None,
    limit: int | None = None,
) -> list[DatasetRow]:
    """Read validated text rows from state.db in strict read-only mode."""
    if not state_db_path.is_file():
        raise FileNotFoundError(f"No state.db found at {state_db_path}")

    with closing(StateDB(state_db_path, read_only=True)) as text_db:
        if categories:
            placeholders = ",".join("?" for _ in categories)
            sql = f"SELECT payload FROM accepted_rows WHERE category IN ({placeholders}) ORDER BY rowid"
            params: tuple[Any, ...] = tuple(categories)
        else:
            sql = "SELECT payload FROM accepted_rows ORDER BY rowid"
            params = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (*params, limit)
        rows = text_db._conn.execute(sql, params).fetchall()
        return [DatasetRow.model_validate_json(r["payload"]) for r in rows]


class AudioStateDB:
    """Single writer per run for resumable audio synthesis state and QA telemetry."""

    def __init__(self, db_path: Path, *, read_only: bool = False, restore_from: Path | None = None) -> None:
        self.db_path = db_path
        self._lock: BinaryIO | None = None
        self._next_backup = time.monotonic() + 1800
        if read_only:
            if restore_from is not None:
                raise ValueError("A restore requires a writable audio database")
            self._conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
            self._conn.row_factory = sqlite3.Row
            return

        root = db_path.parent
        if restore_from is not None and db_path.exists():
            raise ValueError("Audio database already exists at destination; refusing to overwrite.")
        root.mkdir(parents=True, exist_ok=True)
        self._lock = (root / ".audio.writer.lock").open("a+b")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError(f"Another audio writer is active in {root}. Use audio-stats to monitor it.") from None

        try:
            if restore_from is not None:
                with closing(AudioStateDB(restore_from, read_only=True)) as source:
                    snapshot(source._conn, db_path)
            self._open_writer(root)
        except BaseException:
            self.close()
            raise

    def _open_writer(self, root: Path) -> None:
        existing = self.db_path.exists() and self.db_path.stat().st_size > 0
        self._conn = sqlite3.connect(self.db_path, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        if existing and self._conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("Damaged audio_state.db. Restore a verified audio backup.")
        self._init_schema()
        if existing:
            AudioExporter(root).rebuild(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._conn.in_transaction:
            yield
            return
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            yield

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS audio_items (
                    row_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    model TEXT NOT NULL,
                    voice TEXT NOT NULL,
                    text_field TEXT NOT NULL,
                    text_used TEXT NOT NULL,
                    status TEXT NOT NULL,
                    wav_relpath TEXT NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    actual_duration_sec REAL NOT NULL,
                    expected_duration_sec REAL NOT NULL,
                    rms_dbfs REAL NOT NULL,
                    peak_dbfs REAL NOT NULL,
                    transcript TEXT,
                    transcript_similarity REAL,
                    error_code TEXT,
                    error_message TEXT,
                    attempts INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audio_items_cat_status
                    ON audio_items(category, status);

                CREATE TABLE IF NOT EXISTS audio_api_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    row_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    audio_output_tokens INTEGER NOT NULL,
                    thought_tokens INTEGER NOT NULL,
                    cost_usd REAL,
                    latency_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audio_api_errors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    row_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    model TEXT NOT NULL,
                    error_code TEXT NOT NULL,
                    error_message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audio_errors_code
                    ON audio_api_errors(error_code);

                CREATE TABLE IF NOT EXISTS audio_quarantine (
                    id INTEGER PRIMARY KEY,
                    payload TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        try:
            if hasattr(self, "_conn"):
                self._conn.close()
        finally:
            if self._lock is not None:
                self._lock.close()

    def backup(self, *, automatic: bool = False) -> Path:
        directory = self.db_path.parent / "audio_backups"
        prefix = "auto" if automatic else "manual"
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = directory / f"{prefix}-{stamp}.db"
        snapshot(self._conn, path)
        if automatic:
            for old in sorted(directory.glob("auto-*.db"))[:-2]:
                old.unlink()
        return path

    def maybe_backup(self, *, force: bool = False) -> None:
        if not force and time.monotonic() < self._next_backup:
            return
        try:
            self.backup(automatic=True)
        except (OSError, sqlite3.Error):
            logging.exception("Audio snapshot failed. Committed state remains in %s", self.db_path)
        self._next_backup = time.monotonic() + 1800

    def get_existing_statuses(
        self,
        categories: Sequence[Category] | None = None,
    ) -> dict[str, tuple[str, str]]:
        if categories:
            placeholders = ",".join("?" for _ in categories)
            sql = f"SELECT row_id, status, wav_relpath FROM audio_items WHERE category IN ({placeholders})"
            rows = self._conn.execute(sql, tuple(categories)).fetchall()
        else:
            rows = self._conn.execute("SELECT row_id, status, wav_relpath FROM audio_items").fetchall()
        return {str(r["row_id"]): (str(r["status"]), str(r["wav_relpath"])) for r in rows}

    def completed_payloads(self) -> Iterator[tuple[str, str]]:
        for r in self._conn.execute(
            "SELECT category, payload FROM audio_items WHERE status = 'completed' ORDER BY row_id"
        ):
            yield str(r["category"]), str(r["payload"])

    def quarantine_payloads(self) -> Iterator[str]:
        for r in self._conn.execute("SELECT payload FROM audio_quarantine ORDER BY id"):
            yield str(r["payload"])

    def record_completed_item(
        self,
        *,
        row: DatasetRow,
        model: str,
        voice: str,
        text_field: str,
        text_used: str,
        wav_relpath: str,
        sample_rate: int,
        channels: int,
        actual_duration_sec: float,
        rms_dbfs: float,
        peak_dbfs: float,
        transcript: str | None,
        transcript_similarity: float | None,
        input_tokens: int,
        output_tokens: int,
        audio_output_tokens: int,
        thought_tokens: int,
        cost_usd: float | None,
        latency_ms: float,
        attempts: int,
    ) -> str:
        now = _utc_now()
        manifest_obj = {
            **row.model_dump(),
            "expected_duration_sec": row.duration_sec,
            "duration_sec": actual_duration_sec,
            "audio_path": wav_relpath,
            "sample_rate": sample_rate,
            "channels": channels,
            "model": model,
            "voice": voice,
            "text_field": text_field,
            "text_used": text_used,
            "rms_dbfs": rms_dbfs,
            "peak_dbfs": peak_dbfs,
            "transcript": transcript,
            "transcript_similarity": transcript_similarity,
        }
        payload_json = json.dumps(manifest_obj, ensure_ascii=False)
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO audio_items (
                    row_id, category, model, voice, text_field, text_used, status,
                    wav_relpath, sample_rate, channels, actual_duration_sec,
                    expected_duration_sec, rms_dbfs, peak_dbfs, transcript,
                    transcript_similarity, error_code, error_message, attempts,
                    payload, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?)
                ON CONFLICT(row_id) DO UPDATE SET
                    model=excluded.model,
                    voice=excluded.voice,
                    text_field=excluded.text_field,
                    text_used=excluded.text_used,
                    status='completed',
                    wav_relpath=excluded.wav_relpath,
                    sample_rate=excluded.sample_rate,
                    channels=excluded.channels,
                    actual_duration_sec=excluded.actual_duration_sec,
                    expected_duration_sec=excluded.expected_duration_sec,
                    rms_dbfs=excluded.rms_dbfs,
                    peak_dbfs=excluded.peak_dbfs,
                    transcript=excluded.transcript,
                    transcript_similarity=excluded.transcript_similarity,
                    error_code=NULL,
                    error_message=NULL,
                    attempts=excluded.attempts,
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
                """,
                (
                    row.id,
                    row.category,
                    model,
                    voice,
                    text_field,
                    text_used,
                    wav_relpath,
                    sample_rate,
                    channels,
                    actual_duration_sec,
                    row.duration_sec,
                    rms_dbfs,
                    peak_dbfs,
                    transcript,
                    transcript_similarity,
                    attempts,
                    payload_json,
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO audio_api_calls (
                    row_id, category, model, input_tokens, output_tokens,
                    audio_output_tokens, thought_tokens, cost_usd, latency_ms,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?)
                """,
                (
                    row.id,
                    row.category,
                    model,
                    input_tokens,
                    output_tokens,
                    audio_output_tokens,
                    thought_tokens,
                    cost_usd,
                    latency_ms,
                    now,
                ),
            )
        return payload_json

    def record_failed_item(
        self,
        *,
        row: DatasetRow,
        model: str,
        voice: str,
        text_field: str,
        text_used: str,
        error_code: str,
        error_message: str,
        transcript: str | None = None,
        actual_duration_sec: float = 0.0,
        rms_dbfs: float = -96.0,
        peak_dbfs: float = -96.0,
        transcript_similarity: float | None = None,
        attempts: int = 1,
    ) -> dict[str, Any]:
        now = _utc_now()
        quarantine_obj: dict[str, Any] = {
            "row_id": row.id,
            "category": row.category,
            "model": model,
            "voice": voice,
            "text_field": text_field,
            "text_used": text_used,
            "error_code": error_code,
            "error_message": error_message,
            "transcript": transcript,
            "actual_duration_sec": actual_duration_sec,
            "expected_duration_sec": row.duration_sec,
            "created_at": now,
        }
        quarantine_json = json.dumps(quarantine_obj, ensure_ascii=False)
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO audio_items (
                    row_id, category, model, voice, text_field, text_used, status,
                    wav_relpath, sample_rate, channels, actual_duration_sec,
                    expected_duration_sec, rms_dbfs, peak_dbfs, transcript,
                    transcript_similarity, error_code, error_message, attempts,
                    payload, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'failed', '', 24000, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', ?)
                ON CONFLICT(row_id) DO UPDATE SET
                    model=excluded.model,
                    voice=excluded.voice,
                    text_field=excluded.text_field,
                    text_used=excluded.text_used,
                    status='failed',
                    actual_duration_sec=excluded.actual_duration_sec,
                    rms_dbfs=excluded.rms_dbfs,
                    peak_dbfs=excluded.peak_dbfs,
                    transcript=excluded.transcript,
                    transcript_similarity=excluded.transcript_similarity,
                    error_code=excluded.error_code,
                    error_message=excluded.error_message,
                    attempts=excluded.attempts,
                    updated_at=excluded.updated_at
                """,
                (
                    row.id,
                    row.category,
                    model,
                    voice,
                    text_field,
                    text_used,
                    actual_duration_sec,
                    row.duration_sec,
                    rms_dbfs,
                    peak_dbfs,
                    transcript,
                    transcript_similarity,
                    error_code,
                    error_message[:300],
                    attempts,
                    now,
                ),
            )
            self._conn.execute(
                "INSERT INTO audio_quarantine (payload) VALUES (?)",
                (quarantine_json,),
            )
            self._conn.execute(
                """
                INSERT INTO audio_api_errors (row_id, category, model, error_code, error_message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (row.id, row.category, model, error_code, error_message[:300], now),
            )
        return quarantine_obj

    def record_transient_error(
        self,
        *,
        row_id: str,
        category: str,
        model: str,
        error_code: str,
        error_message: str,
    ) -> None:
        """Record an API/network error without overwriting existing item completion state."""
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO audio_api_errors (row_id, category, model, error_code, error_message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (row_id, category, model, error_code, error_message[:300], _utc_now()),
            )

    def get_summary_stats(self, text_db_path: Path | None = None) -> dict[str, Any]:
        """Return a consistent snapshot of audio synthesis progress, quality, and errors."""
        if self._conn.in_transaction:
            return self._read_summary_stats(text_db_path)
        with self._conn:
            self._conn.execute("BEGIN")
            return self._read_summary_stats(text_db_path)

    def _read_summary_stats(self, text_db_path: Path | None) -> dict[str, Any]:
        text_counts: dict[Category, dict[str, float | int]] = {
            cat: {"rows": 0, "hours": 0.0} for cat in VALID_CATEGORIES
        }
        if text_db_path is not None and text_db_path.is_file():
            with closing(StateDB(text_db_path, read_only=True)) as text_db:
                prog = text_db.get_progress_by_category()
                for cat in VALID_CATEGORIES:
                    text_counts[cat] = {
                        "rows": int(prog[cat]["rows"]),
                        "hours": float(prog[cat]["hours"]),
                    }

        categories: dict[Category, dict[str, Any]] = {
            cat: {
                "text_rows": int(text_counts[cat]["rows"]),
                "text_hours": round(float(text_counts[cat]["hours"]), 4),
                "completed_rows": 0,
                "failed_rows": 0,
                "actual_duration_sec": 0.0,
                "actual_hours": 0.0,
                "expected_hours": 0.0,
            }
            for cat in VALID_CATEGORIES
        }

        rows = self._conn.execute(
            """
            SELECT category,
                   SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_rows,
                   SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_rows,
                   COALESCE(SUM(CASE WHEN status = 'completed' THEN actual_duration_sec ELSE 0.0 END), 0.0) AS actual_sec,
                   COALESCE(SUM(CASE WHEN status = 'completed' THEN expected_duration_sec ELSE 0.0 END), 0.0) AS expected_sec
            FROM audio_items
            GROUP BY category
            """
        ).fetchall()
        for r in rows:
            cat = r["category"]
            if cat in categories:
                actual_sec = float(r["actual_sec"])
                expected_sec = float(r["expected_sec"])
                categories[cat]["completed_rows"] = int(r["completed_rows"] or 0)
                categories[cat]["failed_rows"] = int(r["failed_rows"] or 0)
                categories[cat]["actual_duration_sec"] = round(actual_sec, 2)
                categories[cat]["actual_hours"] = round(actual_sec / 3600.0, 4)
                categories[cat]["expected_hours"] = round(expected_sec / 3600.0, 4)

        api_row = self._conn.execute(
            """
            SELECT COUNT(*) AS calls,
                   COALESCE(SUM(input_tokens), 0) AS input_tokens,
                   COALESCE(SUM(output_tokens), 0) AS output_tokens,
                   COALESCE(SUM(audio_output_tokens), 0) AS audio_output_tokens,
                   COALESCE(SUM(thought_tokens), 0) AS thought_tokens,
                   COALESCE(SUM(cost_usd), 0.0) AS cost_usd
            FROM audio_api_calls
            """
        ).fetchone()

        err_rows = self._conn.execute(
            """
            SELECT error_code, error_message, COUNT(*) AS cnt, MAX(created_at) AS last_seen
            FROM audio_api_errors
            GROUP BY error_code, error_message
            ORDER BY cnt DESC, last_seen DESC
            LIMIT 10
            """
        ).fetchall()
        recent_rows = self._conn.execute(
            """
            SELECT created_at, row_id, category, model, error_code, error_message
            FROM audio_api_errors
            ORDER BY id DESC
            LIMIT 5
            """
        ).fetchall()

        total_completed = sum(int(c["completed_rows"]) for c in categories.values())
        total_failed = sum(int(c["failed_rows"]) for c in categories.values())
        total_text_rows = sum(int(c["text_rows"]) for c in categories.values())
        total_actual_sec = sum(float(c["actual_duration_sec"]) for c in categories.values())

        return {
            "total_text_rows": total_text_rows,
            "total_completed": total_completed,
            "total_failed": total_failed,
            "total_actual_duration_sec": round(total_actual_sec, 2),
            "total_actual_hours": round(total_actual_sec / 3600.0, 4),
            "categories": categories,
            "api": {
                "calls": int(api_row["calls"]),
                "input_tokens": int(api_row["input_tokens"]),
                "output_tokens": int(api_row["output_tokens"]),
                "audio_output_tokens": int(api_row["audio_output_tokens"]),
                "thought_tokens": int(api_row["thought_tokens"]),
                "cost_usd": round(float(api_row["cost_usd"]), 4),
            },
            "top_errors": [
                {
                    "error_code": str(r["error_code"]),
                    "error": str(r["error_message"]),
                    "count": int(r["cnt"]),
                    "last_seen": str(r["last_seen"]),
                }
                for r in err_rows
            ],
            "recent_errors": [dict(r) for r in recent_rows],
        }
