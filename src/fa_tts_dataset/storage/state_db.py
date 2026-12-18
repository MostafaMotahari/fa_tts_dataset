"""SQLite persistence for deduplication, quota progress, phoneme balance, and batch jobs."""

import fcntl
import json
import logging
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from fa_tts_dataset.config import CATEGORY_SPECS
from fa_tts_dataset.schemas import VALID_CATEGORIES, Category, DatasetRow
from fa_tts_dataset.storage.durable import snapshot
from fa_tts_dataset.storage.exporter import DatasetExporter
from fa_tts_dataset.storage.migration import legacy_files, migrate_payloads
from fa_tts_dataset.validation.persian_norm import extract_opener_ngram, normalized_dedup_hash
from fa_tts_dataset.validation.phonemes import ALLOWED_PHONEMES


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()


class StateDB:
    """Single writer per run. Readers can inspect committed data during generation."""

    def __init__(self, db_path: Path, *, read_only: bool = False, restore_from: Path | None = None) -> None:
        self.db_path = db_path
        self._lock: BinaryIO | None = None
        self._next_backup = time.monotonic() + 1800
        if read_only:
            if restore_from is not None:
                raise ValueError("A restore requires a writable run")
            self._conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
            self._conn.row_factory = sqlite3.Row
            return

        root = db_path.parent
        if restore_from is not None and root.exists():
            raise ValueError("Restore requires a new run name. The existing run was left untouched.")
        root.mkdir(parents=True, exist_ok=restore_from is None)
        self._lock = (root / ".writer.lock").open("a+b")
        try:
            # Never unlink the lock file. The kernel releases the lock even after SIGKILL.
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError(f"Another writer is active in {root}. Use stats to monitor it.") from None

        try:
            if restore_from is not None:
                with closing(StateDB(restore_from, read_only=True)) as source:
                    source._require_payload_schema()
                    snapshot(source._conn, db_path)
            self._open_writer(root)
        except BaseException:
            self.close()
            raise

    def _open_writer(self, root: Path) -> None:
        existing = self.db_path.exists() and self.db_path.stat().st_size > 0
        outputs = [*legacy_files(root), root / "quarantine.jsonl"]
        prior_data = any(p.exists() and p.stat().st_size for p in outputs)
        if not existing and (
            prior_data or Path(f"{self.db_path}-wal").exists() or any((root / "backups").glob("*.db"))
        ):
            raise RuntimeError("Existing run data without state.db. Restore the database or use a new run name.")
        self._conn = sqlite3.connect(self.db_path, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        if existing and self._conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("Damaged run database. Restore a verified backup.")
        columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(accepted_rows)")}
        if not columns and prior_data:
            raise RuntimeError("Missing accepted_rows table. Refusing to overwrite existing JSONL.")
        legacy = bool(columns and "payload" not in columns)
        if legacy and not (root / "backups" / "before-migration.db").exists():
            snapshot(self._conn, root / "backups" / "before-migration.db")
        self._init_schema()
        if legacy:
            with self.transaction():
                migrate_payloads(self._conn, root)
            self.maybe_backup(force=True)
        if existing:
            DatasetExporter(root).rebuild(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Only the outermost operation commits, including on calls to existing helpers."""
        if self._conn.in_transaction:
            yield
            return
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            yield

    def _require_payload_schema(self) -> None:
        columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(accepted_rows)")}
        if "payload" not in columns:
            raise ValueError("No complete row data in this database. Run recover on the original run first.")

    def backup(self, *, automatic: bool = False) -> Path:
        self._require_payload_schema()
        directory = self.db_path.parent / "backups"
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
            logging.exception("Snapshot failed. Committed rows remain in %s", self.db_path)
        self._next_backup = time.monotonic() + 1800

    def accepted_payloads(self) -> Iterator[tuple[str, str]]:
        for row in self._conn.execute("SELECT category, payload FROM accepted_rows ORDER BY rowid"):
            if row["payload"] is None:
                raise ValueError("Incomplete database payload. Restore a backup before continuing.")
            yield row["category"], row["payload"]

    def quarantine_payloads(self) -> Iterator[str]:
        for row in self._conn.execute("SELECT payload FROM quarantine ORDER BY id"):
            yield row[0]

    def save_quarantine(self, records: list[dict[str, Any]]) -> None:
        with self.transaction():
            self._conn.executemany(
                "INSERT INTO quarantine (payload) VALUES (?)",
                [(json.dumps(record, ensure_ascii=False),) for record in records],
            )

    def has_api_call(self, batch_key: str) -> bool:
        return self._conn.execute("SELECT 1 FROM api_calls WHERE batch_key = ?", (batch_key,)).fetchone() is not None

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS accepted_rows (
                    norm_hash TEXT PRIMARY KEY,
                    row_id TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    register TEXT NOT NULL,
                    tone TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    duration_sec REAL NOT NULL,
                    opener_3gram TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_accepted_cat_opener
                    ON accepted_rows (category, opener_3gram);

                CREATE TABLE IF NOT EXISTS category_counters (
                    category TEXT PRIMARY KEY,
                    next_seq INTEGER NOT NULL DEFAULT 1,
                    next_batch_idx INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS phoneme_counts (
                    phoneme TEXT PRIMARY KEY,
                    count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS api_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_key TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    model TEXT NOT NULL,
                    category TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    thought_tokens INTEGER NOT NULL,
                    cost_usd REAL,
                    accepted_count INTEGER NOT NULL,
                    rejected_count INTEGER NOT NULL,
                    duplicate_count INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_api_batch_key ON api_calls(batch_key);

                CREATE TABLE IF NOT EXISTS api_errors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    category TEXT NOT NULL,
                    error_message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_api_errors_msg ON api_errors(error_message);

                CREATE TABLE IF NOT EXISTS quarantine (
                    id INTEGER PRIMARY KEY,
                    payload TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS batch_jobs (
                    job_name TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_count INTEGER NOT NULL,
                    input_jsonl_path TEXT NOT NULL,
                    collected INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS batch_prompt_keys (
                    batch_key TEXT PRIMARY KEY,
                    job_name TEXT NOT NULL,
                    category TEXT NOT NULL
                );
                """
            )
            for cat in VALID_CATEGORIES:
                self._conn.execute(
                    "INSERT OR IGNORE INTO category_counters (category, next_seq, next_batch_idx) VALUES (?, 1, 0)",
                    (cat,),
                )
            for ph in sorted(ALLOWED_PHONEMES):
                self._conn.execute(
                    "INSERT OR IGNORE INTO phoneme_counts (phoneme, count) VALUES (?, 0)",
                    (ph,),
                )

    def close(self) -> None:
        try:
            if hasattr(self, "_conn"):
                self._conn.close()
        finally:
            if self._lock is not None:
                self._lock.close()

    def reserve_batch_index(self, category: Category) -> int:
        """Atomically reserve and increment the next unique batch seed index for category."""
        with self.transaction():
            row = self._conn.execute(
                "SELECT next_batch_idx FROM category_counters WHERE category = ?",
                (category,),
            ).fetchone()
            idx = int(row["next_batch_idx"]) if row else 0
            self._conn.execute(
                "UPDATE category_counters SET next_batch_idx = ? WHERE category = ?",
                (idx + 1, category),
            )
            return idx

    def register_validated_rows(
        self,
        rows: list[DatasetRow],
    ) -> tuple[list[DatasetRow], list[DatasetRow]]:
        """Deduplicate rows against accepted_rows, assign sequential IDs, and persist.

        Returns (accepted_with_assigned_ids, duplicate_rows).
        """
        if not rows:
            return [], []

        accepted: list[DatasetRow] = []
        duplicates: list[DatasetRow] = []
        phoneme_delta: Counter[str] = Counter()
        now = _utc_now()

        with self.transaction():
            # Cache next_seq per category inside the transaction
            seq_cache: dict[str, int] = {}
            for row in rows:
                norm_hash = normalized_dedup_hash(row.normalized_text)
                exists = self._conn.execute(
                    "SELECT 1 FROM accepted_rows WHERE norm_hash = ?",
                    (norm_hash,),
                ).fetchone()
                if exists is not None:
                    duplicates.append(row)
                    continue

                cat = row.category
                if cat not in seq_cache:
                    seq_row = self._conn.execute(
                        "SELECT next_seq FROM category_counters WHERE category = ?",
                        (cat,),
                    ).fetchone()
                    seq_cache[cat] = int(seq_row["next_seq"])

                seq = seq_cache[cat]
                seq_cache[cat] = seq + 1
                prefix = CATEGORY_SPECS[cat].id_prefix
                assigned_id = f"{prefix}_{seq:06d}"
                assigned_row = row.model_copy(update={"id": assigned_id})
                opener = extract_opener_ngram(row.normalized_text, n=3)

                self._conn.execute(
                    """
                    INSERT INTO accepted_rows (
                        norm_hash, row_id, category, register, tone,
                        word_count, duration_sec, opener_3gram, created_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        norm_hash,
                        assigned_id,
                        cat,
                        row.register,
                        row.tone,
                        row.word_count,
                        row.duration_sec,
                        opener,
                        now,
                        assigned_row.model_dump_json(),
                    ),
                )
                accepted.append(assigned_row)

                for tok in assigned_row.phonemes.split():
                    if tok in ALLOWED_PHONEMES:
                        phoneme_delta[tok] += 1

            for cat, next_seq in seq_cache.items():
                self._conn.execute(
                    "UPDATE category_counters SET next_seq = ? WHERE category = ?",
                    (next_seq, cat),
                )

            for ph, delta in phoneme_delta.items():
                self._conn.execute(
                    "UPDATE phoneme_counts SET count = count + ? WHERE phoneme = ?",
                    (delta, ph),
                )

        return accepted, duplicates

    def record_api_call(
        self,
        *,
        batch_key: str,
        mode: str,
        model: str,
        category: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int,
        cost_usd: float | None,
        accepted_count: int,
        rejected_count: int,
        duplicate_count: int,
        latency_ms: float,
    ) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO api_calls (
                    batch_key, mode, model, category, input_tokens, output_tokens,
                    thought_tokens, cost_usd, accepted_count, rejected_count,
                    duplicate_count, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_key,
                    mode,
                    model,
                    category,
                    input_tokens,
                    output_tokens,
                    thought_tokens,
                    cost_usd,
                    accepted_count,
                    rejected_count,
                    duplicate_count,
                    latency_ms,
                    _utc_now(),
                ),
            )

    def record_api_error(
        self,
        *,
        batch_key: str,
        model: str,
        category: str,
        error_message: str,
    ) -> None:
        """Persist a failed API/batch call reason for diagnostics and top-error reporting."""
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO api_errors (batch_key, model, category, error_message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (batch_key, model, category, error_message[:300], _utc_now()),
            )

    def register_batch_job(
        self,
        *,
        job_name: str,
        model: str,
        display_name: str,
        status: str,
        request_count: int,
        input_jsonl_path: str,
        batch_keys: list[tuple[str, Category]],
    ) -> None:
        now = _utc_now()
        with self.transaction():
            self._conn.execute(
                """
                INSERT OR REPLACE INTO batch_jobs (
                    job_name, model, display_name, status, request_count,
                    input_jsonl_path, collected, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (job_name, model, display_name, status, request_count, input_jsonl_path, now, now),
            )
            self._conn.executemany(
                "INSERT OR REPLACE INTO batch_prompt_keys (batch_key, job_name, category) VALUES (?, ?, ?)",
                [(bk, job_name, cat) for bk, cat in batch_keys],
            )

    def update_batch_job_status(
        self,
        job_name: str,
        status: str,
        *,
        collected: bool | None = None,
    ) -> None:
        with self.transaction():
            if collected is None:
                self._conn.execute(
                    "UPDATE batch_jobs SET status = ?, updated_at = ? WHERE job_name = ?",
                    (status, _utc_now(), job_name),
                )
            else:
                self._conn.execute(
                    "UPDATE batch_jobs SET status = ?, collected = ?, updated_at = ? WHERE job_name = ?",
                    (status, 1 if collected else 0, _utc_now(), job_name),
                )

    def list_pending_batch_jobs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM batch_jobs WHERE collected = 0 ORDER BY created_at ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_batch_key_categories(self, job_name: str) -> dict[str, Category]:
        rows = self._conn.execute(
            "SELECT batch_key, category FROM batch_prompt_keys WHERE job_name = ?",
            (job_name,),
        ).fetchall()
        return {str(r["batch_key"]): r["category"] for r in rows}

    def get_progress_by_category(self) -> dict[Category, dict[str, float | int]]:
        result: dict[Category, dict[str, float | int]] = {
            cat: {"rows": 0, "duration_sec": 0.0, "hours": 0.0, "word_count": 0}
            for cat in VALID_CATEGORIES
        }
        rows = self._conn.execute(
            """
            SELECT category,
                   COUNT(*) AS rows,
                   COALESCE(SUM(duration_sec), 0.0) AS duration_sec,
                   COALESCE(SUM(word_count), 0) AS word_count
            FROM accepted_rows
            GROUP BY category
            """
        ).fetchall()
        for r in rows:
            cat = r["category"]
            if cat in result:
                sec = float(r["duration_sec"])
                result[cat] = {
                    "rows": int(r["rows"]),
                    "duration_sec": round(sec, 2),
                    "hours": round(sec / 3600.0, 4),
                    "word_count": int(r["word_count"]),
                }
        return result

    def get_underrepresented_phonemes(self, limit: int = 5) -> list[str]:
        rows = self._conn.execute(
            "SELECT phoneme FROM phoneme_counts ORDER BY count ASC, phoneme ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [str(r["phoneme"]) for r in rows]

    def get_overused_openers(
        self,
        category: Category,
        *,
        min_count: int = 3,
        limit: int = 6,
    ) -> list[str]:
        rows = self._conn.execute(
            """
            SELECT opener_3gram, COUNT(*) AS cnt
            FROM accepted_rows
            WHERE category = ? AND opener_3gram != ''
            GROUP BY opener_3gram
            HAVING cnt >= ?
            ORDER BY cnt DESC
            LIMIT ?
            """,
            (category, min_count, limit),
        ).fetchall()
        return [str(r["opener_3gram"]) for r in rows]

    def get_summary_stats(self) -> dict[str, Any]:
        """Use one read snapshot so stats stay consistent during concurrent commits."""
        if self._conn.in_transaction:
            return self._read_summary_stats()
        with self._conn:
            self._conn.execute("BEGIN")
            return self._read_summary_stats()

    def _read_summary_stats(self) -> dict[str, Any]:
        cat_progress = self.get_progress_by_category()
        total_rows = sum(int(v["rows"]) for v in cat_progress.values())
        total_sec = sum(float(v["duration_sec"]) for v in cat_progress.values())
        total_words = sum(int(v["word_count"]) for v in cat_progress.values())

        reg_rows = self._conn.execute(
            "SELECT register, COUNT(*) AS rows, COALESCE(SUM(duration_sec), 0.0) AS sec FROM accepted_rows GROUP BY register"
        ).fetchall()
        tone_rows = self._conn.execute(
            "SELECT tone, COUNT(*) AS rows, COALESCE(SUM(duration_sec), 0.0) AS sec FROM accepted_rows GROUP BY tone"
        ).fetchall()
        phon_rows = self._conn.execute(
            "SELECT phoneme, count FROM phoneme_counts ORDER BY count DESC, phoneme ASC"
        ).fetchall()
        api_row = self._conn.execute(
            """
            SELECT COUNT(*) AS calls,
                   COALESCE(SUM(input_tokens), 0) AS input_tokens,
                   COALESCE(SUM(output_tokens), 0) AS output_tokens,
                   COALESCE(SUM(thought_tokens), 0) AS thought_tokens,
                   COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                   COALESCE(SUM(accepted_count), 0) AS accepted_count,
                   COALESCE(SUM(rejected_count), 0) AS rejected_count,
                   COALESCE(SUM(duplicate_count), 0) AS duplicate_count
            FROM api_calls
            """
        ).fetchone()

        total_candidates = (
            int(api_row["accepted_count"])
            + int(api_row["rejected_count"])
            + int(api_row["duplicate_count"])
        )
        pass_rate = (
            round(int(api_row["accepted_count"]) / total_candidates, 4)
            if total_candidates > 0
            else 0.0
        )

        has_api_errors = (
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'api_errors'"
            ).fetchone()
            is not None
        )
        top_api_errors: list[dict[str, Any]] = []
        recent_api_errors: list[dict[str, Any]] = []
        if has_api_errors:
            err_rows = self._conn.execute(
                """
                SELECT error_message, COUNT(*) AS cnt, MAX(created_at) AS last_seen
                FROM api_errors
                GROUP BY error_message
                ORDER BY cnt DESC, last_seen DESC
                LIMIT 10
                """
            ).fetchall()
            top_api_errors = [
                {"error": str(r["error_message"]), "count": int(r["cnt"]), "last_seen": str(r["last_seen"])}
                for r in err_rows
            ]
            recent_rows = self._conn.execute(
                """
                SELECT created_at, batch_key, model, error_message
                FROM api_errors
                ORDER BY id DESC
                LIMIT 5
                """
            ).fetchall()
            recent_api_errors = [dict(r) for r in recent_rows]

        rejection_counts: Counter[str] = Counter()
        rejection_samples: dict[str, str] = {}
        has_quarantine = (
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'quarantine'"
            ).fetchone()
            is not None
        )
        if has_quarantine:
            for q_row in self._conn.execute("SELECT payload FROM quarantine"):
                try:
                    rec = json.loads(q_row["payload"])
                except (ValueError, TypeError):
                    continue
                for err in rec.get("errors") or []:
                    err_str = str(err)
                    code = err_str.split(":", 1)[0]
                    rejection_counts[code] += 1
                    if code not in rejection_samples:
                        rejection_samples[code] = err_str[:120]

        top_rejection_errors = [
            {"error": code, "count": cnt, "sample": rejection_samples.get(code, code)}
            for code, cnt in rejection_counts.most_common(10)
        ]

        return {
            "total_rows": total_rows,
            "total_duration_sec": round(total_sec, 2),
            "total_hours": round(total_sec / 3600.0, 4),
            "total_words": total_words,
            "categories": cat_progress,
            "registers": {
                str(r["register"]): {"rows": int(r["rows"]), "hours": round(float(r["sec"]) / 3600.0, 4)}
                for r in reg_rows
            },
            "tones": {
                str(r["tone"]): {"rows": int(r["rows"]), "hours": round(float(r["sec"]) / 3600.0, 4)}
                for r in tone_rows
            },
            "phoneme_counts": {str(r["phoneme"]): int(r["count"]) for r in phon_rows},
            "api": {
                "calls": int(api_row["calls"]),
                "input_tokens": int(api_row["input_tokens"]),
                "output_tokens": int(api_row["output_tokens"]),
                "thought_tokens": int(api_row["thought_tokens"]),
                "cost_usd": round(float(api_row["cost_usd"]), 4),
                "accepted_count": int(api_row["accepted_count"]),
                "rejected_count": int(api_row["rejected_count"]),
                "duplicate_count": int(api_row["duplicate_count"]),
                "pass_rate": pass_rate,
            },
            "top_api_errors": top_api_errors,
            "recent_api_errors": recent_api_errors,
            "top_rejection_errors": top_rejection_errors,
        }
