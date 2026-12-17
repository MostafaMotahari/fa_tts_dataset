"""Atomic JSONL sharded writer, quarantine logger, and stratified dataset exporter."""

import json
import random
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fa_tts_dataset.schemas import VALID_CATEGORIES, DatasetRow, ValidationResult
from fa_tts_dataset.storage.durable import atomic_text

if TYPE_CHECKING:
    from fa_tts_dataset.storage.state_db import StateDB


def quarantine_record(res: ValidationResult, reason_override: str | None = None) -> dict[str, Any]:
    return {
        "errors": [reason_override] if reason_override else res.errors,
        "warnings": res.warnings,
        "payload": res.raw_payload,
    }


class DatasetExporter:
    """Writes accepted DatasetRow lines to sharded JSONL files and rejected rows to quarantine."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.shards_dir = run_dir / "shards"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_path = run_dir / "dataset.jsonl"
        self.quarantine_path = run_dir / "quarantine.jsonl"

    def rebuild(self, db: "StateDB") -> None:
        """Stream a consistent set of projections while the run writer lock is held."""
        with ExitStack() as files:
            merged = files.enter_context(atomic_text(self.dataset_path))
            quarantine = files.enter_context(atomic_text(self.quarantine_path))
            shards = {
                cat: files.enter_context(atomic_text(self.shards_dir / f"{cat}.jsonl"))
                for cat in VALID_CATEGORIES
            }
            for category, payload in db.accepted_payloads():
                merged.write(payload + "\n")
                shards[category].write(payload + "\n")
            for payload in db.quarantine_payloads():
                quarantine.write(payload + "\n")

    def append_accepted(self, rows: list[DatasetRow]) -> None:
        if not rows:
            return
        by_cat: dict[str, list[str]] = defaultdict(list)
        all_lines: list[str] = []
        for row in rows:
            line = row.model_dump_json()
            by_cat[row.category].append(line)
            all_lines.append(line)

        with self.dataset_path.open("a", encoding="utf-8") as f_all:
            f_all.write("\n".join(all_lines) + "\n")
            f_all.flush()

        for cat, lines in by_cat.items():
            shard = self.shards_dir / f"{cat}.jsonl"
            with shard.open("a", encoding="utf-8") as f_cat:
                f_cat.write("\n".join(lines) + "\n")
                f_cat.flush()

    def append_quarantine(
        self,
        rejected: list[ValidationResult],
        *,
        reason_override: str | None = None,
    ) -> None:
        if not rejected:
            return
        lines: list[str] = []
        for res in rejected:
            record = quarantine_record(res, reason_override)
            lines.append(json.dumps(record, ensure_ascii=False))
        with self.quarantine_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
            f.flush()

    def export_stratified_splits(
        self,
        *,
        train_ratio: float = 0.98,
        val_ratio: float = 0.01,
        test_ratio: float = 0.01,
        seed: int = 42,
        output_subdir: str = "exports",
    ) -> dict[str, Any]:
        """Split dataset.jsonl into stratified train/val/test JSONL files."""
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.dataset_path}")

        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        with self.dataset_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                buckets[(obj["category"], obj["register"])].append(obj)

        rng = random.Random(seed)
        splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

        for _key, items in sorted(buckets.items()):
            rng.shuffle(items)
            n = len(items)
            n_val = round(n * val_ratio) if n >= 10 else 0
            n_test = round(n * test_ratio) if n >= 10 else 0
            if n_val + n_test >= n and n > 1:
                n_val = min(1, n - 1)
                n_test = 0
            splits["val"].extend(items[:n_val])
            splits["test"].extend(items[n_val : n_val + n_test])
            splits["train"].extend(items[n_val + n_test :])

        out_dir = self.run_dir / output_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {}

        for split_name, items in splits.items():
            rng.shuffle(items)
            split_path = out_dir / f"{split_name}.jsonl"
            with atomic_text(split_path) as f:
                for obj in items:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            total_sec = sum(float(obj.get("duration_sec", 0.0)) for obj in items)
            manifest[split_name] = {
                "path": str(split_path),
                "rows": len(items),
                "hours": round(total_sec / 3600.0, 4),
            }

        manifest_path = out_dir / "manifest.json"
        with atomic_text(manifest_path) as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
        return manifest


def write_stats_report(run_dir: Path, stats: dict[str, Any]) -> Path:
    """Persist summary statistics as stats.json inside run_dir."""
    stats_path = run_dir / "stats.json"
    with atomic_text(stats_path) as file:
        json.dump(stats, file, ensure_ascii=False, indent=2)
    return stats_path
