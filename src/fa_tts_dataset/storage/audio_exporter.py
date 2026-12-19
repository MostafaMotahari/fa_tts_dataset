"""Atomic WAV writer, audio manifest JSONL writer, and quarantine exporter."""

import json
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fa_tts_dataset.schemas import VALID_CATEGORIES, Category
from fa_tts_dataset.storage.durable import atomic_bytes, atomic_text

if TYPE_CHECKING:
    from fa_tts_dataset.storage.audio_db import AudioStateDB


class AudioExporter:
    """Publishes 24 kHz WAV files, audio_manifest.jsonl, shards, and audio_quarantine.jsonl."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.audio_dir = run_dir / "audio"
        self.shards_dir = run_dir / "audio_shards"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = run_dir / "audio_manifest.jsonl"
        self.quarantine_path = run_dir / "audio_quarantine.jsonl"

    def wav_relpath(self, category: Category, row_id: str) -> str:
        return f"audio/{category}/{row_id}.wav"

    def write_wav(self, category: Category, row_id: str, wav_bytes: bytes) -> Path:
        """Atomically publish a single WAV file under audio/<category>/<row_id>.wav."""
        dest = self.run_dir / self.wav_relpath(category, row_id)
        atomic_bytes(dest, wav_bytes)
        return dest

    def rebuild(self, db: "AudioStateDB") -> None:
        """Rebuild audio_manifest.jsonl, audio_shards/*.jsonl, and audio_quarantine.jsonl."""
        with ExitStack() as files:
            manifest = files.enter_context(atomic_text(self.manifest_path))
            quarantine = files.enter_context(atomic_text(self.quarantine_path))
            shards = {
                cat: files.enter_context(atomic_text(self.shards_dir / f"{cat}.jsonl"))
                for cat in VALID_CATEGORIES
            }
            for category, payload in db.completed_payloads():
                manifest.write(payload + "\n")
                if category in shards:
                    shards[category].write(payload + "\n")
            for payload in db.quarantine_payloads():
                quarantine.write(payload + "\n")

    def append_completed(self, category: Category, payload_json: str) -> None:
        with self.manifest_path.open("a", encoding="utf-8") as f_all:
            f_all.write(payload_json + "\n")
            f_all.flush()
        shard = self.shards_dir / f"{category}.jsonl"
        with shard.open("a", encoding="utf-8") as f_cat:
            f_cat.write(payload_json + "\n")
            f_cat.flush()

    def append_quarantine(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self.quarantine_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


def write_audio_stats_report(run_dir: Path, stats: dict[str, Any]) -> Path:
    """Persist summary audio synthesis statistics to audio_stats.json."""
    stats_path = run_dir / "audio_stats.json"
    with atomic_text(stats_path) as file:
        json.dump(stats, file, ensure_ascii=False, indent=2)
    return stats_path
