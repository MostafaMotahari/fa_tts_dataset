"""Publish files on the same filesystem, preserving the previous version on failure."""

import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TextIO


@contextmanager
def atomic_path(destination: Path) -> Iterator[Path]:
    """Sync both the file and the directory entry before reporting success."""
    fd, name = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        with tmp.open("rb") as file:
            os.fsync(file.fileno())
        os.replace(tmp, destination)
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def atomic_text(destination: Path) -> Iterator[TextIO]:
    with atomic_path(destination) as tmp, tmp.open("w", encoding="utf-8") as file:
        yield file


def atomic_bytes(destination: Path, data: bytes) -> None:
    """Atomically write binary bytes and fsync file and parent directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(destination) as tmp:
        tmp.write_bytes(data)


def snapshot(source: sqlite3.Connection, destination: Path) -> None:
    """Include committed WAL data in a verified, standalone SQLite snapshot."""
    if source.in_transaction:
        raise RuntimeError("Cannot back up an open transaction")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(destination) as tmp, closing(sqlite3.connect(tmp)) as copy:
        source.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")
        if copy.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("SQLite backup verification failed")
