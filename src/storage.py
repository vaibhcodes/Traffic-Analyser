"""Live SQLite event store and crop retention cleanup."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL DEFAULT '',
    track_id INTEGER NOT NULL,
    vehicle_type TEXT NOT NULL,
    status TEXT NOT NULL,
    plate_text TEXT NOT NULL,
    plate_formatted TEXT NOT NULL,
    plate_category TEXT NOT NULL,
    format_type TEXT NOT NULL,
    is_valid_indian INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL,
    reads INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    crop_path TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
"""


class EventStore:
    """Thread-friendly SQLite store (WAL mode) so server.py sees events immediately on track close."""

    def __init__(self, db_path: str | Path = "outputs/events.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(SCHEMA_SQL)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
            if "run_id" not in cols:
                conn.execute("ALTER TABLE events ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def insert_event(self, event: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (
                    run_id, track_id, vehicle_type, status, plate_text, plate_formatted,
                    plate_category, format_type, is_valid_indian, confidence,
                    reads, timestamp_sec, crop_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(event.get("run_id", "")),
                    int(event["track_id"]),
                    str(event["vehicle_type"]),
                    str(event["status"]),
                    str(event["plate_text"]),
                    str(event["plate_formatted"]),
                    str(event["plate_category"]),
                    str(event["format_type"]),
                    1 if event.get("is_valid_indian") else 0,
                    float(event["confidence"]),
                    int(event["reads"]),
                    float(event["timestamp_sec"]),
                    str(event.get("crop_path", "")),
                    time.time(),
                ),
            )
            return int(cur.lastrowid or 0)

    def list_events(self, limit: int = 200, *, run_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if run_id is not None:
                rows = conn.execute(
                    "SELECT * FROM events WHERE run_id = ? ORDER BY id DESC LIMIT ?",
                    (str(run_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in reversed(rows):
            d = dict(r)
            d["is_valid_indian"] = bool(d["is_valid_indian"])
            out.append(d)
        return out

    def purge_old_events(
        self,
        retention_days: float,
        *,
        now: float | None = None,
    ) -> int:
        """Delete SQLite event rows older than `retention_days`. Returns count deleted."""
        if retention_days <= 0:
            raise ValueError("retention_days must be > 0")
        cutoff = (now if now is not None else time.time()) - (retention_days * 86400.0)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM events WHERE created_at < ?", (cutoff,))
            return int(cur.rowcount or 0)


def cleanup_old_crops(
    crops_dir: str | Path,
    retention_days: float,
    *,
    now: float | None = None,
) -> int:
    """Delete image files in `crops_dir` older than `retention_days`. Returns count deleted."""
    if retention_days <= 0:
        raise ValueError("retention_days must be > 0")
    base = Path(crops_dir)
    if not base.exists():
        return 0
    cutoff = (now if now is not None else time.time()) - (retention_days * 86400.0)
    deleted = 0
    for p in base.iterdir():
        if (
            p.is_file()
            and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tmp", ".part")
            and p.stat().st_mtime < cutoff
        ):
            os.remove(p)
            deleted += 1
    return deleted
