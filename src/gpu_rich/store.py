"""Local run store: one SQLite file under $GPU_RICH_HOME (default ~/.gpu-rich)."""
from __future__ import annotations

import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .models import Run


class StoreError(LookupError):
    pass


def home() -> Path:
    p = Path(os.environ.get("GPU_RICH_HOME") or Path.home() / ".gpu-rich")
    p.mkdir(parents=True, exist_ok=True)
    return p


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id() -> str:
    return "r-" + secrets.token_hex(3)


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(home() / "runs.db", timeout=10)
    con.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, data TEXT NOT NULL)")
    return con


def save(run: Run) -> Run:
    run.updated_at = now()
    with _db() as con:
        con.execute(
            "INSERT INTO runs (run_id, created_at, data) VALUES (?, ?, ?) "
            "ON CONFLICT(run_id) DO UPDATE SET data = excluded.data",
            (run.run_id, run.created_at, run.model_dump_json()),
        )
    return run


def get(run_id: str | None = None) -> Run:
    """Find a run by id, by unique id prefix, or the most recent run when no id is given."""
    with _db() as con:
        if not run_id or run_id == "latest":
            rows = con.execute("SELECT data FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchall()
            if not rows:
                raise StoreError("No runs yet. Start one with `gpu-rich run FILE`.")
        else:
            rows = con.execute("SELECT data FROM runs WHERE run_id = ?", (run_id,)).fetchall()
            if not rows:
                rows = con.execute("SELECT data FROM runs WHERE run_id LIKE ?", (run_id + "%",)).fetchall()
            if not rows:
                raise StoreError(f"No run with id '{run_id}'. List runs with `gpu-rich status`.")
            if len(rows) > 1:
                raise StoreError(f"The id '{run_id}' matches {len(rows)} runs. Give more characters.")
    return Run.model_validate_json(rows[0][0])


def recent(limit: int = 20) -> list[Run]:
    with _db() as con:
        rows = con.execute("SELECT data FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
    return [Run.model_validate_json(r[0]) for r in rows]
