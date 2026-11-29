"""The test report of a run whose target was a catalog id.

It holds only what helps the catalog say where a recipe last worked. It never holds paths, user or
account names, log lines, error hints (they can quote paths), environment variables or secrets.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .. import __version__
from ..models import Run

REPORT_SCHEMA = 1
REPORT_DIR = "gpu-rich-reports"
FIELDS = ["schema", "entry_id", "catalog_built_at", "backend", "gpu", "state", "exit_code", "duration_s",
          "error_class", "date", "gpu_rich_version"]


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 1)
    except ValueError:
        return None


def build_report(run: Run, entry_id: str, catalog_built_at: str | None = None) -> dict:
    backend = run.backend.split(":", 1)[0]  # "ssh:lab" -> "ssh": a host alias can name a person or a lab
    return {
        "schema": REPORT_SCHEMA,
        "entry_id": entry_id,
        "catalog_built_at": catalog_built_at,
        "backend": backend,
        "gpu": run.gpu,
        "state": run.state.value,
        "exit_code": run.exit_code,
        "duration_s": _seconds(run.started_at or run.created_at, run.ended_at),
        "error_class": run.error.error_class if run.error else None,
        "date": (run.ended_at or run.created_at)[:10],
        "gpu_rich_version": __version__,
    }


def write_report(report: dict, run_id: str, dest_dir: Path | None = None) -> Path:
    folder = Path(dest_dir or REPORT_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_id}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path
