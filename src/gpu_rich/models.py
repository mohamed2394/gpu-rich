"""Shared data models. Every backend adapter and every command speaks these types.

The JSON form of these models is the stable contract for agents (`--json`) and for
the later Rust rewrite, so field names change only with a schema bump.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MANIFEST_SCHEMA = 1
RESULT_SCHEMA = 1


class RunState(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"
    timed_out = "timed_out"
    unknown = "unknown"

    @property
    def finished(self) -> bool:
        return self in {RunState.succeeded, RunState.failed, RunState.cancelled, RunState.timed_out}


class JobSpec(BaseModel):
    """What the user wants to run. Built by jobspec.py from a file plus flags."""

    source: Path  # local .py or .ipynb file
    kind: Literal["script", "notebook"]
    args: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)  # pip requirement strings
    requires_python: str | None = None
    gpu: str | None = None  # e.g. "T4"; None means any GPU the backend offers
    min_vram_gb: float | None = None
    max_hours: float = 1.0
    outputs: list[str] = Field(default_factory=lambda: ["outputs"])  # paths relative to the source folder
    include: list[str] = Field(default_factory=list)  # extra files or folders to ship, relative to the source folder
    env: dict[str, str] = Field(default_factory=dict)  # non-secret environment variables
    secrets: list[str] = Field(default_factory=list)  # names only; values never live in a JobSpec


class Bundle(BaseModel):
    """A packed job: one .tar.gz that every adapter ships unchanged.

    Layout inside the archive:
        manifest.json   see bundle.py for the schema
        runner.py       the bootstrap, copied from gpu_rich/bootstrap/runner.py
        job/            the source file and the included files
    """

    path: Path
    sha256: str
    size_bytes: int
    manifest: dict[str, Any]


class Offer(BaseModel):
    """One machine shape a backend can give."""

    backend: str
    gpu: str  # "T4", "L4", "none"
    gpu_count: int = 1
    vram_gb: float | None = None  # per GPU
    max_hours: float | None = None
    usd_per_hour: float = 0.0
    free: bool = True
    accelerator_id: str | None = None  # the platform's own name for this shape
    stands_in_for: str | None = None  # the GPU the job named, when this machine is an equal or better one
    note: str | None = None


class Quota(BaseModel):
    unit: Literal["hours", "usd", "compute_units"]
    used: float | None = None
    total: float | None = None
    remaining: float | None = None
    resets_at: str | None = None  # ISO 8601


class AuthState(BaseModel):
    ok: bool
    account: str | None = None
    detail: str = ""
    fix: str | None = None  # one command or one sentence that repairs the problem


class RemoteRef(BaseModel):
    """Everything an adapter needs to find its run again from a new process."""

    backend: str
    id: str
    url: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class RunStatus(BaseModel):
    state: RunState
    exit_code: int | None = None  # exit code of the user's job, when known
    message: str | None = None  # platform message, e.g. a failure reason


class ErrorInfo(BaseModel):
    # out_of_memory | missing_dependency | missing_secret | missing_file | disk_full | timeout |
    # queue_timeout | platform | job_failed | cancelled
    error_class: str
    hint: str


class Run(BaseModel):
    """One row of the local run store, and the JSON an agent reads."""

    run_id: str
    target: str  # what the user typed: a path or a catalog id
    backend: str
    gpu: str | None = None
    state: RunState = RunState.queued
    exit_code: int | None = None
    created_at: str
    updated_at: str
    started_at: str | None = None
    ended_at: str | None = None
    cost_usd: float | None = None
    remote: RemoteRef | None = None
    spec: JobSpec | None = None
    error: ErrorInfo | None = None
    outputs_dir: str | None = None
    cancel_requested: bool = False
    last_lines: list[str] = Field(default_factory=list)
