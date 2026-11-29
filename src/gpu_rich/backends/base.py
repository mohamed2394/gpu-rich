"""The adapter interface. One class per platform implements it.

Rules for every adapter:
  * `submit` returns fast and never waits for the job. The job must keep running
    after the local process exits.
  * Every other method must work from a NEW process, given only the RemoteRef.
  * `logs` yields the job's own output lines, without trailing newlines and
    without platform noise. With follow=True it ends when the run ends.
  * `pull` puts the run's files under `dest`:
        dest/_gpr/result.json     written by the bootstrap runner
        dest/_gpr/exit_code
        dest/<declared outputs>   e.g. dest/outputs/...
        dest/_gpr/executed.ipynb  for notebook jobs
        dest/_gpr/log.txt         the full log, when the platform still has it
    After a successful pull of a FINISHED run, the adapter releases every remote
    resource that still costs money or quota (session, VM, app). Pull stays
    repeatable from the local copy the CLI keeps; adapters need not serve a
    second pull after release.
  * `status` reports the JOB result: a platform that says "complete" while the
    job's exit code is 1 is `failed`. The exit code comes from the runner's
    `[gpr] exit_code=N` log line or from `_gpr/result.json` / `_gpr/exit_code`.
    A run the platform no longer knows is `unknown`.
  * `cancel` stops billing and quota use. It is safe to call twice.
  * Adapters raise BackendError with a clear message and an optional fix.
  * Adapters never print. They never log, store or return secret values.
  * Third-party SDKs are imported inside methods, never at module import time,
    so a missing SDK breaks only its own backend. A missing SDK or CLI is a
    BackendError(kind="auth") from `doctor()` with a `fix` that installs it.

The bundle (see models.Bundle and bundle.py) is one .tar.gz:
    manifest.json   {"schema":1,"run_id","kind","entry","args","dependencies",
                     "requires_python","outputs","env","secret_names","max_seconds","created_at"}
    runner.py       the bootstrap; stdlib only; Python 3.8+
    job/            the user's source

Every adapter gets the bundle onto the remote machine, extracts it to some folder
DIR, and starts:

    python -u DIR/runner.py --bundle-dir DIR --out-dir OUT [--secrets-file FILE]

The runner installs the dependencies, runs the job with live output, copies the
declared outputs into OUT, writes OUT/_gpr/result.json and OUT/_gpr/exit_code,
prints the markers below, and exits with the job's exit code
(97 = dependency install failed, 98 = runner error, 124 = time limit, 143/130 = signal).
`--secrets-file` is a JSON object {NAME: value}; the runner loads it into the job's
environment and deletes the file before the job starts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Mapping, Protocol, runtime_checkable

from ..models import AuthState, Bundle, JobSpec, Offer, Quota, RemoteRef, RunStatus

# Lines the bootstrap runner prints. Adapters and the CLI parse these.
MARK = "[gpr]"
MARK_START = "[gpr] start"
MARK_PHASE = "[gpr] phase="  # deps | run | collect
MARK_EXIT = "[gpr] exit_code="
MARK_DONE = "[gpr] done"


class BackendError(Exception):
    """A platform problem the user can act on."""

    def __init__(self, message: str, *, kind: str = "platform", fix: str | None = None):
        super().__init__(message)
        self.kind = kind  # auth | quota | platform | usage
        self.fix = fix


@runtime_checkable
class Backend(Protocol):
    name: str

    def doctor(self) -> AuthState: ...

    def offers(self) -> list[Offer]: ...

    def quota(self) -> Quota | None: ...

    def submit(
        self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None
    ) -> RemoteRef: ...

    def status(self, ref: RemoteRef) -> RunStatus: ...

    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]: ...

    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]: ...

    def cancel(self, ref: RemoteRef) -> None: ...


def parse_exit_code(line: str) -> int | None:
    """Return N from a `[gpr] exit_code=N` line, else None."""
    if MARK_EXIT in line:
        try:
            return int(line.split(MARK_EXIT, 1)[1].strip().split()[0])
        except (ValueError, IndexError):
            return None
    return None


def state_from_exit_code(code: int | None):
    """Map the runner's exit code to a RunState. Shared by all adapters."""
    from ..models import RunState

    if code is None:
        return RunState.unknown
    if code == 0:
        return RunState.succeeded
    if code == 124:
        return RunState.timed_out
    return RunState.failed
