"""The `local` backend: runs the same bundle on this machine, detached.

It is the reference adapter. It serves a student's own GPU and it lets the whole
CLI be tested with no account. Files live under $GPU_RICH_HOME/local/<run_id>/.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator, Mapping

from .. import store
from ..models import AuthState, Bundle, JobSpec, Offer, Quota, RemoteRef, RunState, RunStatus
from .base import MARK_DONE, BackendError


class LocalBackend:
    name = "local"

    def _dir(self, run_id: str) -> Path:
        return store.home() / "local" / run_id

    def doctor(self) -> AuthState:
        uv = shutil.which("uv")
        return AuthState(ok=True, account=None, detail="uv found" if uv else "uv not found: dependencies cannot be installed")

    def offers(self) -> list[Offer]:
        gpu, vram = "none", None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                name, mem = out.stdout.strip().splitlines()[0].rsplit(",", 1)
                gpu, vram = name.strip(), round(int(mem) / 1024, 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return [Offer(backend="local", gpu=gpu, gpu_count=0 if gpu == "none" else 1, vram_gb=vram, free=True,
                      note="This machine")]

    def quota(self) -> Quota | None:
        return None

    def submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None) -> RemoteRef:
        from ..bundle import extract_bundle

        d = self._dir(run_id)
        if d.exists():
            raise BackendError(f"Local run folder already exists: {d}", kind="usage")
        bdir, out = d / "bundle", d / "out"
        out.mkdir(parents=True)
        extract_bundle(bundle.path, bdir)
        runner = [str(bdir / "runner.py"), "--bundle-dir", str(bdir), "--out-dir", str(out), "--no-install"]
        if secrets:  # the runner loads this file and deletes it before the job starts
            sfile = d / "secrets.json"
            sfile.touch(mode=0o600)
            sfile.write_text(json.dumps(dict(secrets)))
            runner += ["--secrets-file", str(sfile)]
        extra = list(spec.dependencies) + (["papermill", "ipykernel"] if spec.kind == "notebook" else [])
        uv = shutil.which("uv")
        if extra and uv:
            cmd = [uv, "run", "--no-project", "--quiet"]
            for dep in extra:
                cmd += ["--with", dep]
            cmd += ["python", "-u", *runner]
        elif extra and spec.dependencies:
            raise BackendError("The job has dependencies and `uv` is not installed.", kind="usage",
                               fix="Install uv: https://docs.astral.sh/uv/")
        else:
            cmd = [sys.executable, "-u", *runner]
        log = open(d / "log.txt", "wb")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=str(bdir), start_new_session=True)
        log.close()
        (d / "pid").write_text(str(proc.pid))
        return RemoteRef(backend="local", id=run_id, url=None, extra={"dir": str(d), "pid": proc.pid})

    def _alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        try:  # a finished child of this process stays a zombie until reaped
            done, _ = os.waitpid(pid, os.WNOHANG)
            return done == 0
        except ChildProcessError:
            return True

    def status(self, ref: RemoteRef) -> RunStatus:
        d = Path(ref.extra["dir"])
        if not d.exists():
            return RunStatus(state=RunState.unknown, message="local run folder not found")
        result = d / "out" / "_gpr" / "result.json"
        cancelled = (d / "cancelled").exists()
        if result.exists():
            data = json.loads(result.read_text())
            code = int(data.get("exit_code", 1))
            if cancelled:
                return RunStatus(state=RunState.cancelled, exit_code=code)
            if code == 0:
                return RunStatus(state=RunState.succeeded, exit_code=0)
            if code == 124 or data.get("timed_out"):
                return RunStatus(state=RunState.timed_out, exit_code=code)
            return RunStatus(state=RunState.failed, exit_code=code, message=data.get("error"))
        if self._alive(int(ref.extra["pid"])):
            return RunStatus(state=RunState.running)
        if cancelled:
            return RunStatus(state=RunState.cancelled)
        return RunStatus(state=RunState.failed, message="the runner stopped without a result")

    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]:
        path = Path(ref.extra["dir"]) / "log.txt"
        if not path.exists():
            return
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            pending = ""
            while True:
                chunk = f.read()
                if chunk:
                    pending += chunk
                    *lines, pending = pending.split("\n")
                    for line in lines:
                        yield line.rstrip("\r")
                        if line.startswith(MARK_DONE):
                            return
                    continue
                if not follow or self.status(ref).state.finished:
                    rest = f.read()
                    if rest:
                        pending += rest
                        continue
                    if pending:
                        yield pending.rstrip("\r")
                    return
                time.sleep(0.3)

    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]:
        d = Path(ref.extra["dir"])
        out = d / "out"
        if not out.exists():
            raise BackendError("This local run has no output folder.", kind="platform")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out, dest, dirs_exist_ok=True)
        if (d / "log.txt").exists():
            (dest / "_gpr").mkdir(exist_ok=True)
            shutil.copyfile(d / "log.txt", dest / "_gpr" / "log.txt")
        return sorted(p for p in dest.rglob("*") if p.is_file())

    def cancel(self, ref: RemoteRef) -> None:
        d = Path(ref.extra["dir"])
        if not d.exists():
            return
        (d / "cancelled").write_text("1")
        pid = int(ref.extra["pid"])
        if not self._alive(pid):
            return
        try:
            os.killpg(pid, signal.SIGTERM)  # the runner forwards it and still writes its result
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.time() + 20
        while time.time() < deadline and self._alive(pid):
            time.sleep(0.2)
        if self._alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
