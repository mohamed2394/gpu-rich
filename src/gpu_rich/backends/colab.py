"""The `colab` backend: Google Colab runtimes through the `colab` CLI (google-colab-cli).

How a run works:
  * `submit` creates one session `gpr-<run_id>` (`colab new --gpu T4`), uploads the bundle
    (and a secrets file) to /content, and runs one short `colab exec` that extracts the
    bundle and starts a detached launcher process. The launcher runs the bootstrap runner
    with its output appended to /content/gpr/<run_id>/log.txt, then acts as a watchdog:
    when the job has ended and nobody looked at the run for `release_after_s` seconds, it
    releases the runtime itself (POST http://$TBE_RUNTIME_ADDR/unassign, the call that
    google.colab.runtime.unassign() makes).
  * `status`, `logs`, `pull` and `cancel` are tiny `colab exec` snippets that read files
    under /content/gpr/<run_id>. Every snippet prints one `GPR_JSON:{...}` line.

CLI facts this file relies on (spike, google-colab-cli 0.8.0):
  * `colab exec` always exits 0, so every snippet reports through its JSON line.
  * `--timeout 0` turns off the CLI's no-output limit; we own the time limit.
  * Without a sign-in the CLI blocks on input(), so stdin is always closed or given.
  * `--env` values and exec code land in a local history file in clear text: secrets go
    in an uploaded file only, never in argv or in exec code.
  * File commands take paths relative to the VM root: `content/x`.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Mapping

from ..models import AuthState, Bundle, JobSpec, Offer, Quota, RemoteRef, RunState, RunStatus
from .base import MARK_DONE, BackendError, state_from_exit_code

INSTALL_FIX = "uv tool install google-colab-cli"
SIGNIN_FIX = "Run `colab sessions` once in your terminal to sign in"
REMOTE_ROOT = "/content/gpr"
T4_UNITS_PER_HOUR = 1.24  # observed in the spike (`colab usage` while one T4 was alive)
USD_PER_UNIT = 0.10  # about $9.99 for 100 compute units
MAX_HOURS = 12.0
NEW_TIMEOUT_S = 240  # the CLI itself gives up after its own retries (see _ENV)
EXEC_TIMEOUT_S = 120
READ_TIMEOUT_S = 50  # one status/logs exec; normal is 3 to 14 s
POLL_S = 3.0
LOG_CHUNK = 256 * 1024
DEFAULT_RELEASE_AFTER_S = 1200  # watchdog: release the runtime 20 min after the job ended, if nobody looked
_ENV = {"COLAB_CLI_ASSIGN_RETRIES": "2", "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"}
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_JSON_TAG = "GPR_JSON:"
_SESSION_LINE = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s*Hardware:")
_EMPTY_SESSIONS = ("No active sessions found on server", "No active sessions")


@dataclass
class _Result:
    rc: int
    out: str
    err: str

    @property
    def text(self) -> str:
        return (self.out + "\n" + self.err).strip()


class _Timeout(BackendError):
    """A `colab` call did not finish within our time limit."""


class _SessionGone(Exception):
    """The Colab session of a run no longer exists."""


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:300]
    return "(no output)"


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else "(no output)"


def _not_found(text: str, name: str) -> bool:
    return f"Session '{name}' not found" in text


# --------------------------------------------------------------------------- remote code
# Everything below runs on the Colab VM (Python 3.13 there; kept 3.8+ compatible).
# Snippets run inside the shared IPython kernel, so each one lives in a function and
# deletes itself. They never block on the job.

LAUNCHER = r'''
import json, os, signal, subprocess, sys, time, urllib.request

cfg = json.load(open(sys.argv[1]))
d = cfg["dir"]


def note(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%S") + " " + msg, flush=True)


def mark(name, text):
    path = os.path.join(d, name)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def mtime(name):
    try:
        return os.path.getmtime(os.path.join(d, name))
    except OSError:
        return 0.0


cmd = [cfg["python"], "-u", cfg["runner"], "--bundle-dir", cfg["bundle"], "--out-dir", cfg["out"]]
if cfg.get("secrets"):
    cmd += ["--secrets-file", cfg["secrets"]]
log = open(cfg["log"], "ab")
proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        cwd=cfg["bundle"], start_new_session=True)
log.close()
mark("runner.pid", str(proc.pid))
note("runner pid=%d" % proc.pid)
hard_stop = time.time() + cfg["max_seconds"] + cfg["hard_extra_s"]
signalled = 0.0
while proc.poll() is None:
    now = time.time()
    if now > hard_stop and not signalled:
        note("hard time limit: SIGTERM to the runner")
        signalled = now
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
    elif signalled and now - signalled > 30:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(1)
rc = proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
exit_file = os.path.join(cfg["out"], "_gpr", "exit_code")
if not os.path.exists(exit_file):  # the runner died without its result files
    os.makedirs(os.path.dirname(exit_file), exist_ok=True)
    with open(exit_file, "w") as f:
        f.write("%d\n" % rc)
    with open(cfg["log"], "ab") as f:
        f.write(("[gpr] error: the runner stopped without a result\n[gpr] exit_code=%d\n[gpr] done\n" % rc).encode())
mark("ended", str(time.time()))
note("runner ended rc=%d" % rc)

grace = float(cfg.get("release_after_s") or 0)
if grace > 0:
    ended = time.time()
    while True:
        last = max(ended, mtime("heartbeat"))
        if time.time() - last >= grace or time.time() - ended >= grace + cfg["heartbeat_cap_s"]:
            break
        time.sleep(max(0.2, min(15.0, grace / 4)))
    note("watchdog: nobody pulled for %ds after the job ended; releasing the runtime" % grace)
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if not addr:
        mark("watchdog", "no TBE_RUNTIME_ADDR")
        note("watchdog: TBE_RUNTIME_ADDR is not set; cannot release")
    else:
        try:
            req = urllib.request.Request("http://%s/unassign" % addr, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                mark("watchdog", "unassign %d" % resp.status)
                note("watchdog: unassign answered %d" % resp.status)
        except Exception as exc:
            mark("watchdog", "error %s" % exc)
            note("watchdog: unassign failed: %s" % exc)
'''

_SNIPPET_HEAD = r'''
def _gpr_snippet(P):
    import base64, json, os, shutil, signal, subprocess, sys, tarfile, time
    d = P["dir"]
    out = os.path.join(d, "out")
    log = os.path.join(d, "log.txt")
    res = {}

    def read(path):
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            return None

    def live(pid):
        if not (pid and pid.isdigit()):
            return False
        try:
            os.kill(int(pid), 0)
        except OSError:
            return False
        stat = read("/proc/%s/stat" % pid)
        return not (stat and stat.rsplit(")", 1)[-1].split()[0] == "Z")

    def facts():
        alive = live(read(os.path.join(d, "runner.pid")))
        code = read(os.path.join(out, "_gpr", "exit_code"))
        try:
            code = int(code) if code is not None else None
        except ValueError:
            code = None
        # A dead runner without an exit code is not final while the launcher still runs:
        # the launcher writes the exit code within about a second.
        if not alive and code is None and not os.path.exists(os.path.join(d, "ended")):
            alive = live(read(os.path.join(d, "launcher.pid")))
        try:
            size = os.path.getsize(log)
        except OSError:
            size = 0
        return {"alive": alive, "exit_code": code, "log_bytes": size, "watchdog": read(os.path.join(d, "watchdog"))}

    def touch():
        try:
            with open(os.path.join(d, "heartbeat"), "w") as f:
                f.write(str(time.time()))
        except OSError:
            pass

    try:
'''

_SNIPPET_TAIL = r'''
    except Exception as exc:
        res = dict(res, error="%s: %s" % (type(exc).__name__, exc))
    print("GPR_JSON:" + json.dumps(res), flush=True)


_gpr_snippet(__import__("json").loads(__PARAMS__))
del _gpr_snippet
'''

_BODIES = {
    "start": r'''
        bundle = os.path.join(d, "bundle")
        secrets = os.path.join(d, "secrets.json") if P.get("secrets_upload") else None
        try:
            if os.path.exists(os.path.join(d, "launch.json")):
                raise RuntimeError("the remote run folder %s already exists" % d)
            os.makedirs(os.path.join(out, "_gpr"), exist_ok=True)
            if secrets:
                shutil.move(P["secrets_upload"], secrets)
                os.chmod(secrets, 0o600)
            with tarfile.open(P["bundle_upload"], "r:gz") as tar:
                members = tar.getmembers()
                for m in members:
                    parts = m.name.replace("\\", "/").split("/")
                    if m.name.startswith("/") or ".." in parts or not (m.isfile() or m.isdir()):
                        raise RuntimeError("unsafe bundle member %r" % m.name)
                if hasattr(tarfile, "data_filter"):
                    tar.extractall(bundle, members=members, filter="data")
                else:
                    tar.extractall(bundle, members=members)
            os.remove(P["bundle_upload"])
            with open(os.path.join(d, "launch.py"), "w") as f:
                f.write(P["launcher"])
            cfg = {"dir": d, "python": sys.executable, "runner": os.path.join(bundle, "runner.py"),
                   "bundle": bundle, "out": out, "log": log, "secrets": secrets,
                   "max_seconds": P["max_seconds"], "hard_extra_s": P["hard_extra_s"],
                   "release_after_s": P["release_after_s"], "heartbeat_cap_s": P["heartbeat_cap_s"]}
            with open(os.path.join(d, "launch.json"), "w") as f:
                json.dump(cfg, f)
            open(log, "ab").close()
            lf = open(os.path.join(d, "launcher.txt"), "ab")
            proc = subprocess.Popen([sys.executable, "-u", os.path.join(d, "launch.py"), os.path.join(d, "launch.json")],
                                    stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=d,
                                    start_new_session=True, close_fds=True)
            lf.close()
            with open(os.path.join(d, "launcher.pid"), "w") as f:
                f.write(str(proc.pid))
            for _ in range(100):
                if os.path.exists(os.path.join(d, "runner.pid")) or proc.poll() is not None:
                    break
                time.sleep(0.05)
            res = {"ok": True, "launcher_pid": proc.pid, "runner_pid": read(os.path.join(d, "runner.pid")),
                   "launcher_rc": proc.poll()}
        except Exception:
            for path in (P.get("secrets_upload"), secrets):
                if path and os.path.exists(path) and not os.path.exists(os.path.join(d, "runner.pid")):
                    os.remove(path)
            raise
''',
    "status": r'''
        if not os.path.isdir(d):
            res = {"missing": True}
        else:
            touch()
            res = facts()
''',
    "logs": r'''
        if not os.path.isdir(d):
            res = {"missing": True}
        else:
            touch()
            res = facts()
            data = b""
            try:
                with open(log, "rb") as f:
                    f.seek(P["offset"])
                    data = f.read(P["limit"])
            except OSError:
                pass
            res["data"] = base64.b64encode(data).decode()
            res["next"] = P["offset"] + len(data)
''',
    "pull": r'''
        if not os.path.isdir(d):
            res = {"missing": True}
        else:
            touch()
            res = facts()
            target = os.path.join(d, "pull.tar.gz")
            with tarfile.open(target + ".tmp", "w:gz") as tar:
                if os.path.isdir(out):
                    for name in sorted(os.listdir(out)):
                        tar.add(os.path.join(out, name), arcname=name)
                if os.path.exists(log):
                    tar.add(log, arcname="_gpr/log.txt")
            os.replace(target + ".tmp", target)
            res["bytes"] = os.path.getsize(target)
''',
    "cancel": r'''
        if not os.path.isdir(d):
            res = {"missing": True}
        else:
            before = facts()
            pid = read(os.path.join(d, "runner.pid"))
            if before["alive"] and pid and pid.isdigit():
                try:
                    os.killpg(int(pid), signal.SIGTERM)
                except OSError:
                    pass
                deadline = time.time() + P["wait_s"]
                while time.time() < deadline and facts()["exit_code"] is None:
                    time.sleep(0.25)
            res = facts()
''',
}


def _snippet(kind: str, params: Mapping[str, Any]) -> str:
    return _SNIPPET_HEAD + _BODIES[kind] + _SNIPPET_TAIL.replace("__PARAMS__", repr(json.dumps(dict(params))))


# --------------------------------------------------------------------------- adapter


class ColabBackend:
    name = "colab"

    def __init__(self) -> None:
        self._usage: dict[str, float] | None = None
        self.release_after_s = float(os.environ.get("GPU_RICH_COLAB_RELEASE_AFTER_S", DEFAULT_RELEASE_AFTER_S))
        self.poll_s = POLL_S

    # ---- the one place that runs the CLI

    def _colab(self, args: list[str], input: str | None = None, timeout: float = 60) -> _Result:
        exe = shutil.which("colab") or os.path.expanduser("~/.local/bin/colab")
        env = dict(os.environ, **_ENV)
        try:
            p = subprocess.run(
                [exe, *args],
                input=input if input is not None else "",  # never a TTY: an expired sign-in must not block
                capture_output=True, text=True, timeout=timeout, env=env,
            )
        except FileNotFoundError as e:
            raise BackendError("The `colab` CLI is not installed.", kind="auth", fix=INSTALL_FIX) from e
        except subprocess.TimeoutExpired as e:
            raise _Timeout(f"`colab {args[0]}` did not answer within {int(timeout)} s.", kind="platform") from e
        return _Result(p.returncode, _ANSI.sub("", p.stdout or ""), _ANSI.sub("", p.stderr or ""))

    # ---- text parsing

    def _usage_info(self) -> dict[str, float]:
        if self._usage is None:
            r = self._colab(["usage"], timeout=45)
            if r.rc != 0:
                raise BackendError(f"`colab usage` failed: {_first_line(r.text)}", kind="auth", fix=SIGNIN_FIX)
            m = re.search(r"Current balance:\s*([0-9][0-9,]*(?:\.[0-9]+)?)", r.out)
            if not m:
                raise BackendError(f"Unexpected `colab usage` output: {_first_line(r.text)}", kind="platform")
            info = {"balance": float(m.group(1).replace(",", ""))}
            rate = re.search(r"Usage rate:\s*([0-9.]+)", r.out)
            if rate:
                info["rate"] = float(rate.group(1))
            self._usage = info
        return self._usage

    def _sessions(self) -> dict[str, str]:
        """Session name -> endpoint, from `colab sessions`."""
        r = self._colab(["sessions"], timeout=60)
        found: dict[str, str] = {}
        known = False
        for line in r.out.splitlines():
            line = line.strip()
            m = _SESSION_LINE.match(line)
            if m:
                found[m.group(1)] = m.group(2)
                known = True
            elif any(e in line for e in _EMPTY_SESSIONS) or line.startswith("[colab] Pruned"):
                known = True
        if r.rc != 0 or not known:
            raise BackendError(f"Unexpected `colab sessions` output: {_first_line(r.text)}", kind="platform")
        return found

    def _exec(self, session: str, kind: str, params: Mapping[str, Any], timeout: float = EXEC_TIMEOUT_S,
              attempts: int = 1) -> dict:
        """Run one snippet. Read-only snippets pass attempts > 1: the CLI's websocket
        sometimes connects slowly and then never answers (seen live), and a retry helps."""
        code = _snippet(kind, params)
        for attempt in range(attempts):
            try:
                r = self._colab(["exec", "-s", session, "--timeout", "0"], input=code, timeout=timeout)
                break
            except _Timeout:
                if attempt == attempts - 1:
                    raise
        if _not_found(r.text, session):
            raise _SessionGone(session)
        for line in reversed(r.out.splitlines()):
            if line.startswith(_JSON_TAG):
                try:
                    data = json.loads(line[len(_JSON_TAG):])
                except ValueError:
                    break
                if data.get("error"):
                    raise BackendError(f"Colab {kind} step failed: {data['error']}", kind="platform")
                return data
        # No answer: a vanished session often looks like a traceback here.
        try:
            if session not in self._sessions():
                raise _SessionGone(session)
        except BackendError:
            pass
        raise BackendError(f"Colab {kind} step gave no answer: {_last_line(r.err or r.out)}", kind="platform")

    def _stop(self, session: str) -> None:
        r = self._colab(["stop", "-s", session], timeout=60)
        if r.rc != 0 and not _not_found(r.text, session):
            raise BackendError(f"`colab stop` failed for {session}: {_first_line(r.text)}", kind="platform",
                               fix=f"colab stop -s {session}")

    def _stop_quietly(self, session: str) -> None:
        try:
            self._stop(session)
        except BackendError:
            pass

    @staticmethod
    def _dir(ref: RemoteRef) -> str:
        return ref.extra.get("dir") or f"{REMOTE_ROOT}/{ref.extra.get('run_id', ref.id[4:])}"

    # ---- Backend interface

    def doctor(self) -> AuthState:
        if sys.platform.startswith("win"):
            return AuthState(ok=False, detail="The Colab CLI supports Linux and macOS only.",
                             fix="Use WSL or another backend.")
        if not shutil.which("colab") and not os.path.exists(os.path.expanduser("~/.local/bin/colab")):
            return AuthState(ok=False, detail="The `colab` CLI is not installed.", fix=INSTALL_FIX)
        try:
            r = self._colab(["usage"], timeout=30)
        except BackendError as e:
            return AuthState(ok=False, detail=f"`colab usage` did not answer: {e}", fix=SIGNIN_FIX)
        m = re.search(r"Current balance:\s*([0-9][0-9,]*(?:\.[0-9]+)?)", r.out)
        if r.rc != 0 or not m:
            return AuthState(ok=False, detail=f"Not signed in to Colab: {_first_line(r.text)}", fix=SIGNIN_FIX)
        self._usage = None
        return AuthState(ok=True, detail=f"signed in; balance {m.group(1)} compute units")

    def offers(self) -> list[Offer]:
        balance = self._usage_info()["balance"]
        if balance <= 0:
            return [Offer(backend=self.name, gpu="T4", vram_gb=15.0, max_hours=MAX_HOURS, usd_per_hour=0.0,
                          free=True, accelerator_id="T4",
                          note="free Colab T4 when available; no fixed quota, sessions can be refused")]
        return [Offer(backend=self.name, gpu="T4", vram_gb=15.0, max_hours=MAX_HOURS,
                      usd_per_hour=round(T4_UNITS_PER_HOUR * USD_PER_UNIT, 3), free=False, accelerator_id="T4",
                      note=f"uses your Colab compute units (about {T4_UNITS_PER_HOUR} units/hour; "
                           f"balance {balance:g})")]

    def quota(self) -> Quota | None:
        return Quota(unit="compute_units", remaining=self._usage_info()["balance"])

    def submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None) -> RemoteRef:
        if spec.gpu and spec.gpu.upper() != "T4":
            raise BackendError(f"The colab backend offers T4 only, not {spec.gpu}.", kind="usage")
        if spec.min_vram_gb and spec.min_vram_gb > 15:
            raise BackendError(f"A Colab T4 has 15 GB; the job asks for {spec.min_vram_gb} GB.", kind="usage")
        session = f"gpr-{run_id}"
        rdir = f"{REMOTE_ROOT}/{run_id}"
        try:
            r = self._colab(["new", "-s", session, "--gpu", "T4"], timeout=NEW_TIMEOUT_S)
        except BackendError as e:
            self._stop_quietly(session)
            raise BackendError(f"Colab gave no T4 within {NEW_TIMEOUT_S} s (no capacity?).", kind="quota",
                               fix="Retry later or use another backend.") from e
        if r.rc != 0 or "Session READY" not in r.text:
            self._stop_quietly(session)
            text = r.text
            if "authorization code" in text or "credentials" in text.lower() or "EOFError" in text:
                raise BackendError("The Colab CLI is not signed in.", kind="auth", fix=SIGNIN_FIX)
            if "already exists" in text:
                raise BackendError(f"A Colab session named {session} already exists.", kind="usage")
            raise BackendError(f"Colab refused a T4 session: {_first_line(r.err or r.out)}", kind="quota",
                               fix="Retry later or use another backend.")
        try:
            up = self._colab(["upload", "-s", session, str(bundle.path), f"content/gpr-{run_id}.tar.gz"], timeout=300)
            if up.rc != 0:
                raise BackendError(f"Bundle upload failed: {_first_line(up.text)}", kind="platform")
            params: dict[str, Any] = {
                "dir": rdir, "bundle_upload": f"/content/gpr-{run_id}.tar.gz", "launcher": LAUNCHER,
                "max_seconds": int(bundle.manifest.get("max_seconds") or spec.max_hours * 3600),
                "hard_extra_s": 900, "release_after_s": self.release_after_s, "heartbeat_cap_s": 7200,
            }
            if secrets:
                params["secrets_upload"] = f"/content/gpr-{run_id}.secrets.json"
                self._upload_secrets(session, secrets, params["secrets_upload"][1:])
            started = self._exec(session, "start", params)
            if not started.get("ok"):
                raise BackendError(f"The launcher did not start: {started}", kind="platform")
        except BaseException:
            self._stop_quietly(session)
            raise
        return RemoteRef(backend=self.name, id=session, url=None,
                         extra={"run_id": run_id, "dir": rdir, "log": f"{rdir}/log.txt", "out": f"{rdir}/out",
                                "gpu": "T4", "submitted_at": time.time()})

    def _upload_secrets(self, session: str, secrets: Mapping[str, str], remote: str) -> None:
        fd, path = tempfile.mkstemp(prefix="gpr-secrets-", suffix=".json")  # mode 0600
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(dict(secrets), f)
            r = self._colab(["upload", "-s", session, path, remote], timeout=120)
            if r.rc != 0:
                raise BackendError("Secrets upload failed.", kind="platform")  # no CLI text: it may echo paths only, but be safe
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def status(self, ref: RemoteRef) -> RunStatus:
        try:
            f = self._exec(ref.id, "status", {"dir": self._dir(ref)}, timeout=READ_TIMEOUT_S, attempts=3)
        except _SessionGone:
            return RunStatus(state=RunState.unknown, message="the Colab session no longer exists")
        return self._map(f)

    @staticmethod
    def _map(f: dict) -> RunStatus:
        if f.get("missing"):
            return RunStatus(state=RunState.unknown, message="the run folder is missing on the Colab VM")
        code = f.get("exit_code")
        if code is not None:
            return RunStatus(state=state_from_exit_code(code), exit_code=code)
        if f.get("alive"):
            return RunStatus(state=RunState.running)
        return RunStatus(state=RunState.failed, message="the runner stopped without a result")

    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]:
        offset, pending = 0, b""
        while True:
            try:
                f = self._exec(ref.id, "logs", {"dir": self._dir(ref), "offset": offset, "limit": LOG_CHUNK},
                               timeout=READ_TIMEOUT_S, attempts=3)
            except _SessionGone:
                break
            if f.get("missing"):
                break
            data = base64.b64decode(f.get("data") or "")
            offset = int(f.get("next", offset + len(data)))
            if data:
                pending += data
                *lines, pending = re.split(rb"\r\n|\n", pending)
                for raw in lines:
                    line = raw.decode("utf-8", "replace").rstrip("\r")
                    yield line
                    if follow and line.startswith(MARK_DONE):
                        return
                if offset < int(f.get("log_bytes", 0)):
                    continue  # more to read right away
            finished = f.get("exit_code") is not None and not f.get("alive")
            if not follow or (finished and offset >= int(f.get("log_bytes", 0))):
                break
            time.sleep(self.poll_s)
        if pending:
            yield pending.decode("utf-8", "replace").rstrip("\r")

    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]:
        rdir = self._dir(ref)
        try:
            f = self._exec(ref.id, "pull", {"dir": rdir}, timeout=300, attempts=2)
        except _SessionGone as e:
            raise BackendError("The Colab session of this run is gone; its files are lost.", kind="platform") from e
        if f.get("missing"):
            raise BackendError("The run folder is missing on the Colab VM.", kind="platform")
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="gpr-colab-") as tmp:
            local = Path(tmp) / "pull.tar.gz"
            r = self._colab(["download", "-s", ref.id, f"{rdir.lstrip('/')}/pull.tar.gz", str(local)], timeout=600)
            if r.rc != 0 or not local.exists():
                raise BackendError(f"Download of the outputs failed: {_first_line(r.text)}", kind="platform")
            _safe_extract(local, dest)
        if f.get("exit_code") is not None or not f.get("alive"):
            self._stop(ref.id)  # the run is finished: release the paid runtime
        return sorted(p for p in dest.rglob("*") if p.is_file())

    def cancel(self, ref: RemoteRef) -> None:
        try:
            self._exec(ref.id, "cancel", {"dir": self._dir(ref), "wait_s": 12}, timeout=READ_TIMEOUT_S + 15,
                       attempts=2)
        except (_SessionGone, BackendError):
            pass  # stopping the session below is what matters
        self._stop(ref.id)


def _safe_extract(archive: Path, dest: Path) -> None:
    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            for m in members:
                parts = PurePosixPath(m.name.replace("\\", "/")).parts
                if m.name.startswith(("/", "\\")) or ".." in parts or not (m.isfile() or m.isdir()):
                    raise BackendError(f"Refusing unsafe output archive member '{m.name}'.", kind="platform")
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, members=members, filter="data")
            else:
                tar.extractall(dest, members=members)
    except (tarfile.TarError, EOFError, OSError) as e:
        raise BackendError(f"Cannot unpack the outputs: {e}", kind="platform") from e
