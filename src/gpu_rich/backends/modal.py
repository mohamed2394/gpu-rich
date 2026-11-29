"""The `modal` backend: one Modal Sandbox per run, inside its own app, outputs on a Volume.

Pattern from the phase 0 spike (spikes/modal/findings.json):
  * submit uploads the bundle to the shared Volume `gpu-rich-runs` under runs/<run_id>/,
    looks up (creates) the app `gpr-<run_id>` and starts one Sandbox. The sandbox id
    (`sb-...`) is the RemoteRef id. One app per run gives a per-run cost in
    `modal billing report`, and stopping the app releases everything the run holds.
  * The sandbox command is a small bash launcher: it extracts the bundle to /tmp/gpr,
    runs the bootstrap runner with --out-dir /vol/runs/<run_id>/out, and tees the output
    to out/_gpr/log.txt, so the log survives Modal's 1-day log retention until `pull`.
  * The runner's `_gpr/exit_code` on the Volume is the durable result. The sandbox exit
    code (124 = timeout, 137 = terminated) is the fallback.

This module is named `modal.py` inside the `gpu_rich.backends` package. The SDK is
imported inside methods with `importlib.import_module("modal")`, which always resolves
to the top-level `modal` SDK, never to this file.
"""
from __future__ import annotations

import json
import re
import shlex
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Mapping

from ..models import AuthState, Bundle, JobSpec, Offer, Quota, RemoteRef, RunState, RunStatus
from .base import MARK_DONE, BackendError, state_from_exit_code

VOLUME = "gpu-rich-runs"
APP_PREFIX = "gpr-"
MOUNT = "/vol"
WORK = "/tmp/gpr"
DEFAULT_GPU = "T4"
DEFAULT_PYTHON = "3.12"
PYTHONS = ("3.10", "3.11", "3.12", "3.13")
MAX_SECONDS = 24 * 3600
INSTALL_FIX = "uv tool install 'gpu-rich[modal]'   (or: pip install modal)"
TOKEN_FIX = "modal token new"
KILLED = "killed (cancelled, preempted or out of memory)"

# Prices from Modal's billing rates for this account (`modal billing rates --json`,
# the same numbers as https://modal.com/pricing), read 2026-11-29. GPU part only:
# a sandbox also bills CPU (0.1419 $/core-h) and memory (0.024 $/GiB-h).
_OFFERS = (
    ("T4", 16.0, 0.59),
    ("L4", 24.0, 0.80),
    ("A10G", 24.0, 1.10),
    ("A100-40GB", 40.0, 2.10),
)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _Missing(Exception):
    """The sandbox id is not known to Modal (any more)."""


def _python_version(requires: str | None) -> str:
    """Pick a Python for the image from a simple `requires-python` string."""
    if not requires:
        return DEFAULT_PYTHON
    lower, upper, exact = None, None, None
    for part in requires.replace(" ", "").split(","):
        m = re.match(r"^(==|~=|>=|>|<=|<|)(\d+)\.(\d+)", part)
        if not m:
            continue
        op, ver = m.group(1), (int(m.group(2)), int(m.group(3)))
        if op in ("==", "~=", ""):
            exact = ver
        elif op in (">=", ">"):
            lower = (ver[0], ver[1] + (1 if op == ">" else 0))
        elif op == "<=":
            upper = ver
        elif op == "<":
            upper = (ver[0], ver[1] - 1)
    if exact:
        pick = exact
    else:
        pick = tuple(int(x) for x in DEFAULT_PYTHON.split("."))
        if lower and lower > pick:
            pick = lower
        if upper and upper < pick:
            pick = upper
    text = f"{pick[0]}.{pick[1]}"
    if text not in PYTHONS:
        raise BackendError(
            f"Modal images support Python {', '.join(PYTHONS)}; the job asks for '{requires}'.", kind="usage"
        )
    return text


class ModalBackend:
    name = "modal"
    _poll_interval = 2.0  # seconds between log polls with follow=True
    _tail_polls = 3  # extra log polls after the end: the log store lags the exit status

    # ---- SDK access. Every call to Modal goes through one of these small methods. ----

    def _sdk(self):
        import importlib

        try:
            sdk = importlib.import_module("modal")
        except ImportError as exc:
            raise BackendError("The Modal SDK is not installed.", kind="auth", fix=INSTALL_FIX) from exc
        if not hasattr(sdk, "Sandbox"):  # something else named `modal` is on the path
            raise BackendError(f"'modal' at {getattr(sdk, '__file__', '?')} is not the Modal SDK.", kind="auth",
                               fix=INSTALL_FIX)
        return sdk

    def _is_not_found(self, exc: Exception) -> bool:
        if isinstance(exc, FileNotFoundError) or "No such file or directory" in str(exc):
            return True  # Volume.remove_file of a missing path raises InvalidError with this text
        try:
            from modal.exception import NotFoundError  # noqa: PLC0415  (the SDK, see the module docstring)
        except ImportError:
            return False
        return isinstance(exc, NotFoundError)

    def _hello(self) -> str | None:
        """One cheap RPC to check the token. Returns the workspace name when it is cheap to get."""
        sdk = self._sdk()
        client = sdk.Client.from_env()
        client.hello()
        try:
            ws = sdk.Workspace.from_context(client=client)
            ws.hydrate()
            return ws.name
        except Exception:  # the workspace name is a nice-to-have
            return None

    def _credits_used(self) -> float | None:
        """Plan credits used this month. No Modal API gives the remaining credits."""
        sdk = self._sdk()
        summary = sdk.Workspace.from_context().billing.summary()
        # Keys are display names that Modal may change ("Credits" in 1.6.4; the CLI JSON says "credits").
        credits = [v for k, v in (summary.adjustments or {}).items() if str(k).strip().lower() == "credits"]
        return abs(float(credits[0])) if credits else None

    def _volume(self):
        return self._sdk().Volume.from_name(VOLUME, create_if_missing=True)

    def _vol_upload(self, local: Path, remote: str) -> None:
        with self._volume().batch_upload(force=True) as batch:
            batch.put_file(str(local), "/" + remote)

    def _vol_write(self, remote: str, data: bytes) -> None:
        import io

        with self._volume().batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(data), "/" + remote)

    def _vol_list(self, path: str) -> list[str]:
        """Files (not folders) under `path`, as paths relative to `path`. Empty when missing."""
        from modal.types import FileEntryType  # noqa: PLC0415

        try:
            entries = self._volume().listdir(path, recursive=True)
        except Exception as exc:
            if self._is_not_found(exc):
                return []
            raise
        prefix = path.strip("/") + "/"
        out = []
        for e in entries:
            if e.type != FileEntryType.FILE:
                continue
            p = e.path.lstrip("/")
            out.append(p[len(prefix):] if p.startswith(prefix) else p)
        return sorted(out)

    def _vol_read(self, path: str) -> bytes | None:
        try:
            return b"".join(self._volume().read_file(path))
        except Exception as exc:
            if self._is_not_found(exc):
                return None
            raise

    def _vol_remove(self, path: str) -> None:
        try:
            self._volume().remove_file(path, recursive=True)
        except Exception as exc:
            if not self._is_not_found(exc):
                raise

    def _make_secret(self, values: Mapping[str, str]):
        """An anonymous secret owned by the app: no name, gone with the app."""
        return self._sdk().Secret.from_dict(dict(values))

    def _create_sandbox(self, app_name: str, command: list[str], python: str, packages: list[str],
                        gpu: str | None, timeout: int, secrets: list, tags: dict[str, str]) -> tuple[str, str]:
        """Start the sandbox. Returns (sandbox id, app id)."""
        sdk = self._sdk()
        app = sdk.App.lookup(app_name, create_if_missing=True)
        image = sdk.Image.debian_slim(python_version=python).pip_install(*packages)
        sb = sdk.Sandbox.create(
            *command, app=app, image=image, gpu=gpu, timeout=timeout,
            volumes={MOUNT: self._volume()}, secrets=secrets, tags=tags,
        )
        return sb.object_id, app.app_id

    def _poll(self, sb_id: str) -> int | None:
        """None while queued or running, else the sandbox exit code. Raises _Missing."""
        try:
            return self._sdk().Sandbox.from_id(sb_id).poll()
        except Exception as exc:
            if self._is_not_found(exc):
                raise _Missing(sb_id) from exc
            raise

    def _terminate(self, sb_id: str) -> None:
        try:
            self._sdk().Sandbox.from_id(sb_id).terminate()
        except Exception as exc:
            if not self._is_not_found(exc):
                raise

    def _log_entries(self, sb_id: str, since: datetime) -> list[tuple[datetime, str, str]]:
        """(timestamp, source, message) for the sandbox entrypoint. Raises _Missing."""
        try:
            sb = self._sdk().Sandbox.from_id(sb_id)
            return [(e.timestamp, str(e.source), e.message) for e in sb.logs.fetch(since=since)]
        except Exception as exc:
            if self._is_not_found(exc):
                raise _Missing(sb_id) from exc
            raise

    def _app_stop(self, app: str) -> None:
        """Stop an app by id (ap-...) or name. A missing or stopped app is fine."""
        try:
            self._sdk().App.lookup(app).stop()
        except Exception as exc:
            if not self._is_not_found(exc):
                raise

    # ---- The adapter. ----

    def doctor(self) -> AuthState:
        self._sdk()  # a missing SDK raises BackendError(kind="auth") with an install fix
        try:
            account = self._hello()
        except Exception as exc:
            return AuthState(ok=False, detail=f"Modal sign-in failed: {type(exc).__name__}: {exc}"[:300],
                             fix=TOKEN_FIX)
        return AuthState(ok=True, account=account,
                         detail=f"Signed in to Modal{' workspace ' + account if account else ''}.")

    def offers(self) -> list[Offer]:
        return [
            Offer(backend="modal", gpu=gpu, gpu_count=1, vram_gb=vram, max_hours=24, usd_per_hour=price,
                  free=False, accelerator_id=gpu, note="billed to your Modal credits")
            for gpu, vram, price in _OFFERS
        ]

    def quota(self) -> Quota | None:
        try:
            used = self._credits_used()
        except Exception:
            return None
        return Quota(unit="usd", used=used, remaining=None)

    def _pick_gpu(self, spec: JobSpec) -> str | None:
        offers = self.offers()
        if spec.gpu is None:
            if spec.min_vram_gb:
                fit = [o for o in offers if (o.vram_gb or 0) >= spec.min_vram_gb]
                if not fit:
                    raise BackendError(f"Modal offers no GPU with {spec.min_vram_gb:g} GB.", kind="usage")
                return min(fit, key=lambda o: o.usd_per_hour).gpu
            return DEFAULT_GPU
        if spec.gpu.lower() == "none":
            return None
        for o in offers:
            if o.gpu.lower() == spec.gpu.lower():
                return o.gpu
        raise BackendError(
            f"GPU '{spec.gpu}' is not offered by the modal backend. Use one of: "
            f"{', '.join(o.gpu for o in offers)}, or none.", kind="usage")

    def _launcher(self, run_id: str, secret_names: list[str]) -> str:
        run = f"{MOUNT}/runs/{run_id}"
        out = f"{run}/out"
        runner = f"python -u {WORK}/runner.py --bundle-dir {WORK} --out-dir {shlex.quote(out)}"
        secrets = ""
        if secret_names:
            # The secret values reach the sandbox only as env vars (Secret.from_dict). The runner
            # passes its environment to the job, so this file is not needed to deliver them; it is
            # written from the env so the runner also masks the values in the log. The runner
            # deletes it before the job starts. Only the NAMES appear in this command.
            sfile = "/tmp/gpr_secrets.json"
            secrets = (
                "(umask 077; python -c 'import json,os,sys; json.dump({k: os.environ[k] for k in sys.argv[2:] "
                "if k in os.environ}, open(sys.argv[1], \"w\"))' " + sfile + " " + " ".join(secret_names) + ")\n  "
            )
            runner += f" --secrets-file {sfile}"
        return (
            "set -o pipefail\n"
            f"OUT={shlex.quote(out)}\n"
            f'mkdir -p {WORK} "$OUT/_gpr"\n'
            "{\n"
            f"  tar -xzf {shlex.quote(run + '/bundle.tar.gz')} -C {WORK} || "
            '{ echo "[gpr] error: cannot extract the bundle"; echo "[gpr] exit_code=98"; echo "[gpr] done"; exit 98; }\n'
            f"  {secrets}exec {runner}\n"
            '} 2>&1 | tee -a "$OUT/_gpr/log.txt"\n'
            "rc=$?\n"
            '[ -f "$OUT/_gpr/exit_code" ] || echo "$rc" > "$OUT/_gpr/exit_code"\n'
            "exit $rc\n"
        )

    def submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None) -> RemoteRef:
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", run_id):
            raise BackendError(f"Run id '{run_id}' has characters Modal app names do not allow.", kind="usage")
        gpu = self._pick_gpu(spec)
        python = _python_version(spec.requires_python)
        secrets = dict(secrets or {})
        bad = [n for n in secrets if not _NAME_RE.match(n)]
        if bad:
            raise BackendError(f"Secret names must be environment variable names: {', '.join(bad)}", kind="usage")
        seconds = int(spec.max_hours * 3600)
        timeout = min(MAX_SECONDS, seconds + max(60, min(600, seconds // 10)))
        packages = ["uv"] + (["papermill", "ipykernel"] if spec.kind == "notebook" else [])
        app_name = f"{APP_PREFIX}{run_id}"[:64]
        run_dir = f"runs/{run_id}"
        command = ["bash", "-c", self._launcher(run_id, sorted(secrets))]
        try:
            # The bundle goes on the Volume, not into an image layer: the image stays cached.
            self._vol_upload(bundle.path, f"{run_dir}/bundle.tar.gz")
            secret_objs = [self._make_secret(secrets)] if secrets else []
            sb_id, app_id = self._create_sandbox(app_name, command, python, packages, gpu, timeout, secret_objs,
                                                 {"gpr_run_id": run_id})
        except BackendError:
            raise
        except Exception as exc:
            fix = TOKEN_FIX if type(exc).__name__ == "AuthError" else None
            raise BackendError(f"Modal submit failed: {type(exc).__name__}: {exc}"[:500],
                               kind="auth" if fix else "platform", fix=fix) from exc
        return RemoteRef(
            backend="modal", id=sb_id, url=None,
            extra={"app": app_name, "app_id": app_id, "volume": VOLUME, "run_dir": run_dir, "run_id": run_id,
                   "gpu": gpu or "none", "created_at": datetime.now(timezone.utc).isoformat()},
        )

    def _run_dir(self, ref: RemoteRef) -> str:
        return ref.extra.get("run_dir") or f"runs/{ref.extra.get('run_id', '')}"

    def status(self, ref: RemoteRef) -> RunStatus:
        run_dir = self._run_dir(ref)
        try:
            sb_code: int | None = self._poll(ref.id)
            missing = False
        except _Missing:
            sb_code, missing = None, True
        if not missing and sb_code is None:
            # The Volume listing is small and cheap; the log check covers the commit lag at the start.
            started = bool(self._vol_list(f"{run_dir}/out/_gpr")) or self._has_job_logs(ref)
            return RunStatus(state=RunState.running if started else RunState.queued)

        raw_code = self._vol_read(f"{run_dir}/out/_gpr/exit_code")
        runner_code = None
        if raw_code is not None:
            try:
                runner_code = int(raw_code.decode().strip())
            except ValueError:
                runner_code = None
        raw_result = self._vol_read(f"{run_dir}/out/_gpr/result.json")
        result: dict[str, Any] = {}
        if raw_result is not None:
            try:
                result = json.loads(raw_result.decode())
            except ValueError:
                result = {}
        cancelled = self._vol_read(f"{run_dir}/cancelled") is not None
        if cancelled:
            return RunStatus(state=RunState.cancelled, exit_code=runner_code, message="cancelled")
        if missing and runner_code is None:
            return RunStatus(state=RunState.unknown, message="Modal does not know this sandbox and the Volume has no result")
        code = runner_code if runner_code is not None else sb_code
        if code == 137 and raw_result is None:
            return RunStatus(state=RunState.failed, exit_code=137, message=KILLED)
        state = state_from_exit_code(code)
        message = result.get("error") or (None if state == RunState.succeeded else f"exit code {code}")
        return RunStatus(state=state, exit_code=code, message=message)

    def _has_job_logs(self, ref: RemoteRef) -> bool:
        """True once the launcher has printed anything: the container has started."""
        try:
            entries = self._log_entries(ref.id, self._since(ref))
        except _Missing:
            return False
        return any(not str(src).lower().endswith("system") and msg.strip() for _, src, msg in entries)

    def _since(self, ref: RemoteRef) -> datetime:
        try:
            created = datetime.fromisoformat(ref.extra["created_at"])
        except (KeyError, ValueError, TypeError):
            created = datetime.now(timezone.utc) - timedelta(days=1)
        return created - timedelta(minutes=1)

    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]:
        cursor = self._since(ref)
        seen: set = set()  # entries already used at the cursor timestamp
        pending = ""
        tail = 0
        got_any = False
        while True:
            try:
                entries = self._log_entries(ref.id, cursor)
                missing = False
            except _Missing:
                entries, missing = [], True
            chunks = []
            for ts, source, msg in sorted(entries, key=lambda e: e[0]):
                if source.lower().endswith("system"):  # platform noise, not the job's output
                    continue
                key = (ts, source, msg)
                if ts < cursor or (ts == cursor and key in seen):
                    continue
                if ts > cursor:
                    cursor, seen = ts, set()
                seen.add(key)
                chunks.append(msg)
            if not got_any and not chunks and (missing or not follow):
                # Modal has no logs (retention is 1 day on Starter): use the copy on the Volume.
                stored = self._vol_read(f"{self._run_dir(ref)}/out/_gpr/log.txt")
                if stored:
                    chunks.append(stored.decode("utf-8", errors="replace"))
            got_any = got_any or bool(chunks)
            *lines, pending = (pending + "".join(chunks)).split("\n")
            for line in lines:
                yield line.rstrip("\r")
                if line.startswith(MARK_DONE):
                    return
            if not follow:
                break
            if missing:
                break
            try:
                ended = self._poll(ref.id) is not None
            except _Missing:
                ended = True
            if ended:
                tail += 1
                if tail > self._tail_polls:
                    break
            time.sleep(self._poll_interval)
        if pending.strip("\r"):
            yield pending.rstrip("\r")

    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]:
        run_dir = self._run_dir(ref)
        files = self._vol_list(f"{run_dir}/out")
        if not files:
            raise BackendError(f"The Modal Volume '{VOLUME}' has no outputs for this run (already pulled?).",
                               kind="platform")
        dest.mkdir(parents=True, exist_ok=True)
        root = dest.resolve()
        for rel in files:
            target = (dest / PurePosixPath(rel)).resolve()
            if root not in target.parents:
                continue  # never write outside dest
            data = self._vol_read(f"{run_dir}/out/{rel}")
            if data is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        log = dest / "_gpr" / "log.txt"
        if not log.exists():
            log.parent.mkdir(parents=True, exist_ok=True)
            text = "\n".join(self.logs(ref, follow=False))
            log.write_text(text + ("\n" if text else ""))
        if self.status(ref).state.finished:
            # Release: the app holds the sandbox and the anonymous secret; the run folder costs storage.
            self._app_stop(ref.extra.get("app_id") or ref.extra["app"])
            self._vol_remove(run_dir)
        return sorted(p for p in dest.rglob("*") if p.is_file())

    def cancel(self, ref: RemoteRef) -> None:
        try:
            running = self._poll(ref.id) is None
        except _Missing:
            running = False
        if running:
            # Exit code 137 is the same for cancel, kill and OOM: leave a durable marker first.
            self._vol_write(f"{self._run_dir(ref)}/cancelled", b"1\n")
            self._terminate(ref.id)
        app = ref.extra.get("app_id") or ref.extra.get("app")
        if app:
            self._app_stop(app)
        # The Volume files stay: partial outputs can still be pulled.
