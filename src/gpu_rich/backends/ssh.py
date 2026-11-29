"""The `ssh:<host>` backend: runs the bundle on any machine you can reach with `ssh`.

The host comes from $GPU_RICH_HOME/config.toml, table `[ssh.hosts.<name>]` (see config.py).

How a run works:
  * Files on the host live under `<workdir>/runs/<run_id>/` (workdir default `~/.gpu-rich`):
        bundle/        the extracted bundle
        out/           the runner's --out-dir (out/_gpr/result.json, out/_gpr/exit_code, outputs)
        log.txt        stdout and stderr of the runner
        pid            pid of the runner; it leads its own session, so pid == process group id
        cancelled      marker written by `cancel()`
        pulled         marker written by `pull()` after a finished run
  * Every remote command is one POSIX `sh` script fed to `ssh <host> sh -s` on stdin.
    So the user's login shell (bash, zsh, fish, ...) does not matter, and no script text
    ever shows up in a process list on either side.
  * Files move with `scp`, always to or from a plain name in the remote home folder
    (`.gpr-up-<hex>/...`, `.gpr-dl-<hex>.tgz`). The scripts then move them with `mv`.
    So scp never sees a path with spaces or quotes, and it does not matter whether the
    local scp speaks the legacy protocol or SFTP.
  * Every path and argument in a script is quoted with shlex.quote. A leading `~/` becomes
    "$HOME"/... so the home folder still expands.
  * The remote python extracts and packs archives (not `tar`, whose flags differ between
    GNU, BSD and busybox), and it refuses absolute paths, `..` and links.

Transport: `_exec`, `_put` and `_get` are the only methods that touch the network.
Tests subclass the adapter and replace them with a local transport that runs the same
scripts with `sh -c` in a temporary "remote home".
"""
from __future__ import annotations

import json
import os
import re
import secrets as _secrets
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Mapping

from ..models import AuthState, Bundle, JobSpec, Offer, Quota, RemoteRef, RunState, RunStatus
from .base import MARK_DONE, BackendError, state_from_exit_code

SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new")
DEFAULT_WORKDIR = "~/.gpu-rich"
DEFAULT_PYTHON = "python3"

# Python code run by the REMOTE interpreter. Python 3.6+ compatible, stdlib only.
_EXTRACT_PY = r"""
import os, sys, tarfile
src, dest = sys.argv[1], sys.argv[2]
with tarfile.open(src, "r:gz") as t:
    ms = t.getmembers()
    for m in ms:
        n = m.name
        if n.startswith("/") or "\\" in n or ".." in n.split("/") or not (m.isfile() or m.isdir()):
            sys.stderr.write("unsafe bundle member: %r\n" % n)
            sys.exit(3)
    os.makedirs(dest)
    if hasattr(tarfile, "data_filter"):
        t.extractall(dest, members=ms, filter="data")
    else:
        t.extractall(dest, members=ms)
"""

_PACK_PY = r"""
import os, sys, tarfile
d, dst = sys.argv[1], sys.argv[2]
out = os.path.join(d, "out")
def keep(ti):
    return ti if (ti.isfile() or ti.isdir()) else None
with tarfile.open(dst, "w:gz") as t:
    if os.path.isdir(out):
        for e in sorted(os.listdir(out)):
            t.add(os.path.join(out, e), arcname=e, filter=keep)
    log = os.path.join(d, "log.txt")
    if os.path.isfile(log):
        t.add(log, arcname="_gpr/log.txt")
"""

# Starts "$@" in a new session (pid == pgid) when `setsid` is missing (macOS, some minimal images).
_SETSID_PY = "import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])"

# Prints one line: `gpr-status <exit|alive|dead|missing> <code|-> <cancelled 0|1>`. Needs $d.
_STATUS_SH = r"""
if [ ! -d "$d" ]; then echo "gpr-status missing - 0"
else
  c=0; [ -f "$d/cancelled" ] && c=1
  if [ -f "$d/out/_gpr/exit_code" ]; then
    code=$(tr -dc '0-9-' < "$d/out/_gpr/exit_code")
    echo "gpr-status exit ${code:--} $c"
  else
    pid=$(cat "$d/pid" 2>/dev/null)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "gpr-status alive - $c"
    else echo "gpr-status dead - $c"; fi
  fi
fi
"""


def rq(path: str) -> str:
    """Quote a remote path as one shell word; a leading `~` still means the remote home."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        rest = path[2:]
        return '"$HOME"/' + shlex.quote(rest) if rest else '"$HOME"'
    return shlex.quote(path)


def decode(data: bytes) -> str:
    """Bytes to str with no loss, so `len(s.encode('utf-8', 'surrogateescape'))` is the byte count."""
    return data.decode("utf-8", "surrogateescape")


def _clean(line: str) -> str:
    return line.encode("utf-8", "surrogateescape").decode("utf-8", "replace").rstrip("\r")


def detach_sh(words: list[str], log: str) -> str:
    """Shell lines that start `words` (already quoted) detached, in a new session, and set $!."""
    cmd = " ".join(words)
    return (
        "if command -v setsid >/dev/null 2>&1; then\n"
        f"  setsid nohup {cmd} </dev/null >{log} 2>&1 &\n"
        "else\n"
        f'  "$py" -c {shlex.quote(_SETSID_PY)} nohup {cmd} </dev/null >{log} 2>&1 &\n'
        "fi\n"
    )


def safe_extract(archive: Path, dest: Path) -> None:
    """Unpack a .tar.gz from the host into dest. Refuses absolute paths, `..`, links, devices."""
    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            for m in members:
                parts = PurePosixPath(m.name).parts
                if m.name.startswith(("/", "\\")) or "\\" in m.name or ".." in parts or not (m.isfile() or m.isdir()):
                    raise BackendError(f"The host sent an unsafe archive member '{m.name}'.", kind="platform")
            dest.mkdir(parents=True, exist_ok=True)
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, members=members, filter="data")
            else:
                tar.extractall(dest, members=members)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise BackendError(f"Cannot unpack the outputs from the host: {exc}", kind="platform") from exc


def _parse_status(line: str) -> tuple[str, int | None, bool]:
    parts = line.split()
    if len(parts) != 4 or parts[0] != "gpr-status":
        raise BackendError(f"Unexpected answer from the host: {line[:200]!r}", kind="platform")
    code = None
    if parts[2] != "-":
        try:
            code = int(parts[2])
        except ValueError:
            code = None
    return parts[1], code, parts[3] == "1"


def _status_from(kind: str, code: int | None, cancelled: bool) -> RunStatus:
    if kind == "missing":
        return RunStatus(state=RunState.unknown, message="the run folder is not on the host")
    if kind == "exit":
        if cancelled:
            return RunStatus(state=RunState.cancelled, exit_code=code)
        if code is None:
            return RunStatus(state=RunState.failed, message="the runner wrote an unreadable exit code")
        return RunStatus(state=state_from_exit_code(code), exit_code=code)
    if kind == "alive":
        return RunStatus(state=RunState.running)
    if cancelled:
        return RunStatus(state=RunState.cancelled)
    return RunStatus(state=RunState.failed, message="the runner stopped without a result")


def _check_run_id(run_id: str) -> None:
    if not run_id or "/" in run_id or run_id in (".", "..") or any(c in run_id for c in "\0\n\r"):
        raise BackendError(f"Invalid run id {run_id!r}.", kind="usage")


class SSHBackend:
    """One configured SSH host. `settings` overrides the config file (the Brev adapter uses it)."""

    poll_interval = 2.5  # seconds between log polls with follow=True
    cancel_wait = 15.0  # seconds the runner gets to write its result after SIGTERM

    def __init__(self, host_name: str, settings: Mapping[str, Any] | None = None):
        self.host_name = host_name
        self.name = f"ssh:{host_name}"
        self._settings_override = dict(settings) if settings is not None else None

    # ----------------------------------------------------------------- settings
    @property
    def settings(self) -> dict[str, Any]:
        if self._settings_override is not None:
            return self._settings_override
        from .. import config, store

        hosts = config.ssh_hosts()
        if self.host_name not in hosts:
            known = ", ".join(sorted(hosts)) or "none"
            add = f'[ssh.hosts.{self.host_name}]\nhost = "{self.host_name}.example.org"   # anything `ssh` accepts'
            raise BackendError(
                f"No SSH host named '{self.host_name}' in {store.home() / 'config.toml'}. "
                f"Configured hosts: {known}. To add one, put this in that file:\n{add}",
                kind="usage", fix=f"Add a [ssh.hosts.{self.host_name}] table to {store.home() / 'config.toml'}",
            )
        return dict(hosts[self.host_name] or {})

    @property
    def _host(self) -> str:
        host = str(self.settings.get("host") or self.host_name)
        if host.startswith("-") or any(c.isspace() for c in host):
            raise BackendError(f"Invalid SSH host {host!r}.", kind="usage")
        return host

    @property
    def _python(self) -> str:
        return str(self.settings.get("python") or DEFAULT_PYTHON)

    @property
    def _workdir(self) -> str:
        return str(self.settings.get("workdir") or DEFAULT_WORKDIR).rstrip("/") or "/"

    def _run_dir(self, run_id: str) -> str:
        return f"{self._workdir}/runs/{run_id}"

    # ---------------------------------------------------------------- transport
    def _ssh_available(self) -> bool:
        return shutil.which("ssh") is not None and shutil.which("scp") is not None

    def _opts(self) -> list[str]:
        opts = list(SSH_OPTIONS)
        if self.settings.get("user"):
            opts += ["-o", f"User={self.settings['user']}"]
        if self.settings.get("port"):
            opts += ["-o", f"Port={int(self.settings['port'])}"]
        return opts

    def _scp_target(self, remote: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", remote) or remote.startswith("-"):
            raise BackendError(f"Refusing to copy an unsafe remote path {remote!r}.", kind="platform")
        host = self._host
        if ":" in host and not host.startswith("["):  # IPv6 literal
            host = f"[{host}]"
        return f"{host}:{remote}"

    def _exec(self, script: str, timeout: float) -> tuple[int, str, str]:
        """Run a POSIX sh script on the host. Returns (returncode, stdout, stderr); 255 = ssh failed."""
        argv = ["ssh", *self._opts(), "--", self._host, "sh -s"]
        try:
            p = subprocess.run(argv, input=script.encode(), capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 255, "", f"ssh timed out after {timeout:.0f} s"
        except OSError as exc:
            return 255, "", f"cannot run ssh: {exc}"
        return p.returncode, decode(p.stdout), decode(p.stderr)

    def _scp(self, src: str, dst: str, timeout: float) -> None:
        argv = ["scp", "-q", *self._opts(), "--", src, dst]
        try:
            p = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise BackendError(f"Copying a file with {self._host} timed out.", kind="platform") from exc
        except OSError as exc:
            raise BackendError(f"Cannot run scp: {exc}", kind="platform") from exc
        if p.returncode != 0:
            raise BackendError(f"scp failed: {decode(p.stderr).strip()[-300:]}", kind="platform",
                               fix=f"Check `ssh {self._host}` works without a password prompt")

    def _put(self, local: Path, remote: str) -> None:
        """Copy a local file to `remote` (a plain path relative to the remote home)."""
        self._scp(str(local), self._scp_target(remote), timeout=1800)

    def _get(self, remote: str, local: Path) -> None:
        """Copy `remote` (a plain path relative to the remote home) to a local file."""
        self._scp(self._scp_target(remote), str(local), timeout=1800)

    def _sh(self, script: str, timeout: float = 60) -> str:
        """Run a script and return stdout. SSH failure -> BackendError(kind="platform")."""
        rc, out, err = self._exec('cd "$HOME" || exit 2\n' + script, timeout)
        if rc == 255:
            raise BackendError(f"Cannot reach SSH host '{self.host_name}': {err.strip()[-300:] or 'ssh failed'}",
                               kind="platform", fix=f"Check `ssh {self._host}` works without a password prompt")
        if rc != 0:
            raise BackendError(f"A command on SSH host '{self.host_name}' failed (exit {rc}): {err.strip()[-300:]}",
                               kind="platform")
        return out

    def _vars(self, run_dir: str) -> str:
        return f"d={rq(run_dir)}\npy={rq(self._python)}\n"

    # ------------------------------------------------------------------- doctor
    def _probe_file(self) -> Path:
        from .. import store

        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.host_name)
        return store.home() / "ssh" / f"{safe}.json"

    def doctor(self) -> AuthState:
        if not self._ssh_available():
            return AuthState(ok=False, detail="`ssh` or `scp` is not installed",
                             fix="Install the OpenSSH client (ssh and scp)")
        try:
            host, py = self._host, self._python
        except BackendError as exc:
            return AuthState(ok=False, detail=str(exc), fix=exc.fix)
        script = (
            "echo ok\n"
            f"command -v {rq(py)} || echo gpr-nopython\n"
            "if command -v nvidia-smi >/dev/null 2>&1; then "
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits; "
            "else echo gpr-nogpu; fi\n"
        )
        rc, out, err = self._exec(script, 30)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if rc != 0 or not lines or lines[0] != "ok":
            return AuthState(ok=False, detail=f"cannot run a command on {host}: {err.strip()[-200:] or f'exit {rc}'}",
                             fix=f"Check `ssh {host}` works without a password prompt")
        if "gpr-nopython" in lines:
            return AuthState(ok=False, detail=f"`{py}` not found on {host}",
                             fix=f"Install Python 3.8+ on {host}, or set python = \"...\" under [ssh.hosts.{self.host_name}]")
        gpu, vram = None, None
        if "gpr-nogpu" not in lines:
            for ln in lines[2:]:
                try:
                    name, mem = ln.rsplit(",", 1)
                    gpu, vram = name.strip(), round(int(mem.strip()) / 1024, 1)
                    break
                except ValueError:
                    continue
        try:
            f = self._probe_file()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"gpu": gpu, "vram_gb": vram, "probed_at": time.time()}))
        except OSError:
            pass
        detail = f"{host} reachable; python at {lines[1]}; " + (f"GPU {gpu} ({vram} GB)" if gpu else "no NVIDIA GPU found")
        return AuthState(ok=True, account=self.settings.get("user"), detail=detail)

    def offers(self) -> list[Offer]:
        gpu, vram = self.settings.get("gpu"), self.settings.get("vram_gb")
        if not gpu:
            try:
                data = json.loads(self._probe_file().read_text())
                gpu, vram = data.get("gpu"), data.get("vram_gb")
            except (OSError, ValueError):
                pass
        return [Offer(backend=self.name, gpu=str(gpu or "unknown"), gpu_count=1 if gpu else 0,
                      vram_gb=float(vram) if vram else None, max_hours=None, usd_per_hour=0.0, free=True,
                      note="your own machine")]

    def quota(self) -> Quota | None:
        return None

    # ------------------------------------------------------------------- submit
    def submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None) -> RemoteRef:
        return self._submit(bundle, spec, run_id, secrets)

    def _submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None,
                extra_sh: str = "", extra: Mapping[str, Any] | None = None) -> RemoteRef:
        """`extra_sh` runs right after the runner starts, with $d, $py and $pid set (Brev's watchdog)."""
        _check_run_id(run_id)
        run_dir = self._run_dir(run_id)
        up = f".gpr-up-{_secrets.token_hex(8)}"
        out = self._sh(
            self._vars(run_dir)
            + 'if [ -e "$d" ]; then echo gpr-exists; exit 0; fi\n'
            + 'command -v "$py" >/dev/null 2>&1 || { echo gpr-nopython; exit 0; }\n'
            + f"mkdir -m 700 {up} && echo gpr-ready\n"
        )
        if "gpr-exists" in out:
            raise BackendError(f"The run folder {run_dir} already exists on {self.host_name}.", kind="usage")
        if "gpr-nopython" in out:
            raise BackendError(f"`{self._python}` not found on {self.host_name}.", kind="platform",
                               fix=f"Install Python 3.8+ there, or set python = \"...\" under [ssh.hosts.{self.host_name}]")
        if "gpr-ready" not in out:
            raise BackendError(f"Cannot prepare an upload folder on {self.host_name}.", kind="platform")
        try:
            self._put(Path(bundle.path), f"{up}/bundle.tar.gz")
            if secrets:
                fd, tmp = tempfile.mkstemp(prefix="gpr-secrets-", suffix=".json")  # mode 600
                try:
                    with os.fdopen(fd, "w") as f:
                        json.dump(dict(secrets), f)
                    self._put(Path(tmp), f"{up}/secrets.json")
                finally:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
            runner = ['"$py"', "-u", '"$d/bundle/runner.py"', "--bundle-dir", '"$d/bundle"', "--out-dir", '"$d/out"']
            if secrets:
                runner += ["--secrets-file", '"$d/secrets.json"']
            script = (
                self._vars(run_dir)
                + f"up={up}\n"
                + "umask 077\n"
                + 'mkdir -p "$d/out" || exit 4\n'
                + 'mv "$up/bundle.tar.gz" "$d/bundle.tar.gz" || exit 4\n'
                + ('mv "$up/secrets.json" "$d/secrets.json" && chmod 600 "$d/secrets.json" || exit 4\n' if secrets else "")
                + 'rmdir "$up" 2>/dev/null\n'
                + f'"$py" -c {shlex.quote(_EXTRACT_PY)} "$d/bundle.tar.gz" "$d/bundle" || {{ echo gpr-badbundle; exit 0; }}\n'
                + 'rm -f "$d/bundle.tar.gz"\n'
                + "umask 022\n"
                + 'cd "$d/bundle" || exit 4\n'
                + detach_sh(runner, '"$d/log.txt"')
                + 'pid=$!\necho "$pid" > "$d/pid"\n'
                + extra_sh
                + 'echo "gpr-started $pid"\n'
            )
            out = self._sh(script, timeout=120)
        except BaseException:
            try:  # leave nothing half-made behind; never mask the first error
                self._exec(f'cd "$HOME" && rm -rf {up}', 30)
            except Exception:
                pass
            raise
        if "gpr-badbundle" in out:
            self._exec('cd "$HOME" && ' + self._vars(run_dir).replace("\n", "; ") + 'rm -rf "$d"', 30)
            raise BackendError("The host refused to unpack the bundle (unsafe or corrupt archive).", kind="platform")
        if "gpr-started" not in out:
            raise BackendError(f"The runner did not start on {self.host_name}.", kind="platform")
        ref_extra = {"host": self.host_name, "run_dir": run_dir, "run_id": run_id}
        ref_extra.update(extra or {})
        return RemoteRef(backend=self.name, id=f"{self.host_name}:{run_id}", url=None, extra=ref_extra)

    # ------------------------------------------------------------------- status
    def status(self, ref: RemoteRef) -> RunStatus:
        out = self._sh(self._vars(ref.extra["run_dir"]) + _STATUS_SH)
        return _status_from(*_parse_status(out.strip().splitlines()[-1] if out.strip() else ""))

    # --------------------------------------------------------------------- logs
    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]:
        offset, pending = 0, ""
        while True:
            out = self._sh(
                self._vars(ref.extra["run_dir"]) + _STATUS_SH
                + f'[ -f "$d/log.txt" ] && tail -c +{offset + 1} "$d/log.txt"\nexit 0\n'
            )
            head, _, chunk = out.partition("\n")
            kind, code, cancelled = _parse_status(head)
            if kind == "missing":
                return
            offset += len(chunk.encode("utf-8", "surrogateescape"))
            pending += chunk
            *lines, pending = pending.split("\n")
            for line in lines:
                line = _clean(line)
                if line.startswith("nohup: "):
                    continue
                yield line
                if line.startswith(MARK_DONE):
                    return
            finished = _status_from(kind, code, cancelled).state.finished
            if not follow or (finished and not chunk):
                if pending:
                    yield _clean(pending)
                return
            if not chunk:
                time.sleep(self.poll_interval)

    # --------------------------------------------------------------------- pull
    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]:
        files, _ = self._pull(ref, dest, cleanup=True)
        return files

    def _pull(self, ref: RemoteRef, dest: Path, cleanup: bool) -> tuple[list[Path], bool]:
        """Returns (files, finished). With cleanup, a finished run's folder is removed from the host."""
        run_dir = ref.extra["run_dir"]
        dl = f".gpr-dl-{_secrets.token_hex(8)}.tgz"
        out = self._sh(
            self._vars(run_dir) + _STATUS_SH
            + '[ -d "$d" ] || exit 0\n'
            + f'"$py" -c {shlex.quote(_PACK_PY)} "$d" {dl} || {{ rm -f {dl}; echo gpr-packfail; exit 0; }}\n'
            + "echo gpr-packed\n",
            timeout=600,
        )
        lines = out.strip().splitlines()
        kind, code, cancelled = _parse_status(lines[0] if lines else "")
        if kind == "missing":
            raise BackendError(f"The run folder is not on {self.host_name} any more.", kind="platform")
        if "gpr-packed" not in lines:
            raise BackendError(f"Cannot pack the outputs on {self.host_name}.", kind="platform")
        finished = _status_from(kind, code, cancelled).state.finished
        dest = Path(dest)
        try:
            with tempfile.TemporaryDirectory(prefix="gpr-pull-") as tmp:
                local = Path(tmp) / "out.tgz"
                self._get(dl, local)
                safe_extract(local, dest)
        finally:
            after = f"rm -f {dl}\n"
            if finished:
                after += self._vars(run_dir) + ('rm -rf "$d"\n' if cleanup else ': > "$d/pulled"\n')
            try:
                self._sh(after)
            except BackendError:
                pass
        return sorted(p for p in dest.rglob("*") if p.is_file()), finished

    # ------------------------------------------------------------------- cancel
    def cancel(self, ref: RemoteRef) -> None:
        loops = max(1, int(self.cancel_wait / 0.5))
        self._sh(
            self._vars(ref.extra["run_dir"])
            + '[ -d "$d" ] || exit 0\n'
            + ': > "$d/cancelled"\n'
            + 'pid=$(cat "$d/pid" 2>/dev/null)\n'
            + '[ -n "$pid" ] || exit 0\n'
            + 'kill -0 "$pid" 2>/dev/null || exit 0\n'
            + 'kill -s TERM -- "-$pid" 2>/dev/null || kill -s TERM "$pid" 2>/dev/null\n'
            + f'i=0; while [ "$i" -lt {loops} ] && kill -0 "$pid" 2>/dev/null; do sleep 0.5; i=$((i+1)); done\n'
            + 'if kill -0 "$pid" 2>/dev/null; then kill -s KILL -- "-$pid" 2>/dev/null || kill -s KILL "$pid" 2>/dev/null; fi\n'
            + "exit 0\n",
            timeout=self.cancel_wait + 60,
        )
