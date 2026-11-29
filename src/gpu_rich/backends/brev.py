"""The `brev` backend: one NVIDIA Brev GPU VM per run, driven by the `brev` CLI, used over SSH.

STATUS: NOT YET VERIFIED ON THE REAL PLATFORM. Every command below comes from the Brev
docs and the brev-cli source; the tests run the same code against a fake `brev` and a
local SSH transport. The first real run must follow the checklist in the project notes.

Flow of one run:
  1. `brev create gpr-<run_id> --gpu-name <GPU> --detached` (default GPU T4).
  2. Poll `brev ls --json` (bounded) until the instance is RUNNING and its shell is READY.
  3. `brev refresh` so ~/.brev/ssh_config has the alias, then poll `ssh <name> echo ok` (bounded).
  4. Upload and start the job with the SSH adapter (gpu_rich.backends.ssh), pointed at the
     instance name as the SSH host. A watchdog starts in the same remote command.
  If anything fails after step 1 starts (also Ctrl-C), the adapter runs `brev delete` before it raises.

COST SAFETY. A forgotten instance bills until someone deletes it. The guarantees:
  * `pull()` of a finished run and `cancel()` both run `brev delete <name>`. A failed delete
    raises a BackendError whose fix is the exact `brev delete` command.
  * A remote watchdog (a small sh script, detached in its own session) shuts the VM down with
    `sudo -n shutdown -h now` when
      - the job ended and nobody pulled within `idle_minutes` (default 20), or
      - `max_hours` + 20 minutes passed since start, whatever the job does (hard limit).
    A pull writes the `pulled` marker, which stops only the idle rule; the hard limit stays.
  The limits, stated honestly:
  * Shutdown is not delete. Brev docs: a stopped instance has "No compute charges while
    stopped (minimal storage costs apply)" (docs.nvidia.com/brev/latest/concepts/gpu-instances).
    So the watchdog stops the GPU bill, but the disk still bills until `brev delete`.
  * Brev says some resources are "non-stoppable". On such a provider, an OS shutdown may not
    stop billing at all. Not verified which GPU types this hits.
  * The watchdog needs passwordless `sudo` (true on standard Brev VMs, not verified) and runs
    inside the VM or container that the SSH alias reaches. If that is a container, `shutdown`
    may not halt the VM. Verify in the first real run.
  * If the VM dies, loses its disk, or the watchdog process is killed, nothing local watches it.
    `gpr status`/`gpr pull`/`gpr cancel` are the only other cleanup paths.

Brev CLI facts this adapter relies on (looked up 2026-11-29):
  * `brev create [name] --gpu-name/-g <partial name> --min-vram/-v <GB> --detached/-d
    [--timeout <s>]`; without --detached it waits up to 300 s. Prints the instance name.
    https://docs.nvidia.com/brev/latest/cli/instance-creation
  * `brev ls --json` (alias `brev list`): JSON with name, id, status, build_status,
    shell_status, health_status, instance_type, gpu. shell_status is READY only when status
    is RUNNING and the build is COMPLETED.
    https://github.com/brevdev/brev-cli/blob/main/pkg/cmd/ls/ls.go
  * `brev stop <name...>`, `brev delete <name...>` (irreversible), `brev refresh` (rewrites
    ~/.brev/ssh_config, which ~/.ssh/config includes, so `ssh <name>` works).
    https://docs.nvidia.com/brev/latest/cli/instance-management
    https://docs.nvidia.com/brev/latest/cli/connectivity
  * `brev exec <name> "<cmd>"` and `brev copy` exist; this adapter uses plain ssh/scp on the
    alias instead, so the SSH adapter's code path is shared.
  * `brev login` is a browser flow; when not logged in, `brev ls` fails (we treat a non-zero
    exit as "not logged in"). https://docs.nvidia.com/brev/latest/cli/cli-overview
  * Pricing: `brev search --gpu-name X --json` shows $/HR. Billing is from organisation credits.
    https://docs.nvidia.com/brev/latest/cli/search-discovery
"""
from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

from ..models import AuthState, Bundle, JobSpec, Offer, Quota, RemoteRef, RunState, RunStatus
from .base import BackendError
from .ssh import SSHBackend, detach_sh

INSTALL_FIX = "Install the Brev CLI (see https://docs.nvidia.com/brev/latest/cli/getting-started), then run `brev login`"
LOGIN_FIX = "Run `brev login`"
PRICES_AS_OF = "2026-11"

# Dated ESTIMATES, not quotes. Check with `brev search --gpu-name <GPU> --sort price`.
_OFFERS = (
    ("T4", 16.0, 0.40),
    ("L4", 24.0, 0.17),
    ("A10G", 24.0, 1.00),  # g5.xlarge example from the Brev search docs
)

WATCHDOG_SH = r"""#!/bin/sh
# gpr watchdog: shuts this VM down when nobody comes back for it.
# args: RUN_DIR IDLE_SECONDS HARD_SECONDS POLL_SECONDS SHUTDOWN_COMMAND
d=$1; idle=$2; hard=$3; poll=$4; off=$5
start=$(date +%s)
ended=""
while :; do
  now=$(date +%s)
  if [ $((now - start)) -ge "$hard" ]; then
    echo "gpr-watchdog: hard limit reached; shutting down"
    sh -c "$off"; exit 0
  fi
  if [ ! -f "$d/pulled" ]; then
    done_=0
    if [ ! -d "$d" ] || [ -f "$d/out/_gpr/exit_code" ]; then done_=1
    else
      pid=$(cat "$d/pid" 2>/dev/null)
      if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then done_=1; fi
    fi
    if [ "$done_" = 1 ]; then
      [ -n "$ended" ] || ended=$now
      if [ $((now - ended)) -ge "$idle" ]; then
        echo "gpr-watchdog: job ended and nobody pulled; shutting down"
        sh -c "$off"; exit 0
      fi
    fi
  fi
  sleep "$poll"
done
"""


def instance_name(run_id: str) -> str:
    name = "gpr-" + re.sub(r"[^a-z0-9-]+", "-", run_id.lower()).strip("-")
    return name[:60].rstrip("-")


class BrevBackend:
    name = "brev"

    # Bounded waits and watchdog timings; tests make them tiny.
    ready_timeout = 900.0  # seconds for the instance to be RUNNING with a READY shell
    ssh_timeout = 300.0  # seconds for `ssh <name>` to work after that
    poll_s = 10.0
    idle_minutes = 20.0
    hard_extra_minutes = 20.0
    watchdog_poll_s = 30
    shutdown_command = "sudo -n shutdown -h now"
    remote_python = "python3"
    remote_workdir = "~/.gpu-rich"

    # ------------------------------------------------------------------ CLI
    def _brev(self, args: list[str], timeout: float = 120) -> tuple[int, str, str]:
        """Run the brev CLI. Every Brev call goes through here."""
        exe = shutil.which("brev")
        if not exe:
            raise BackendError("The Brev CLI (`brev`) is not installed.", kind="auth", fix=INSTALL_FIX)
        try:
            p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise BackendError(f"`brev {args[0]}` timed out after {timeout:.0f} s.", kind="platform") from exc
        except OSError as exc:
            raise BackendError(f"Cannot run the Brev CLI: {exc}", kind="auth", fix=INSTALL_FIX) from exc
        return p.returncode, p.stdout, p.stderr

    def _instances(self) -> list[dict[str, Any]]:
        rc, out, err = self._brev(["ls", "--json"], timeout=60)
        if rc != 0:
            msg = (err or out).strip()[-300:]
            if re.search(r"log ?in|auth|token|credential", msg, re.I):
                raise BackendError(f"Not logged in to Brev: {msg}", kind="auth", fix=LOGIN_FIX)
            raise BackendError(f"`brev ls` failed: {msg}", kind="platform")
        try:
            data = json.loads(out or "[]")
        except ValueError as exc:
            raise BackendError("`brev ls --json` did not print JSON.", kind="platform") from exc
        if isinstance(data, dict):
            data = data.get("workspaces") or data.get("instances") or []
        return [d for d in data if isinstance(d, dict)]

    def _instance(self, name: str) -> dict[str, Any] | None:
        for inst in self._instances():
            if inst.get("name") == name:
                return inst
        return None

    def _delete(self, name: str) -> None:
        """`brev delete`; an instance that is already gone counts as success."""
        rc, out, err = self._brev(["delete", name], timeout=180)
        if rc == 0:
            return
        if self._instance(name) is None:
            return
        raise BackendError(f"Could not delete Brev instance {name}: {(err or out).strip()[-300:]}. It still bills.",
                           kind="platform", fix=f"brev delete {name}")

    def _ssh_for(self, name: str) -> SSHBackend:
        """The SSH adapter pointed at the instance alias that `brev refresh` writes."""
        return SSHBackend(name, settings={"host": name, "python": self.remote_python, "workdir": self.remote_workdir})

    # --------------------------------------------------------------- doctor
    def doctor(self) -> AuthState:
        try:  # a missing CLI raises from _brev with INSTALL_FIX
            n = len(self._instances())
        except BackendError as exc:
            return AuthState(ok=False, detail=str(exc), fix=exc.fix or LOGIN_FIX)
        return AuthState(ok=True, detail=f"Brev CLI logged in; {n} instance(s); not yet verified by a real run.")

    def offers(self) -> list[Offer]:
        return [Offer(backend=self.name, gpu=g, vram_gb=v, usd_per_hour=p, free=False, accelerator_id=g,
                      note=f"billed to your Brev credits; estimate as of {PRICES_AS_OF}, check `brev search --gpu-name {g}`")
                for g, v, p in _OFFERS]

    def quota(self) -> Quota | None:
        return None  # credits balance is not exposed by a documented CLI command

    # --------------------------------------------------------------- submit
    def watchdog_sh(self, spec: JobSpec) -> str:
        """Shell lines (run with $d and $py set) that write and start the watchdog."""
        idle = int(self.idle_minutes * 60)
        hard = int(spec.max_hours * 3600 + self.hard_extra_minutes * 60)
        words = ["sh", '"$d/watchdog.sh"', '"$d"', str(idle), str(hard), str(int(self.watchdog_poll_s)),
                 shlex.quote(self.shutdown_command)]
        return ("cat > \"$d/watchdog.sh\" <<'GPR_WATCHDOG_EOF'\n" + WATCHDOG_SH + "GPR_WATCHDOG_EOF\n"
                + detach_sh(words, '"$d/watchdog.log"')
                + 'echo "$!" > "$d/watchdog.pid"\n')

    def _wait_ready(self, name: str) -> None:
        deadline = time.monotonic() + self.ready_timeout
        last = "not listed yet"
        while True:
            inst = self._instance(name)
            if inst is not None:
                status = str(inst.get("status") or "").upper()
                shell = str(inst.get("shell_status") or "").upper().replace(" ", "_")
                last = f"status {status or '?'}, shell {shell or '?'}"
                if "FAIL" in status or "FAIL" in str(inst.get("build_status") or "").upper():
                    raise BackendError(f"Brev could not start instance {name} ({last}).", kind="platform")
                if status == "RUNNING" and shell in ("READY", ""):
                    return
            if time.monotonic() >= deadline:
                raise BackendError(f"Brev instance {name} was not ready after {self.ready_timeout:.0f} s ({last}).",
                                   kind="platform")
            time.sleep(self.poll_s)

    def _wait_ssh(self, ssh: SSHBackend) -> None:
        deadline = time.monotonic() + self.ssh_timeout
        err = ""
        while True:
            rc, out, err = ssh._exec("echo ok", 30)
            if rc == 0 and out.strip().endswith("ok"):
                return
            if time.monotonic() >= deadline:
                raise BackendError(f"SSH to Brev instance {ssh.host_name} did not work after {self.ssh_timeout:.0f} s: "
                                   f"{err.strip()[-200:]}", kind="platform")
            time.sleep(self.poll_s)

    def submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None) -> RemoteRef:
        name = instance_name(run_id)
        gpu = spec.gpu or "T4"
        args = ["create", name, "--gpu-name", gpu, "--detached"]
        if spec.min_vram_gb:
            args += ["--min-vram", str(int(spec.min_vram_gb + 0.999))]
        try:
            rc, out, err = self._brev(args, timeout=300)
            if rc != 0:
                raise BackendError(f"`brev create` failed: {(err or out).strip()[-300:]}", kind="platform")
            self._wait_ready(name)
            self._brev(["refresh"], timeout=120)
            ssh = self._ssh_for(name)
            self._wait_ssh(ssh)
            inner = ssh._submit(bundle, spec, run_id, secrets, extra_sh=self.watchdog_sh(spec),
                                extra={"instance": name, "gpu": gpu})
        except BaseException as exc:  # Ctrl-C too: a half-made instance must not keep billing
            try:
                self._delete(name)
                note = f" Instance {name} was deleted."
            except Exception:
                note = f" Instance {name} may still exist and bill: run `brev delete {name}`."
            if isinstance(exc, BackendError):
                raise BackendError(str(exc) + note, kind=exc.kind, fix=exc.fix or None) from exc
            raise
        return RemoteRef(backend=self.name, id=name, url=None, extra=dict(inner.extra))

    # ------------------------------------------------------- status / logs
    def _name(self, ref: RemoteRef) -> str:
        return str(ref.extra.get("instance") or ref.id)

    def status(self, ref: RemoteRef) -> RunStatus:
        name = self._name(ref)
        inst = self._instance(name)
        if inst is None:
            return RunStatus(state=RunState.unknown, message=f"Brev instance {name} no longer exists")
        st = str(inst.get("status") or "").upper()
        if st != "RUNNING":
            return RunStatus(state=RunState.unknown,
                             message=f"Brev instance {name} is {st or 'in an unknown state'} (the watchdog may have stopped it)")
        return self._ssh_for(name).status(ref)

    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]:
        name = self._name(ref)
        try:
            yield from self._ssh_for(name).logs(ref, follow=follow)
        except BackendError:
            if self._instance(name) is None:
                return
            raise

    # --------------------------------------------------------- pull / cancel
    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]:
        name = self._name(ref)
        if self._instance(name) is None:
            raise BackendError(f"Brev instance {name} no longer exists; its files are gone.", kind="platform")
        files, finished = self._ssh_for(name)._pull(ref, Path(dest), cleanup=False)
        if finished:
            self._delete(name)
        return files

    def cancel(self, ref: RemoteRef) -> None:
        name = self._name(ref)
        if self._instance(name) is None:
            return
        try:  # let the runner write its result; the delete below is what stops billing
            self._ssh_for(name).cancel(ref)
        except BackendError:
            pass
        self._delete(name)
