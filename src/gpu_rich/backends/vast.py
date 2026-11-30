"""The `vast` backend: one Vast.ai instance per run, driven by the `vastai` CLI, used over SSH.

STATUS: one real run passed on 2026-11-30 (CLI 1.12.0, a team account): search, create, attach ssh,
SSH, submit, logs, pull and destroy. Not yet run on the real platform: `cancel` of a live job and the
watchdog that stops a forgotten instance. The tests run the same code against a fake `vastai` and a
local SSH transport.

Flow of one run:
  1. `vastai search offers '<query>' -o dph --raw`: the best deal (see `_best_deal`).
  2. `vastai create instance <offer> --image <IMAGE> --disk <GB> --label gpr-<run_id> --ssh
     --direct --cancel-unavail --onstart-cmd <ONSTART_SH> --raw`. Answer: {"success", "new_contract"}.
  3. Poll `vastai show instance <id> --raw` (bounded) until `actual_status` is `running`.
  4. Poll SSH (bounded) until the onstart script wrote its files, first on the direct port,
     then through the Vast proxy.
  5. Upload and start the job with the SSH adapter (gpu_rich.backends.ssh). The idle watchdog
     starts in the same remote command.
  If anything fails after step 2 starts (also Ctrl-C), the adapter destroys the instance before it raises.

COST SAFETY. A forgotten instance bills until someone destroys it. The guarantees:
  * `pull()` of a finished run and `cancel()` both run `vastai destroy instance <id>`. A failed
    destroy raises a BackendError whose fix is the exact command.
  * The instance STOPS ITSELF, with its own per-instance API key ($CONTAINER_API_KEY), when
      - the job ended and nobody pulled within `idle_minutes` (default 20; the SSH watchdog), or
      - `max_hours` + 20 minutes passed since the container started, whatever the job does
        (a `sleep` that the onstart script starts, so it exists before SSH ever works).
  * `submit` refuses every offer above `max_usd_per_hour` (default 1.00 USD, or
    $GPU_RICH_VAST_MAX_USD_PER_HOUR), and it never makes an interruptible bid.
  The limits, stated honestly:
  * Stop is not destroy. Vast docs: "Stopped instances continue incurring storage charges.
    Destroy instances when no longer needed" (docs.vast.ai/guides/instances/manage-instances).
    So the self-stop ends the GPU bill and keeps the results, but the disk bills until
    `gpu-rich cancel` or `vastai destroy instance <id>`.
  * A stopped instance has no SSH. To get the results: `vastai start instance <id>` (it needs
    the GPU to be free again), then `gpu-rich pull`.
  * Internet traffic can be billed per GB by the host. It is not in `usd_per_hour`.
  * The self-stop needs $CONTAINER_ID and $CONTAINER_API_KEY in the onstart environment and a
    Python in the image. Not verified. If the container dies or the host goes offline, nothing
    local watches it; `gpu-rich status`/`pull`/`cancel` are the only other cleanup paths.

Vast CLI facts this adapter relies on (looked up 2026-11-30, vast-cli `vast.py` on master):
  * `--raw` prints JSON. It works after the subcommand. https://docs.vast.ai/cli/reference/show-user
  * ERRORS EXIT 0. On an HTTP error the CLI prints `Failed with error <code>: <msg>` and still
    exits 0 (401 without a message: "Please log in or sign up"). So this adapter never trusts
    the exit code; an answer that is not JSON is an error.
  * The key lives in ~/.config/vastai/vast_api_key (`vastai set api-key KEY`) or in
    $VAST_API_KEY. This adapter never reads it. https://docs.vast.ai/cli/authentication
  * `vastai show user --raw`: object with `email`, `credit`, `balance`; no API key.
  * `vastai show ssh-keys --raw`: the account's SSH public keys. Account keys reach NEW
    instances only. https://docs.vast.ai/guides/instances/connect/ssh
  * A TEAM API key cannot hold account keys: `vastai create ssh-key` answers "400: Team SSH keys
    are not supported" (seen on a real team account, 2026-11-30). So submit also runs
    `vastai attach ssh ID KEY` with this machine's public key on every new instance.
  * `vastai search offers [-o FIELDS] [--limit N] [--storage GB] [query]`: on-demand by default.
    Query fields used: num_gpus, gpu_ram (GB), dph (USD per hour), disk_space (GB),
    duration (days), reliability, rentable, verified, rented. Raw rows have `id`, `gpu_name`,
    `num_gpus`, `gpu_ram` (MB), `dph_total`.
  * `vastai create instance ID --image I --disk GB --label L --ssh --direct --onstart-cmd S
    --cancel-unavail`. `--cancel-unavail`: "Return error if scheduling fails (rather than
    creating a stopped instance)". Without `--bid_price` the instance is on-demand.
  * `vastai show instance ID --raw`: object with `actual_status` (running, loading, created,
    exited, offline, ...), `intended_status`, `status_msg`, `label`, `ports`, `public_ipaddr`,
    `ssh_host`, `ssh_port`, `image_runtype`, `dph_total`. A missing instance: {"instances": null}.
  * SSH endpoint, same rule as `vastai ssh-url`: with a `22/tcp` port mapping it is
    root@<public_ipaddr>:<HostPort> (direct), else root@<ssh_host>:<ssh_port> (proxy; port + 1
    when the runtype has jupyter).
  * `vastai destroy instance ID` ("irreversible, deletes data"), `vastai stop instance ID`
    (PUT /api/v0/instances/ID/ with {"state": "stopped"}), `vastai start instance ID`.
  * Inside the container: `CONTAINER_ID` and `CONTAINER_API_KEY` ("Per-instance API key for CLI
    commands from inside the container"); "You can also stop or destroy the instance from
    within". SSH sessions may lack these variables, so the onstart script saves its environment.
    https://docs.vast.ai/guides/instances/docker-environment
  * "No, you're not charged while instances show 'Loading' status" (manage-instances FAQ).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import statistics
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

from ..models import AuthState, Bundle, JobSpec, Offer, Quota, RemoteRef, RunState, RunStatus
from .base import BackendError
from .brev import WATCHDOG_SH
from .ssh import SSHBackend, detach_sh, rq

KEYS_URL = "https://cloud.vast.ai/manage-keys/"
INSTALL_FIX = f"Run `uv tool install vastai` (or `pip install vastai`), then `vastai set api-key YOUR_KEY` (make the key at {KEYS_URL})"
KEY_FIX = f"Run `vastai set api-key YOUR_KEY` (make the key at {KEYS_URL})"
# A pinned tag: a host can hold an old copy of `latest` (a real run got torch 2.2.1, too old for transformers).
# CUDA 12.6, not 13: it also runs on hosts with an older NVIDIA driver.
IMAGE = "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime"
MIN_DLPERF = 4.0  # Vast.ai's speed score of a Tesla T4; a job that names no GPU gets no slower machine
GPU_FLOORS = {  # (VRAM in GB, DLPerf) for common GPUs, used when Vast.ai lists none of them now
    "t4": (15.0, 4.0), "p100": (16.0, 5.5), "l4": (22.5, 25.0), "a10": (22.5, 29.0),
}
SSHKEY_FIX = ("Make an SSH key with `ssh-keygen -t ed25519`. gpu-rich attaches the public key to each instance. "
              "For another key file, set GPU_RICH_VAST_SSH_PUBKEY to its .pub path")
PUBKEY_NAMES = ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub")  # the keys plain `ssh` offers by default
SSH_FIX = "Install the OpenSSH client (ssh and scp)"

_AUTH_RE = re.compile(r"\b401\b|\b403\b|log ?in|sign up|unauthori[sz]ed|invalid user key|api[ _-]?key|session expired",
                      re.I)
_MONEY_RE = re.compile(r"credit|balance|insufficient|payment|billing", re.I)
_START_FAIL_RE = re.compile(r"error response from daemon|^\s*error\b|failed to (pull|create|start|register)|"
                            r"manifest unknown|pull access denied|no such image|oci runtime", re.I | re.M)
_GONE_RE = re.compile(r"\b404\b|not found|no longer exists|no such instance", re.I)

# Runs as the container's onstart script, with the container's own environment.
# @STATE@ and @DETACH@ are the only replaced words. It holds no secret: it names variables only.
ONSTART_SH = r"""#!/bin/sh
# gpr: written by gpu-rich. Saves the container environment for SSH sessions and stops this
# instance after a hard time limit, so that a forgotten run cannot keep billing the GPU.
s=@STATE@
umask 077
mkdir -p "$s"
sh -c 'export -p' > "$s/env.sh"
cat > "$s/python" <<'GPR_EOF'
#!/bin/sh
. "$(dirname "$0")/env.sh"
if command -v python3 >/dev/null 2>&1; then exec python3 "$@"; fi
exec python "$@"
GPR_EOF
cat > "$s/stop.sh" <<'GPR_EOF'
#!/bin/sh
# gpr: stops this Vast.ai instance with its own per-instance API key. The disk is kept.
s=$(dirname "$0")
. "$s/env.sh"
if [ -z "$CONTAINER_ID" ] || [ -z "$CONTAINER_API_KEY" ]; then
  echo "gpr: CONTAINER_ID or CONTAINER_API_KEY is not set; cannot stop the instance"; exit 1
fi
echo "gpr: stopping instance $CONTAINER_ID"
if command -v vastai >/dev/null 2>&1; then
  VAST_API_KEY="$CONTAINER_API_KEY" vastai stop instance "$CONTAINER_ID" </dev/null
fi
"$s/python" - <<'GPR_PY'
import json, os, urllib.request
url = "%s/api/v0/instances/%s/" % (os.environ.get("VAST_URL", "https://console.vast.ai").rstrip("/"),
                                   os.environ["CONTAINER_ID"])
req = urllib.request.Request(url, data=json.dumps({"state": "stopped"}).encode(), method="PUT",
                             headers={"Authorization": "Bearer " + os.environ["CONTAINER_API_KEY"],
                                      "Content-Type": "application/json"})
print("gpr: the API answered %s" % urllib.request.urlopen(req, timeout=60).status)
GPR_PY
GPR_EOF
chmod 700 "$s/python" "$s/stop.sh"
py="$s/python"
@DETACH@echo "$!" > "$s/hard.pid"
: > "$s/ready"
"""


def instance_label(run_id: str) -> str:
    name = "gpr-" + re.sub(r"[^a-z0-9-]+", "-", run_id.lower()).strip("-")
    return name[:60].rstrip("-")


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


class _VastSSH(SSHBackend):
    """The SSH adapter with one known_hosts file per instance (Vast reuses hosts and ports)."""

    def _opts(self) -> list[str]:
        opts = super()._opts()
        known = self.settings.get("known_hosts")
        if known:
            opts += ["-o", f'UserKnownHostsFile="{known}"']
        return opts


class VastBackend:
    name = "vast"

    # Bounded waits and watchdog timings; tests make them tiny.
    ready_timeout = 900.0  # seconds for the instance to reach actual_status "running"
    ssh_timeout = 300.0  # seconds for SSH to work after that
    poll_s = 10.0
    machine_tries = 3  # machines to try for one run when a machine does not start
    idle_minutes = 20.0
    hard_extra_minutes = 20.0
    watchdog_poll_s = 30
    search_limit = 400
    state_dir = "/root/.gpr-vast"  # files the onstart script writes inside the container
    remote_workdir = "~/.gpu-rich"

    @property
    def image(self) -> str:
        return os.environ.get("GPU_RICH_VAST_IMAGE") or IMAGE

    @property
    def disk_gb(self) -> float:
        return _env_float("GPU_RICH_VAST_DISK_GB", 30.0)

    @property
    def exact_gpu(self) -> bool:
        """True: rent only the GPU model the job names, also when a better machine costs less."""
        return os.environ.get("GPU_RICH_VAST_EXACT_GPU", "").strip().lower() in ("1", "true", "yes")

    @property
    def max_usd_per_hour(self) -> float:
        return _env_float("GPU_RICH_VAST_MAX_USD_PER_HOUR", 1.0)

    @property
    def stop_command(self) -> str:
        return f"sh {rq(self.state_dir + '/stop.sh')}"

    # ------------------------------------------------------------------ CLI
    def _vastai(self, args: list[str], timeout: float = 120) -> tuple[int, str, str]:
        """Run the vastai CLI. Every Vast call goes through here."""
        exe = shutil.which("vastai")
        if not exe:
            raise BackendError("The Vast.ai CLI (`vastai`) is not installed.", kind="auth", fix=INSTALL_FIX)
        try:
            p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise BackendError(f"`vastai {' '.join(args[:2])}` timed out after {timeout:.0f} s.",
                               kind="platform") from exc
        except OSError as exc:
            raise BackendError(f"Cannot run the Vast.ai CLI: {exc}", kind="auth", fix=INSTALL_FIX) from exc
        return p.returncode, p.stdout, p.stderr

    def _call(self, args: list[str], timeout: float = 120) -> tuple[Any, str]:
        """Run a command with --raw. Returns (parsed JSON or None, the text when it is not JSON)."""
        rc, out, err = self._vastai([*args, "--raw"], timeout)
        try:
            return json.loads(out), ""
        except ValueError:
            return None, ((out or "") + "\n" + (err or "")).strip()[-300:] or f"no answer (exit {rc})"

    def _json(self, args: list[str], timeout: float = 120) -> Any:
        """Like _call, but an answer that is not JSON raises. The CLI exits 0 on HTTP errors."""
        data, text = self._call(args, timeout)
        if data is None:
            what = f"`vastai {' '.join(args[:2])}`"
            if _AUTH_RE.search(text):
                raise BackendError(f"Vast.ai refused the API key ({what}): {text}", kind="auth", fix=KEY_FIX)
            raise BackendError(f"{what} failed: {text}", kind="platform")
        return data

    def _instance(self, iid: int | str) -> dict[str, Any] | None:
        """The instance row, or None when Vast no longer knows it."""
        data, text = self._call(["show", "instance", str(iid)], timeout=60)
        if data is None:
            if _AUTH_RE.search(text):
                raise BackendError(f"Vast.ai refused the API key: {text}", kind="auth", fix=KEY_FIX)
            if _GONE_RE.search(text):
                return None
            raise BackendError(f"`vastai show instance {iid}` failed: {text}", kind="platform")
        if isinstance(data, dict) and isinstance(data.get("instances"), dict):
            data = data["instances"]
        if not isinstance(data, dict) or data.get("id") is None:
            return None
        return data

    def _find_label(self, label: str) -> int | None:
        rows = self._json(["show", "instances"], timeout=60)
        if isinstance(rows, dict):
            rows = rows.get("instances") or []
        for row in rows or []:
            if isinstance(row, dict) and row.get("label") == label and row.get("id") is not None:
                return int(row["id"])
        return None

    @staticmethod
    def _local_pubkey() -> str | None:
        """This machine's SSH public key (one line), or None. A public key is not a secret."""
        named = os.environ.get("GPU_RICH_VAST_SSH_PUBKEY")
        paths = [Path(named).expanduser()] if named else [Path.home() / ".ssh" / n for n in PUBKEY_NAMES]
        for path in paths:
            try:
                lines = path.read_text().strip().splitlines()
            except OSError:
                continue
            if lines and lines[0].startswith(("ssh-", "ecdsa-", "sk-")):
                return lines[0].strip()
        return None

    def _attach_key(self, iid: int | str) -> None:
        """`vastai attach ssh ID KEY`: put this machine's public key on one instance.

        Team accounts cannot hold account SSH keys ("Team SSH keys are not supported"), so the key
        of every run goes on its own instance. Best effort: when it fails, the SSH wait reports it.
        """
        key = self._local_pubkey()
        if key:
            self._call(["attach", "ssh", str(iid), key], timeout=120)

    def _known_hosts(self, iid: int | str) -> Path:
        from .. import store

        return store.home() / "vast" / f"known_hosts-{iid}"

    def _destroy(self, iid: int | str) -> None:
        """`vastai destroy instance`; an instance that is already gone counts as success."""
        data, _text = self._call(["destroy", "instance", str(iid), "-y"], timeout=180)  # no -y: it asks, then aborts
        gone = isinstance(data, dict) and data.get("success") is True
        if not gone:
            try:
                gone = self._instance(iid) is None
            except BackendError:
                gone = False
        if not gone:
            raise BackendError(f"Could not destroy Vast.ai instance {iid}. It still bills.",
                               kind="platform", fix=f"vastai destroy instance {iid}")
        try:
            self._known_hosts(iid).unlink()
        except OSError:
            pass

    # ------------------------------------------------------------------ SSH
    @staticmethod
    def _endpoints(inst: Mapping[str, Any]) -> list[tuple[str, str, int]]:
        """(via, host, port) candidates, direct first. The same rule as `vastai ssh-url`."""
        found: list[tuple[str, str, int]] = []
        try:
            mapped = (inst.get("ports") or {}).get("22/tcp")
            if mapped and inst.get("public_ipaddr"):
                found.append(("direct", str(inst["public_ipaddr"]).strip(), int(mapped[0]["HostPort"])))
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        try:
            if inst.get("ssh_host") and inst.get("ssh_port"):
                port = int(inst["ssh_port"]) + (1 if "jupyter" in str(inst.get("image_runtype") or "") else 0)
                found.append(("proxy", str(inst["ssh_host"]).strip(), port))
        except (TypeError, ValueError):
            pass
        return found

    def _ssh_at(self, iid: int | str, host: str, port: int) -> SSHBackend:
        known = self._known_hosts(iid)
        known.parent.mkdir(parents=True, exist_ok=True)
        return _VastSSH(f"vast-{iid}", settings={
            "host": host, "user": "root", "port": port, "python": f"{self.state_dir}/python",
            "workdir": self.remote_workdir, "known_hosts": str(known)})

    def _ssh_for(self, ref: RemoteRef, inst: Mapping[str, Any]) -> SSHBackend:
        """The SSH adapter for a running instance; the endpoint comes from the fresh instance row."""
        ends = self._endpoints(inst)
        if not ends:
            raise BackendError(f"Vast.ai instance {ref.id} has no SSH address yet.", kind="platform")
        want = ref.extra.get("via")
        _via, host, port = next((e for e in ends if e[0] == want), ends[0])
        return self._ssh_at(ref.id, host, port)

    # --------------------------------------------------------------- doctor
    def doctor(self) -> AuthState:
        try:  # a missing CLI raises from _vastai with INSTALL_FIX
            user = self._json(["show", "user"], timeout=60)
            if not isinstance(user, dict):
                return AuthState(ok=False, detail="`vastai show user` gave an unexpected answer.", fix=KEY_FIX)
            if shutil.which("ssh") is None or shutil.which("scp") is None:
                return AuthState(ok=False, detail="`ssh` or `scp` is not installed", fix=SSH_FIX)
            keys = self._json(["show", "ssh-keys"], timeout=60)
            if isinstance(keys, dict):
                keys = keys.get("ssh_keys") or keys.get("keys") or []
            if not keys and self._local_pubkey() is None:
                return AuthState(ok=False, account=user.get("email"), fix=SSHKEY_FIX,
                                 detail="This machine has no SSH key, so gpu-rich cannot reach an instance.")
        except BackendError as exc:
            return AuthState(ok=False, detail=str(exc), fix=exc.fix or KEY_FIX)
        credit = user.get("credit")
        money = f"; credit {float(credit):.2f} USD" if isinstance(credit, (int, float)) else ""
        return AuthState(ok=True, account=user.get("email"),
                         detail=f"Vast.ai CLI signed in{money}.")

    def quota(self) -> Quota | None:
        try:
            user = self._json(["show", "user"], timeout=60)
        except BackendError:
            return None
        credit = user.get("credit") if isinstance(user, dict) else None
        if not isinstance(credit, (int, float)) or isinstance(credit, bool):
            return None
        return Quota(unit="usd", remaining=float(credit))

    # --------------------------------------------------------------- offers
    def _query(self, spec: JobSpec | None) -> str:
        parts = ["num_gpus=1", "rentable=true", "verified=true", "rented=false", "reliability>0.98",
                 f"dph<={self.max_usd_per_hour:g}", f"disk_space>={self.disk_gb:g}"]
        if spec is not None:
            if spec.min_vram_gb:
                parts.append(f"gpu_ram>={spec.min_vram_gb:g}")
            parts.append(f"duration>={(spec.max_hours + 1) / 24:.3f}")
        return " ".join(parts)

    def _search(self, spec: JobSpec | None = None) -> list[dict[str, Any]]:
        """Live on-demand offers under the price cap, cheapest first."""
        rows = self._json(["search", "offers", "-o", "dph", "--limit", str(self.search_limit),
                           "--storage", f"{self.disk_gb:g}", self._query(spec)], timeout=120)
        if isinstance(rows, dict):
            rows = rows.get("offers") or []
        good = []
        for row in rows or []:
            try:
                price = float(row["dph_total"])
                if row.get("id") is None or not row.get("gpu_name") or price <= 0 or price > self.max_usd_per_hour:
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            good.append(row)
        return sorted(good, key=lambda r: float(r["dph_total"]))

    @staticmethod
    def _vram_gb(row: Mapping[str, Any]) -> float | None:
        try:  # raw rows give MB; the CLI's own table divides by 1000
            return round(float(row["gpu_ram"]) / 1000, 1)
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _perf(row: Mapping[str, Any]) -> float | None:
        """Vast.ai's own deep learning speed score (DLPerf). None when the row has none."""
        try:
            value = float(row["dlperf"])
        except (KeyError, TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _offer(self, row: Mapping[str, Any], stands_in_for: str | None = None) -> Offer:
        return Offer(backend=self.name, gpu=str(row["gpu_name"]), gpu_count=1, vram_gb=self._vram_gb(row),
                     usd_per_hour=round(float(row["dph_total"]), 4), free=False, accelerator_id=str(row["gpu_name"]),
                     stands_in_for=stands_in_for,
                     note=f"cheapest live Vast.ai offer with {self.disk_gb:g} GB disk; the price can change; "
                          "internet traffic is extra; billed to your Vast.ai credit")

    def offers(self) -> list[Offer]:
        """The cheapest live offer for each GPU model. Raises when the search fails (not signed in)."""
        best: dict[str, dict[str, Any]] = {}
        for row in self._search():
            best.setdefault(str(row["gpu_name"]), row)
        return [self._offer(r) for r in best.values()]

    def _floor(self, want: str, rows: list[dict[str, Any]]) -> tuple[float, float] | None:
        """(VRAM in GB, DLPerf) a machine needs to stand in for the GPU named `want`. None: nothing can."""
        same = [r for r in rows if want in str(r["gpu_name"]).lower()]
        vrams = [v for v in (self._vram_gb(r) for r in same) if v is not None]
        perfs = [p for p in (self._perf(r) for r in same) if p is not None]
        if vrams and perfs:
            return min(vrams), statistics.median(perfs)
        return GPU_FLOORS.get(want)

    def _best_deal(self, spec: JobSpec, skip: set[str] | frozenset[str] = frozenset()) -> dict[str, Any] | None:
        """The cheapest live offer that does the job.

        A GPU name is a floor here. The T4 is rare and dear on Vast.ai, so a job that names it gets the cheapest
        machine with at least the same memory and the same speed. A job that names no GPU gets the cheapest machine
        that is not slower than a T4. Equal prices: the faster machine wins.
        """
        want = (spec.gpu or "").lower()
        rows = [r for r in self._search(spec)
                if not (spec.min_vram_gb and (self._vram_gb(r) or spec.min_vram_gb) < spec.min_vram_gb)]
        if not want:
            good = [r for r in rows if (self._perf(r) or MIN_DLPERF) >= MIN_DLPERF]
        else:
            good = [r for r in rows if want in str(r["gpu_name"]).lower()]
            floor = None if self.exact_gpu else self._floor(want, rows)
            if floor is not None:
                vram, perf = floor
                good += [r for r in rows if r not in good and (self._vram_gb(r) or 0) >= vram - 0.5
                         and (self._perf(r) or 0) >= perf]
        good = [r for r in good if self._machine(r) not in skip]  # machines that failed to start in this run
        if not good:
            return None
        return min(good, key=lambda r: (float(r["dph_total"]), -(self._perf(r) or 0)))

    def offers_for(self, spec: JobSpec) -> list[Offer]:
        """The best deal for this job, for the router. No deal: every model, so the reason names what is missing."""
        want = (spec.gpu or "").lower()
        if want in ("none", "cpu"):
            return self.offers()
        row = self._best_deal(spec)
        if row is None:
            return self.offers()
        swap = bool(want) and want not in str(row["gpu_name"]).lower()
        return [self._offer(row, stands_in_for=spec.gpu if swap else None)]

    # --------------------------------------------------------------- submit
    def onstart_sh(self, spec: JobSpec) -> str:
        hard = int(spec.max_hours * 3600 + self.hard_extra_minutes * 60)
        sleeper = detach_sh(["sh", "-c", shlex.quote('sleep "$1"; exec sh "$2"'), "gpr-hard", str(hard),
                             '"$s/stop.sh"'], '"$s/hard.log"')
        return ONSTART_SH.replace("@STATE@", rq(self.state_dir)).replace("@DETACH@", sleeper)

    def watchdog_sh(self, spec: JobSpec) -> str:
        """Shell lines (run with $d and $py set) that write and start the idle watchdog."""
        idle = int(self.idle_minutes * 60)
        hard = int(spec.max_hours * 3600 + self.hard_extra_minutes * 60)
        words = ["sh", '"$d/watchdog.sh"', '"$d"', str(idle), str(hard), str(int(self.watchdog_poll_s)),
                 shlex.quote(self.stop_command)]
        return ("cat > \"$d/watchdog.sh\" <<'GPR_WATCHDOG_EOF'\n" + WATCHDOG_SH + "GPR_WATCHDOG_EOF\n"
                + detach_sh(words, '"$d/watchdog.log"')
                + 'echo "$!" > "$d/watchdog.pid"\n')

    def _pick_offer(self, spec: JobSpec, skip: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
        want = (spec.gpu or "").lower()
        if want in ("none", "cpu"):
            raise BackendError("The vast backend rents GPU machines only.", kind="usage")
        row = self._best_deal(spec, skip)
        if row is not None:
            return row
        raise BackendError(
            f"Vast.ai has no {spec.gpu or 'GPU'} offer at or below {self.max_usd_per_hour:.2f} USD per hour now.",
            kind="quota", fix="Try again later, or set GPU_RICH_VAST_MAX_USD_PER_HOUR to a higher price")

    def _create(self, offer: Mapping[str, Any], label: str, spec: JobSpec) -> int:
        args = ["create", "instance", str(offer["id"]), "--image", self.image, "--disk", f"{self.disk_gb:g}",
                "--label", label, "--ssh", "--direct", "--cancel-unavail", "--onstart-cmd", self.onstart_sh(spec)]
        data, text = self._call(args, timeout=300)
        if isinstance(data, dict) and data.get("success") and data.get("new_contract") is not None:
            return int(data["new_contract"])
        msg = text or str((data or {}).get("msg") or (data or {}).get("error") or data)[-300:]
        if _MONEY_RE.search(msg):
            raise BackendError(f"Vast.ai refused to rent the machine: {msg}", kind="quota",
                               fix="Add credit at https://cloud.vast.ai/billing/")
        if _AUTH_RE.search(msg):
            raise BackendError(f"Vast.ai refused the API key: {msg}", kind="auth", fix=KEY_FIX)
        raise BackendError(f"`vastai create instance` failed: {msg}", kind="platform")

    def _wait_running(self, iid: int) -> None:
        deadline = time.monotonic() + self.ready_timeout
        last = "not listed yet"
        while True:
            inst = self._instance(iid)
            if inst is not None:
                actual = str(inst.get("actual_status") or "").lower()
                note = str(inst.get("status_msg") or "").strip()
                last = f"status {actual or '?'}" + (f", {note[:120]}" if note else "")
                if actual == "running":
                    return
                intended = str(inst.get("intended_status") or "").lower()
                # status_msg also carries the image pull log, so the word "error" alone proves nothing
                if _START_FAIL_RE.search(note) or actual in ("exited", "offline") or intended == "stopped":
                    raise BackendError(f"Vast.ai could not start instance {iid} ({last}, intended status "
                                       f"{intended or '?'}).", kind="platform")
            if time.monotonic() >= deadline:
                raise BackendError(f"Vast.ai instance {iid} was not running after {self.ready_timeout:.0f} s ({last}).",
                                   kind="platform")
            time.sleep(self.poll_s)

    def _wait_ssh(self, iid: int) -> tuple[SSHBackend, str]:
        """Wait until SSH works and the onstart script is done. Returns (adapter, via)."""
        deadline = time.monotonic() + self.ssh_timeout
        err = "no SSH address yet"
        probe = f"test -f {rq(self.state_dir + '/ready')} && echo gpr-ok"
        while True:
            inst = self._instance(iid)
            if inst is None:
                raise BackendError(f"Vast.ai instance {iid} disappeared while it started.", kind="platform")
            for via, host, port in self._endpoints(inst):
                ssh = self._ssh_at(iid, host, port)
                rc, out, e = ssh._exec(probe, 30)
                if rc == 0 and out.strip().endswith("gpr-ok"):
                    return ssh, via
                err = e.strip()[-200:] or "the onstart script has not finished"
            if time.monotonic() >= deadline:
                fix = SSHKEY_FIX if re.search(r"permission denied|publickey", err, re.I) else None
                raise BackendError(f"SSH to Vast.ai instance {iid} did not work after {self.ssh_timeout:.0f} s: {err}",
                                   kind="platform", fix=fix)
            time.sleep(self.poll_s)

    def submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None) -> RemoteRef:
        """Rent the best deal and start the job. A machine that does not start is destroyed, then the next
        best machine is tried: hosts on a marketplace fail now and then."""
        skip: set[str] = set()
        failed: list[str] = []
        while True:
            try:
                offer = self._pick_offer(spec, skip)  # nothing is rented when this raises
            except BackendError as exc:
                if not failed:
                    raise
                raise BackendError(f"{failed[-1]} {exc}", kind="platform") from exc
            try:
                return self._submit_on(offer, bundle, spec, run_id, secrets)
            except BackendError as exc:
                failed.append(str(exc))
                skip.add(self._machine(offer))
                if exc.kind != "platform" or exc.fix or "may still exist" in str(exc) or len(failed) >= self.machine_tries:
                    raise

    @staticmethod
    def _machine(row: Mapping[str, Any]) -> str:
        return str(row.get("machine_id") or row.get("id"))

    def _submit_on(self, offer: Mapping[str, Any], bundle: Bundle, spec: JobSpec, run_id: str,
                   secrets: Mapping[str, str] | None) -> RemoteRef:
        label = instance_label(run_id)
        iid: int | None = None
        try:
            iid = self._create(offer, label, spec)
            self._wait_running(iid)
            self._attach_key(iid)
            ssh, via = self._wait_ssh(iid)
            inner = ssh._submit(bundle, spec, run_id, secrets, extra_sh=self.watchdog_sh(spec), extra={
                "instance": iid, "label": label, "via": via, "gpu": str(offer["gpu_name"]),
                "usd_per_hour": round(float(offer["dph_total"]), 4)})
        except BaseException as exc:  # Ctrl-C too: a half-made instance must not keep billing
            note = ""
            try:
                target = iid if iid is not None else self._find_label(label)
                if target is not None:
                    self._destroy(target)
                    note = f" Instance {target} was destroyed."
            except Exception:
                note = (f" An instance labelled {label} may still exist and bill: run `vastai show instances`, "
                        "then `vastai destroy instance ID`.")
            if isinstance(exc, BackendError):
                raise BackendError(str(exc) + note, kind=exc.kind, fix=exc.fix or None) from exc
            raise
        return RemoteRef(backend=self.name, id=str(iid), url="https://cloud.vast.ai/instances/",
                         extra=dict(inner.extra))

    # ------------------------------------------------------- status / logs
    def _not_running(self, iid: str, inst: Mapping[str, Any]) -> str:
        actual = str(inst.get("actual_status") or "unknown").lower()
        return (f"Vast.ai instance {iid} is {actual}, not running (it stops itself after the job; the disk still "
                f"bills). To get the results: `vastai start instance {iid}`, then pull. To end all billing: cancel.")

    def status(self, ref: RemoteRef) -> RunStatus:
        inst = self._instance(ref.id)
        if inst is None:
            return RunStatus(state=RunState.unknown, message=f"Vast.ai instance {ref.id} no longer exists")
        if str(inst.get("actual_status") or "").lower() != "running":
            return RunStatus(state=RunState.unknown, message=self._not_running(ref.id, inst))
        return self._ssh_for(ref, inst).status(ref)

    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]:
        inst = self._instance(ref.id)
        if inst is None or str(inst.get("actual_status") or "").lower() != "running":
            return
        try:
            yield from self._ssh_for(ref, inst).logs(ref, follow=follow)
        except BackendError:
            if self._instance(ref.id) is None:
                return
            raise

    # --------------------------------------------------------- pull / cancel
    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]:
        inst = self._instance(ref.id)
        if inst is None:
            raise BackendError(f"Vast.ai instance {ref.id} no longer exists; its files are gone.", kind="platform")
        if str(inst.get("actual_status") or "").lower() != "running":
            raise BackendError(self._not_running(ref.id, inst), kind="platform",
                               fix=f"vastai start instance {ref.id}")
        files, finished = self._ssh_for(ref, inst)._pull(ref, Path(dest), cleanup=False)
        if finished:
            self._destroy(ref.id)
        return files

    def cancel(self, ref: RemoteRef) -> None:
        inst = self._instance(ref.id)
        if inst is None:
            return
        if str(inst.get("actual_status") or "").lower() == "running":
            try:  # let the runner write its result; the destroy below is what stops billing
                self._ssh_for(ref, inst).cancel(ref)
            except BackendError:
                pass
        self._destroy(ref.id)
