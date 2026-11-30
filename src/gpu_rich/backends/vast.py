"""The `vast` backend: one Vast.ai instance per run, driven by the `vastai` CLI, used over SSH.

STATUS: NOT YET VERIFIED ON THE REAL PLATFORM. Every command below comes from the Vast.ai
docs and the vast-cli source; the tests run the same code against a fake `vastai` and a
local SSH transport. Nobody rented an instance to check it.

Flow of one run:
  1. `vastai search offers '<query>' -o dph --raw`: the cheapest on-demand offer that fits.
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
INSTALL_FIX = f"Run `pip install vastai`, then `vastai set api-key YOUR_KEY` (make the key at {KEYS_URL})"
KEY_FIX = f"Run `vastai set api-key YOUR_KEY` (make the key at {KEYS_URL})"
SSHKEY_FIX = ('Run `vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"` '
              "(make the key first with `ssh-keygen -t ed25519` when you have none)")
SSH_FIX = "Install the OpenSSH client (ssh and scp)"

_AUTH_RE = re.compile(r"\b401\b|\b403\b|log ?in|sign up|unauthori[sz]ed|invalid user key|api[ _-]?key|session expired",
                      re.I)
_MONEY_RE = re.compile(r"credit|balance|insufficient|payment|billing", re.I)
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
    idle_minutes = 20.0
    hard_extra_minutes = 20.0
    watchdog_poll_s = 30
    search_limit = 100
    state_dir = "/root/.gpr-vast"  # files the onstart script writes inside the container
    remote_workdir = "~/.gpu-rich"

    @property
    def image(self) -> str:
        return os.environ.get("GPU_RICH_VAST_IMAGE") or "pytorch/pytorch"

    @property
    def disk_gb(self) -> float:
        return _env_float("GPU_RICH_VAST_DISK_GB", 30.0)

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

    def _known_hosts(self, iid: int | str) -> Path:
        from .. import store

        return store.home() / "vast" / f"known_hosts-{iid}"

    def _destroy(self, iid: int | str) -> None:
        """`vastai destroy instance`; an instance that is already gone counts as success."""
        data, _text = self._call(["destroy", "instance", str(iid)], timeout=180)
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
            if not keys:
                return AuthState(ok=False, account=user.get("email"), fix=SSHKEY_FIX,
                                 detail="Your Vast.ai account has no SSH key, so gpu-rich cannot reach an instance.")
        except BackendError as exc:
            return AuthState(ok=False, detail=str(exc), fix=exc.fix or KEY_FIX)
        credit = user.get("credit")
        money = f"; credit {float(credit):.2f} USD" if isinstance(credit, (int, float)) else ""
        return AuthState(ok=True, account=user.get("email"),
                         detail=f"Vast.ai CLI signed in{money}; not yet verified by a real run.")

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

    def offers(self) -> list[Offer]:
        """The cheapest live offer for each GPU model. Raises when the search fails (not signed in)."""
        best: dict[str, dict[str, Any]] = {}
        for row in self._search():
            best.setdefault(str(row["gpu_name"]), row)
        return [Offer(backend=self.name, gpu=g, gpu_count=1, vram_gb=self._vram_gb(r),
                      usd_per_hour=round(float(r["dph_total"]), 4), free=False, accelerator_id=g,
                      note=f"cheapest live Vast.ai offer with {self.disk_gb:g} GB disk; the price can change; "
                           "internet traffic is extra; billed to your Vast.ai credit")
                for g, r in list(best.items())[:12]]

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

    def _pick_offer(self, spec: JobSpec) -> dict[str, Any]:
        want = (spec.gpu or "").lower()
        if want in ("none", "cpu"):
            raise BackendError("The vast backend rents GPU machines only.", kind="usage")
        for row in self._search(spec):
            vram = self._vram_gb(row)
            if want and want not in str(row["gpu_name"]).lower():
                continue
            if spec.min_vram_gb and vram is not None and vram < spec.min_vram_gb:
                continue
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
                if "error" in note.lower() or actual in ("exited", "offline") \
                        or str(inst.get("intended_status") or "").lower() == "stopped":
                    raise BackendError(f"Vast.ai could not start instance {iid} ({last}).", kind="platform")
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
        label = instance_label(run_id)
        offer = self._pick_offer(spec)  # nothing is rented yet when this raises
        iid: int | None = None
        try:
            iid = self._create(offer, label, spec)
            self._wait_running(iid)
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
