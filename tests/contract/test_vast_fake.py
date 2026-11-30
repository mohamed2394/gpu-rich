"""Contract tests for the Vast.ai adapter: a fake `vastai` CLI plus the SSH adapter's local transport.
Nothing here talks to Vast.ai or spends money; one real run passed on 2026-11-30 (see vast.py).

The fake answers like the real CLI does with `--raw`: JSON on success, and the text
`Failed with error <code>: <msg>` WITH EXIT CODE 0 on an HTTP error. On `create instance` it
runs the adapter's onstart script for real, with `sh`, in the instance's fake home.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from gpu_rich import backends, router
from gpu_rich.backends import vast as vast_mod
from gpu_rich.backends.base import Backend, BackendError
from gpu_rich.backends.vast import INSTALL_FIX, KEY_FIX, SSHKEY_FIX, VastBackend, instance_label
from gpu_rich.models import RemoteRef, RunState

from test_ssh_fake import SECRET, LocalSSH, make_bundle, spec, wait_finished, wait_until

INSTANCE_KEY = "inst-key-0f1e2d3c4b5a"  # the fake per-instance $CONTAINER_API_KEY
DIRECT_IP = "203.0.113.5"
PROXY_HOST = "ssh5.vast.ai"

OFFERS = [  # raw rows as `vastai search offers --raw` gives them; gpu_ram is in MB
    {"id": 9001, "gpu_name": "RTX 3060", "num_gpus": 1, "gpu_ram": 12288, "dph_total": 0.0712},
    {"id": 9002, "gpu_name": "RTX 4090", "num_gpus": 1, "gpu_ram": 24564, "dph_total": 0.3541},
    {"id": 9003, "gpu_name": "RTX 3060", "num_gpus": 1, "gpu_ram": 12288, "dph_total": 0.0950},
    {"id": 9004, "gpu_name": "RTX 3090", "num_gpus": 1, "gpu_ram": 24576, "dph_total": 0.1800},
    {"id": 9005, "gpu_name": "H100", "num_gpus": 1, "gpu_ram": 81559, "dph_total": 2.1000},
]


def _kill_pidfile(path: Path) -> None:
    try:
        pid = int(path.read_text())
    except (OSError, ValueError):
        return
    for target in (lambda: os.killpg(pid, signal.SIGKILL), lambda: os.kill(pid, signal.SIGKILL)):
        try:
            target()
        except (ProcessLookupError, PermissionError):
            pass


LOCAL_PUBKEY = "ssh-ed25519 AAAAlocalfake student@laptop"


class FakeVast:
    """Instances live in a dict; each one's 'disk' is a folder used as the SSH remote home."""

    def __init__(self, root: Path):
        self.root = root
        self.instances: dict[int, dict] = {}
        self.calls: list[list[str]] = []
        self.next_id = 7000001
        self.logged_in = True
        self.ssh_keys = [{"id": 1, "public_key": "ssh-ed25519 AAAAfake me@laptop"}]
        self.offers = [dict(o) for o in OFFERS]
        self.create_error: str | None = None
        self.create_leaves_partial = False
        self.ready_after = 1  # `show instance` calls before "running"
        self.final_status = "running"
        self.status_msg = ""
        self.destroy_fails = False
        self.gone_style = "null"  # how a missing instance is reported: "null" or "404"

    def home(self, iid) -> Path:
        return self.root / str(iid)

    def _row(self, iid: int) -> dict:
        inst = self.instances[iid]
        inst["seen"] += 1
        actual = inst.get("forced") or (self.final_status if inst["seen"] > self.ready_after else "loading")
        return {"id": iid, "label": inst["label"], "actual_status": actual, "intended_status": "running",
                "status_msg": self.status_msg, "image_runtype": "ssh_direc ssh_proxy", "dph_total": 0.0712,
                "public_ipaddr": DIRECT_IP + " ", "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]},
                "ssh_host": PROXY_HOST, "ssh_port": 12345}

    def _new(self, label: str, onstart: str | None) -> int:
        iid = self.next_id
        self.next_id += 1
        self.instances[iid] = {"label": label, "seen": 0}
        home = self.home(iid)
        home.mkdir(parents=True, exist_ok=True)
        if onstart is not None:  # the container runs the onstart script with its own environment
            env = dict(os.environ, HOME=str(home), CONTAINER_ID=str(iid), CONTAINER_API_KEY=INSTANCE_KEY,
                       VAST_URL="http://127.0.0.1:9")
            p = subprocess.run(["sh", "-c", onstart], cwd=home, env=env, capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, timeout=30)
            assert p.returncode == 0, p.stderr
        return iid

    def __call__(self, args: list[str], timeout: float = 120):
        self.calls.append(list(args))
        assert args[-1] == "--raw", "every call asks for JSON"
        if not self.logged_in:
            return 0, "Failed with error 401: Please log in or sign up\n", ""
        cmd = " ".join(args[:2])
        if cmd == "show user":
            return 0, json.dumps({"id": 42, "email": "student@example.edu", "credit": 12.5, "balance": 0}), ""
        if cmd == "show ssh-keys":
            return 0, json.dumps(self.ssh_keys), ""
        if cmd == "search offers":
            return 0, json.dumps(sorted(self.offers, key=lambda o: o["dph_total"])), ""
        if cmd == "show instances":
            return 0, json.dumps([self._row(i) for i in list(self.instances)]), ""
        if cmd == "create instance":
            label = args[args.index("--label") + 1]
            if self.create_error:
                if self.create_leaves_partial:
                    self._new(label, None)
                return 0, f"Failed with error 400: {self.create_error}\n", ""
            iid = self._new(label, args[args.index("--onstart-cmd") + 1])
            return 0, json.dumps({"success": True, "new_contract": iid}), ""
        iid = int(args[2])
        if cmd == "attach ssh":
            self.instances[iid].setdefault("keys", []).append(args[3])
            return 0, json.dumps({"success": True}), ""
        if cmd == "show instance":
            if iid not in self.instances:
                if self.gone_style == "404":
                    return 0, f"Failed with error 404: Instance {iid} not found\n", ""
                return 0, json.dumps({"instances": None}), ""
            return 0, json.dumps(self._row(iid)), ""
        if cmd == "destroy instance":
            if "-y" not in args:  # the real CLI asks, reads no answer and aborts, with exit code 0
                return 0, "Are you sure you want to destroy instance? [y/N] \nAborted.\n", ""
            if self.destroy_fails:
                return 0, "Failed with error 500: server error\n", ""
            if iid not in self.instances:
                return 0, f"Failed with error 404: Instance {iid} not found\n", ""
            del self.instances[iid]
            for pidfile in self.home(iid).rglob("*pid"):  # the container vanishes with its processes
                _kill_pidfile(pidfile)
            shutil.rmtree(self.home(iid), ignore_errors=True)
            return 0, json.dumps({"success": True}), ""
        return 0, f"Failed with error 400: unknown command {cmd}\n", ""


class FakeVastBackend(VastBackend):
    ready_timeout = 3.0
    ssh_timeout = 3.0
    poll_s = 0.05
    idle_minutes = 60.0
    watchdog_poll_s = 1
    state_dir = "~/.gpr-vast"
    stop_command = ""

    def __init__(self, fake: FakeVast, down: tuple[str, ...] = ()):
        self.fake = fake
        self.down = down  # SSH hosts that do not answer
        self.dialled: list[tuple[str, int]] = []
        self.stop_command = f'touch "{fake.root}/STOPPED"'

    def _vastai(self, args, timeout=120):
        return self.fake(args, timeout)

    def _ssh_at(self, iid, host, port):
        self.dialled.append((host, port))
        ssh = LocalSSH(f"vast-{iid}", self.fake.home(iid),
                       settings={"host": host, "user": "root", "port": port,
                                 "python": f"{self.state_dir}/python", "workdir": self.remote_workdir})
        if host in self.down:
            ssh._exec = lambda script, timeout: (255, "", f"ssh: connect to host {host} port {port}: timed out")
        return ssh


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path / "gpr-home"))
    for var in ("GPU_RICH_VAST_IMAGE", "GPU_RICH_VAST_DISK_GB", "GPU_RICH_VAST_MAX_USD_PER_HOUR"):
        monkeypatch.delenv(var, raising=False)
    pub = tmp_path / "id_test.pub"  # the tests never read the real ~/.ssh
    pub.write_text(LOCAL_PUBKEY + "\n")
    monkeypatch.setenv("GPU_RICH_VAST_SSH_PUBKEY", str(pub))
    f = FakeVast(tmp_path / "instances")
    yield f
    for iid in list(f.instances):  # never leave a sleeper, a watchdog or a runner behind
        for pidfile in f.home(iid).rglob("*pid"):
            _kill_pidfile(pidfile)


@pytest.fixture
def b(fake):
    return FakeVastBackend(fake)


def calls(fake, *cmd):
    return [c for c in fake.calls if tuple(c[:len(cmd)]) == cmd]


def opt(call, name):
    return call[call.index(name) + 1]


# ------------------------------------------------------------------- basics
def test_is_a_registered_backend(b):
    assert isinstance(b, Backend) and b.name == "vast"
    assert isinstance(backends.get("vast"), VastBackend)
    names = backends.names()
    assert names.index("brev") < names.index("vast") < names.index("local"), "paid, so after the free backends"


def test_instance_label():
    assert instance_label("r-abc123") == "gpr-r-abc123"
    assert instance_label("R x/y;$z") == "gpr-r-x-y-z"


# ------------------------------------------------------------------- doctor
def test_doctor_ok_says_not_verified(b):
    st = b.doctor()
    assert st.ok and st.account == "student@example.edu"
    assert "credit 12.50 USD" in st.detail and st.detail.endswith("USD.")


def test_doctor_no_api_key(fake, b):
    fake.logged_in = False
    st = b.doctor()
    assert not st.ok and st.fix == KEY_FIX and "vastai set api-key" in st.fix
    assert "Please log in" in st.detail


def test_doctor_cli_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path))
    monkeypatch.setattr(vast_mod.shutil, "which", lambda name: None)
    st = VastBackend().doctor()
    assert not st.ok and st.fix == INSTALL_FIX
    assert "pip install vastai" in st.fix and "vastai set api-key" in st.fix and "\n" not in st.fix


def test_doctor_no_ssh_key_anywhere(fake, b, monkeypatch, tmp_path):
    fake.ssh_keys = []
    monkeypatch.setenv("GPU_RICH_VAST_SSH_PUBKEY", str(tmp_path / "missing.pub"))
    st = b.doctor()
    assert not st.ok and st.fix == SSHKEY_FIX and "no SSH key" in st.detail


def test_team_account_without_account_keys_is_ready(fake, b):
    fake.ssh_keys = []  # a team API key: `vastai create ssh-key` is refused, so no account key can exist
    assert b.doctor().ok


def test_submit_attaches_the_local_key_to_the_instance(fake, b, tmp_path):
    fake.ssh_keys = []
    ref = b.submit(make_bundle(tmp_path), spec(), "r-team")
    attach = calls(fake, "attach", "ssh")
    assert len(attach) == 1 and attach[0][2] == ref.id and attach[0][3] == LOCAL_PUBKEY
    order = [" ".join(c[:2]) for c in fake.calls]
    assert order.index("create instance") < order.index("attach ssh")
    assert fake.instances[int(ref.id)]["keys"] == [LOCAL_PUBKEY]
    b.cancel(ref)


def test_quota_is_the_credit(fake, b):
    q = b.quota()
    assert q.unit == "usd" and q.remaining == 12.5
    fake.logged_in = False
    assert b.quota() is None


# ------------------------------------------------------------------- offers
def test_offers_are_paid_live_and_capped(fake, b):
    offers = b.offers()
    assert [(o.gpu, o.usd_per_hour) for o in offers] == [("RTX 3060", 0.0712), ("RTX 3090", 0.18), ("RTX 4090", 0.3541)]
    assert all(not o.free and o.usd_per_hour > 0 and o.gpu_count == 1 for o in offers)
    assert [o.vram_gb for o in offers] == [12.3, 24.6, 24.6]
    assert "H100" not in [o.gpu for o in offers], "2.10 USD per hour is above the 1.00 USD default cap"
    search = calls(fake, "search", "offers")[0]
    assert opt(search, "-o") == "dph" and opt(search, "--storage") == "30"
    query = search[-2]
    assert "num_gpus=1" in query and "dph<=1" in query and "verified=true" in query and "rented=false" in query
    assert "--type" not in search and "--bid" not in search and "-i" not in search, "on-demand only"


def test_offers_raise_when_signed_out(fake, b):
    fake.logged_in = False
    with pytest.raises(BackendError) as e:
        b.offers()
    assert e.value.kind == "auth" and e.value.fix == KEY_FIX


def test_price_cap_from_the_environment(fake, b, monkeypatch):
    monkeypatch.setenv("GPU_RICH_VAST_MAX_USD_PER_HOUR", "0.10")
    assert [o.gpu for o in b.offers()] == ["RTX 3060"]
    monkeypatch.setenv("GPU_RICH_VAST_MAX_USD_PER_HOUR", "not a number")
    assert b.max_usd_per_hour == 1.0


def test_router_never_chooses_vast_without_allow_paid_or_budget(fake, b, monkeypatch):
    monkeypatch.setattr(router.backends, "get", lambda name: b)
    job = spec(max_hours=2.0)
    no = router.plan(job, ["vast"])
    assert no.chosen is None and "pass --allow-paid or --budget" in no.candidates[0].reason
    assert no.candidates[0].est_cost_usd == pytest.approx(0.1424)
    assert router.plan(job, ["vast"], allow_paid=True).chosen == "vast"
    assert router.plan(job, ["vast"], budget_usd=1.0).chosen == "vast"
    low = router.plan(job, ["vast"], budget_usd=0.05)
    assert low.chosen is None and "above the $0.05 budget" in low.candidates[0].reason
    assert calls(fake, "create") == [], "planning never rents anything"


# --------------------------------------------------------------- happy path
def test_happy_path(tmp_path, fake, b, capsys):
    ref = b.submit(make_bundle(tmp_path), spec(max_hours=2.0), "r-abc123", secrets={"HF_TOKEN": SECRET})
    iid = 7000001
    assert ref.backend == "vast" and ref.id == str(iid)
    assert ref.extra["instance"] == iid and ref.extra["label"] == "gpr-r-abc123"
    assert ref.extra["run_dir"] == "~/.gpu-rich/runs/r-abc123" and ref.extra["via"] == "direct"
    assert ref.extra["gpu"] == "RTX 3060" and ref.extra["usd_per_hour"] == 0.0712

    (create,) = calls(fake, "create", "instance")
    assert create[2] == "9001", "the cheapest offer"
    assert opt(create, "--image") == "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime" and opt(create, "--disk") == "30"
    assert opt(create, "--label") == "gpr-r-abc123"
    assert {"--ssh", "--direct", "--cancel-unavail"} <= set(create) and "--bid_price" not in create
    onstart = opt(create, "--onstart-cmd")
    assert f"gpr-hard {2 * 3600 + 20 * 60} " in onstart, "hard limit: max_hours plus 20 minutes"
    assert b.dialled[0] == (DIRECT_IP, 40022)

    state = fake.home(iid) / ".gpr-vast"
    assert (state / "ready").is_file() and os.access(state / "stop.sh", os.X_OK)
    assert stat.S_IMODE((state / "env.sh").stat().st_mode) == 0o600, "it holds the per-instance key"
    run_dir = fake.home(iid) / ".gpu-rich" / "runs" / "r-abc123"
    hard_pid, wd_pid = int((state / "hard.pid").read_text()), int((run_dir / "watchdog.pid").read_text())
    os.kill(hard_pid, 0)  # the hard-limit sleeper runs since the container started
    os.kill(wd_pid, 0)  # the idle watchdog runs next to the job

    b2 = FakeVastBackend(fake)  # a new process
    ref2 = RemoteRef.model_validate(json.loads(ref.model_dump_json()))
    st = wait_finished(b2, ref2)
    assert st.state == RunState.succeeded and st.exit_code == 0
    lines = list(b2.logs(ref2))
    assert lines[0] == "[gpr] start" and "secret names: HF_TOKEN" in lines and lines[-1] == "[gpr] done"
    assert list(b2.logs(ref2, follow=True))[-1] == "[gpr] done"

    files = b2.pull(ref2, tmp_path / "dest")
    assert {str(p.relative_to(tmp_path / "dest")) for p in files} >= {"outputs/model.txt", "_gpr/result.json",
                                                                       "_gpr/exit_code", "_gpr/log.txt"}
    assert [c[:3] for c in calls(fake, "destroy")] == [["destroy", "instance", str(iid)]]
    assert fake.instances == {}, "pull of a finished run destroys the instance"
    for pid in (hard_pid, wd_pid):
        wait_until(lambda: subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode != 0, timeout=5)
    assert b2.status(ref2).state == RunState.unknown
    assert list(b2.logs(ref2)) == []
    assert not (fake.root / "STOPPED").exists()

    everything = json.dumps([fake.calls, ref.model_dump(mode="json")])
    assert SECRET not in everything and INSTANCE_KEY not in everything
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_gpu_vram_and_knobs_from_spec_and_environment(tmp_path, fake, b, monkeypatch):
    monkeypatch.setenv("GPU_RICH_VAST_IMAGE", "vastai/pytorch")
    monkeypatch.setenv("GPU_RICH_VAST_DISK_GB", "64")
    ref = b.submit(make_bundle(tmp_path), spec(gpu="4090", min_vram_gb=24, max_hours=5.0), "r-4090")
    (create,) = calls(fake, "create", "instance")
    assert create[2] == "9002" and opt(create, "--image") == "vastai/pytorch" and opt(create, "--disk") == "64"
    query = calls(fake, "search", "offers")[0][-2]
    assert "gpu_ram>=24" in query and "disk_space>=64" in query and "duration>=0.250" in query
    assert ref.extra["gpu"] == "RTX 4090"
    b.cancel(ref)
    assert fake.instances == {}


@pytest.mark.parametrize("kw", [{"gpu": "A100"}, {"min_vram_gb": 48}])
def test_no_fitting_offer_is_a_quota_error_and_rents_nothing(tmp_path, fake, b, kw):
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(**kw), "r-none")
    assert e.value.kind == "quota" and "1.00 USD per hour" in str(e.value)
    assert calls(fake, "create") == [] and fake.instances == {}


def test_cpu_job_is_refused(tmp_path, fake, b):
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(gpu="none"), "r-cpu")
    assert e.value.kind == "usage" and calls(fake, "create") == []


# ------------------------------------------------- failures never leave a bill
def test_no_credit_is_a_quota_error(tmp_path, fake, b):
    fake.create_error = "Your account lacks credit; see the billing page"
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-poor")
    assert e.value.kind == "quota" and "billing" in e.value.fix and fake.instances == {}


def test_failed_create_that_left_an_instance_is_destroyed_by_label(tmp_path, fake, b):
    fake.create_error = "scheduling failed"
    fake.create_leaves_partial = True
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-partial")
    assert "scheduling failed" in str(e.value) and "was destroyed" in str(e.value)
    assert fake.instances == {}


def test_never_running_destroys_the_instance(tmp_path, fake, b):
    fake.ready_after = 10**9
    b.ready_timeout = 0.3
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-slow")
    assert "not running after" in str(e.value) and "status loading" in str(e.value) and "was destroyed" in str(e.value)
    assert fake.instances == {}


def test_start_error_destroys_the_instance(tmp_path, fake, b):
    fake.ready_after = 10**9
    fake.status_msg = "Error response from daemon: pull access denied for nosuch/image"
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-broken")
    assert "could not start" in str(e.value) and "pull access denied" in str(e.value)
    assert fake.instances == {}


def test_ssh_never_comes_up_destroys_the_instance(tmp_path, fake):
    b = FakeVastBackend(fake, down=(DIRECT_IP, PROXY_HOST))
    b.ssh_timeout = 0.3
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-nossh")
    assert "SSH" in str(e.value) and "was destroyed" in str(e.value) and e.value.kind == "platform"
    assert fake.instances == {}


def test_direct_port_down_falls_back_to_the_proxy(tmp_path, fake):
    b = FakeVastBackend(fake, down=(DIRECT_IP,))
    ref = b.submit(make_bundle(tmp_path), spec(), "r-proxy")
    assert ref.extra["via"] == "proxy"
    b2 = FakeVastBackend(fake, down=(DIRECT_IP,))
    assert wait_finished(b2, ref).state == RunState.succeeded
    assert set(b2.dialled) == {(PROXY_HOST, 12345)}, "a later process goes straight to the proxy"
    b2.cancel(ref)


def test_ctrl_c_while_waiting_destroys_the_instance(tmp_path, fake, b, monkeypatch):
    def interrupt(iid):
        raise KeyboardInterrupt

    monkeypatch.setattr(b, "_wait_running", interrupt)
    with pytest.raises(KeyboardInterrupt):
        b.submit(make_bundle(tmp_path), spec(), "r-ctrlc")
    assert fake.instances == {}


def test_failed_destroy_after_failed_submit_says_so(tmp_path, fake, b):
    fake.final_status = "exited"
    fake.destroy_fails = True
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-stuck")
    assert "gpr-r-stuck may still exist and bill" in str(e.value) and "vastai destroy instance" in str(e.value)


# ------------------------------------------------------------ status results
@pytest.mark.parametrize("code,state", [(1, RunState.failed), (124, RunState.timed_out)])
def test_job_exit_code_decides_the_state(tmp_path, fake, b, code, state):
    ref = b.submit(make_bundle(tmp_path, {"stub_exit_code": code}), spec(), f"r-exit{code}")
    st = wait_finished(b, ref)
    assert st.state == state and st.exit_code == code
    b.cancel(ref)


def test_pull_unfinished_keeps_instance_then_cancel_twice(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 60}), spec(), "r-long")
    wait_until(lambda: "[gpr] start" in list(b.logs(ref)))
    assert b.status(ref).state == RunState.running
    b.pull(ref, tmp_path / "early")
    assert 7000001 in fake.instances and calls(fake, "destroy") == []
    b.cancel(ref)
    assert fake.instances == {} and len(calls(fake, "destroy")) == 1
    b.cancel(ref)  # safe twice
    assert len(calls(fake, "destroy")) == 1
    assert b.status(ref).state == RunState.unknown


def test_pull_with_failed_destroy_raises_with_the_fix(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path), spec(), "r-del")
    wait_finished(b, ref)
    fake.destroy_fails = True
    with pytest.raises(BackendError) as e:
        b.pull(ref, tmp_path / "d")
    assert e.value.fix == "vastai destroy instance 7000001" and "still bills" in str(e.value)
    assert (tmp_path / "d" / "outputs" / "model.txt").is_file(), "the files arrived before the destroy failed"
    assert (fake.home(7000001) / ".gpu-rich/runs/r-del/pulled").is_file(), "pull marker stops the idle rule"
    fake.destroy_fails = False
    b.pull(ref, tmp_path / "d2")  # a retry still works and then destroys
    assert fake.instances == {}


@pytest.mark.parametrize("gone_style", ["null", "404"])
def test_missing_instance(tmp_path, fake, b, gone_style):
    fake.gone_style = gone_style
    ref = RemoteRef(backend="vast", id="123", extra={"instance": 123, "run_dir": "~/.gpu-rich/runs/x"})
    assert b.status(ref).state == RunState.unknown
    assert list(b.logs(ref)) == []
    with pytest.raises(BackendError):
        b.pull(ref, tmp_path / "x")
    b.cancel(ref)
    assert calls(fake, "destroy") == []


def test_self_stopped_instance_says_how_to_get_the_results(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path), spec(), "r-stopped")
    wait_finished(b, ref)
    fake.instances[7000001]["forced"] = "exited"
    st = b.status(ref)
    assert st.state == RunState.unknown and "vastai start instance 7000001" in st.message
    assert "disk still bills" in st.message
    with pytest.raises(BackendError) as e:
        b.pull(ref, tmp_path / "x")
    assert e.value.fix == "vastai start instance 7000001"
    assert 7000001 in fake.instances, "a refused pull destroys nothing"
    b.dialled.clear()
    b.cancel(ref)
    assert fake.instances == {} and b.dialled == [], "cancel destroys a stopped instance without SSH"


def test_expired_key_in_the_middle_of_a_run(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 60}), spec(), "r-expired")
    fake.logged_in = False
    for call in (lambda: b.status(ref), lambda: list(b.logs(ref)), lambda: b.pull(ref, tmp_path / "x"),
                 lambda: b.cancel(ref)):
        with pytest.raises(BackendError) as e:
            call()
        assert e.value.kind == "auth" and e.value.fix == KEY_FIX
    fake.logged_in = True
    b.cancel(ref)
    assert fake.instances == {}


# ---------------------------------------------------------- the real CLI call
def test_real_cli_call_shape_and_exit_zero_errors(monkeypatch):
    seen = {}
    answer = {"out": json.dumps({"id": 42, "email": "a@b.c", "credit": 3})}

    def fake_run(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return subprocess.CompletedProcess(argv, 0, answer["out"], "")

    monkeypatch.setattr(vast_mod.shutil, "which", lambda name: "/usr/local/bin/" + name)
    monkeypatch.setattr(vast_mod.subprocess, "run", fake_run)
    assert VastBackend().quota().remaining == 3.0
    assert seen["argv"] == ["/usr/local/bin/vastai", "show", "user", "--raw"]
    assert seen["kw"]["stdin"] == subprocess.DEVNULL and seen["kw"]["timeout"] == 60
    answer["out"] = "Failed with error 502: Bad Gateway\n"  # the real CLI exits 0 here
    with pytest.raises(BackendError) as e:
        VastBackend()._json(["show", "instances"])
    assert e.value.kind == "platform" and "502" in str(e.value)


def test_ssh_uses_one_known_hosts_file_per_instance(fake):
    ssh = VastBackend()._ssh_at(77, "198.51.100.7", 41000)
    opts = ssh._opts()
    known = Path(os.environ["GPU_RICH_HOME"]) / "vast" / "known_hosts-77"
    assert f'UserKnownHostsFile="{known}"' in opts and "User=root" in opts and "Port=41000" in opts
    assert ssh._python == "/root/.gpr-vast/python"


def test_endpoints_follow_the_ssh_url_rule():
    row = {"public_ipaddr": "1.2.3.4", "ports": {"22/tcp": [{"HostPort": "555"}]}, "ssh_host": "ssh9.vast.ai",
           "ssh_port": 100, "image_runtype": "jupyter_direc ssh_direc ssh_proxy"}
    assert VastBackend._endpoints(row) == [("direct", "1.2.3.4", 555), ("proxy", "ssh9.vast.ai", 101)]
    assert VastBackend._endpoints({"ssh_host": "ssh9.vast.ai", "ssh_port": 100}) == [("proxy", "ssh9.vast.ai", 100)]
    assert VastBackend._endpoints({"ports": None}) == []


# ------------------------------------------------------------- the self-stop
class _Api(BaseHTTPRequestHandler):
    def do_PUT(self):  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.seen.append((self.path, self.headers.get("Authorization"), json.loads(body)))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"success": true}')

    def log_message(self, *args):
        pass


def test_onstart_script_has_valid_syntax_and_no_secret(b):
    sh = VastBackend().onstart_sh(spec(max_hours=1.0))
    assert subprocess.run(["sh", "-n"], input=sh, text=True).returncode == 0
    assert "s=/root/.gpr-vast\n" in sh and f"gpr-hard {3600 + 1200} " in sh
    assert "@" not in sh.replace("$@", ""), "every placeholder was replaced"
    assert VastBackend().stop_command == "sh /root/.gpr-vast/stop.sh"
    assert VastBackend.idle_minutes == 20 and VastBackend.hard_extra_minutes == 20
    full = "d=/tmp/x\npy=python3\n" + b.watchdog_sh(spec(max_hours=1.0))
    assert subprocess.run(["sh", "-n"], input=full, text=True).returncode == 0


def test_hard_limit_stops_the_instance_through_the_cli_and_the_api(tmp_path):
    """Runs the real onstart script: a fake `vastai` executable on PATH and a local HTTP server as the API."""
    server = HTTPServer(("127.0.0.1", 0), _Api)
    server.seen = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home, bindir = tmp_path / "home", tmp_path / "bin"
    home.mkdir()
    bindir.mkdir()
    cli_log = tmp_path / "cli.log"
    (bindir / "vastai").write_text(f'#!/bin/sh\necho "$* key=$VAST_API_KEY" >> "{cli_log}"\n')
    (bindir / "vastai").chmod(0o755)
    be = VastBackend()
    be.state_dir = "~/.gpr-vast"
    be.hard_extra_minutes = 1 / 60  # with max_hours=0: a hard limit of one second
    env = dict(os.environ, HOME=str(home), PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}",
               CONTAINER_ID="4242", CONTAINER_API_KEY=INSTANCE_KEY,
               VAST_URL=f"http://127.0.0.1:{server.server_address[1]}")
    try:
        p = subprocess.run(["sh", "-c", be.onstart_sh(spec(max_hours=0.0))], cwd=home, env=env,
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
        assert p.returncode == 0, p.stderr
        wait_until(lambda: server.seen, timeout=15)
    finally:
        _kill_pidfile(home / ".gpr-vast" / "hard.pid")
        server.shutdown()
    assert server.seen == [("/api/v0/instances/4242/", f"Bearer {INSTANCE_KEY}", {"state": "stopped"})]
    assert cli_log.read_text().strip() == f"stop instance 4242 key={INSTANCE_KEY}"
    log = (home / ".gpr-vast" / "hard.log").read_text()
    assert "stopping instance 4242" in log and "the API answered 200" in log and INSTANCE_KEY not in log
    # the wrapper gives SSH sessions the container's environment
    out = subprocess.run([str(home / ".gpr-vast" / "python"), "-c", "import os; print(os.environ['CONTAINER_ID'])"],
                         env={"PATH": os.environ["PATH"]}, capture_output=True, text=True)
    assert out.stdout.strip() == "4242"


def test_idle_watchdog_stops_a_forgotten_instance(tmp_path, fake):
    b = FakeVastBackend(fake)
    b.idle_minutes = 1 / 60  # one second
    ref = b.submit(make_bundle(tmp_path), spec(), "r-forgot")
    wait_finished(b, ref)
    wait_until(lambda: (fake.root / "STOPPED").exists(), timeout=10)
    log = (fake.home(7000001) / ".gpu-rich/runs/r-forgot/watchdog.log").read_text()
    assert "nobody pulled" in log
    b.cancel(ref)


# ---------------------------------------------------------------- best deal
MARKET = [  # prices and DLPerf scores close to the real market on 2026-11-30
    {"id": 1, "gpu_name": "Quadro P2000", "num_gpus": 1, "gpu_ram": 5120, "dph_total": 0.038, "dlperf": 1.0},
    {"id": 2, "gpu_name": "RTX 3060", "num_gpus": 1, "gpu_ram": 12288, "dph_total": 0.066, "dlperf": 12.3},
    {"id": 3, "gpu_name": "RTX A4000", "num_gpus": 1, "gpu_ram": 16376, "dph_total": 0.092, "dlperf": 21.2},
    {"id": 4, "gpu_name": "Tesla P40", "num_gpus": 1, "gpu_ram": 23040, "dph_total": 0.080, "dlperf": 3.0},
    {"id": 5, "gpu_name": "RTX 5060 Ti", "num_gpus": 1, "gpu_ram": 16311, "dph_total": 0.092, "dlperf": 38.3},
    {"id": 6, "gpu_name": "Tesla T4", "num_gpus": 1, "gpu_ram": 15360, "dph_total": 0.147, "dlperf": 4.3},
]


def test_named_gpu_is_a_floor_the_cheapest_equal_or_better_machine_wins(fake, b):
    fake.offers = [dict(o) for o in MARKET]
    row = b._pick_offer(spec(gpu="T4"))
    # the P40 is cheaper but slower than a T4; the A4000 and the 5060 Ti cost the same, the faster one wins
    assert (row["gpu_name"], row["dph_total"]) == ("RTX 5060 Ti", 0.092)
    [offer] = b.offers_for(spec(gpu="T4"))
    assert (offer.gpu, offer.stands_in_for, offer.usd_per_hour) == ("RTX 5060 Ti", "T4", 0.092)


def test_named_gpu_wins_when_it_is_the_cheapest(fake, b):
    fake.offers = [dict(o) for o in MARKET]
    [offer] = b.offers_for(spec(gpu="3060"))
    assert (offer.gpu, offer.stands_in_for) == ("RTX 3060", None)


def test_exact_gpu_setting_keeps_the_named_model(fake, b, monkeypatch):
    fake.offers = [dict(o) for o in MARKET]
    monkeypatch.setenv("GPU_RICH_VAST_EXACT_GPU", "1")
    assert b._pick_offer(spec(gpu="T4"))["gpu_name"] == "Tesla T4"


def test_job_without_gpu_name_skips_machines_slower_than_a_t4(fake, b):
    fake.offers = [dict(o) for o in MARKET]
    assert b._pick_offer(spec())["gpu_name"] == "RTX 3060"


def test_named_gpu_that_is_not_listed_uses_the_known_floor(fake, b):
    fake.offers = [dict(o) for o in MARKET if o["gpu_name"] != "Tesla T4"]
    assert b._pick_offer(spec(gpu="T4"))["gpu_name"] == "RTX 5060 Ti"
    with pytest.raises(BackendError):
        b._pick_offer(spec(gpu="H100"))


def test_router_accepts_a_stand_in_and_names_it(fake, b, monkeypatch):
    from gpu_rich import router
    fake.offers = [dict(o) for o in MARKET]
    monkeypatch.setattr(router.backends, "get", lambda name: b)
    c = router._evaluate("vast", spec(gpu="T4", max_hours=0.5), allow_paid=True, budget_usd=None, forced=True)
    assert c.ok and c.offer.gpu == "RTX 5060 Ti" and "in place of T4" in c.reason and c.est_cost_usd == 0.046


def test_pull_log_with_the_word_error_is_not_a_start_failure(tmp_path, fake, b):
    fake.status_msg = "#7 6.3 Selecting previously unselected package liberror-perl.\n#7 6.4 Unpacking ..."
    ref = b.submit(make_bundle(tmp_path), spec(), "r-pull")
    assert ref.backend == "vast"
    b.cancel(ref)


def test_destroy_passes_the_confirmation_flag(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path), spec(), "r-yes")
    b.cancel(ref)
    assert "-y" in calls(fake, "destroy")[0] and fake.instances == {}


def test_machine_that_does_not_start_is_replaced_by_the_next_best(tmp_path, fake):
    fake.offers = [dict(o, machine_id=100 + o["id"]) for o in MARKET]
    b = FakeVastBackend(fake)
    real, tried = b._wait_ssh, []

    def flaky(iid):
        tried.append(iid)
        if len(tried) == 1:
            raise BackendError(f"SSH to Vast.ai instance {iid} did not work after 300 s: refused", kind="platform")
        return real(iid)

    b._wait_ssh = flaky
    ref = b.submit(make_bundle(tmp_path), spec(gpu="T4"), "r-flaky")
    assert len(tried) == 2 and tried[0] not in fake.instances, "the first machine is destroyed"
    assert ref.extra["gpu"] == "RTX A4000", "the 5060 Ti failed; the next best deal is the A4000"
    b.cancel(ref)
    assert fake.instances == {}


def test_three_machines_that_do_not_start_end_the_run(tmp_path, fake):
    b = FakeVastBackend(fake, down=(DIRECT_IP, PROXY_HOST))
    b.ssh_timeout = 0.2
    fake.offers = [dict(o, machine_id=100 + o["id"]) for o in MARKET]
    with pytest.raises(BackendError):
        b.submit(make_bundle(tmp_path), spec(), "r-three")
    assert len(calls(fake, "create")) == 3 and fake.instances == {}
