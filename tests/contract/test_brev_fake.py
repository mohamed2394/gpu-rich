"""Contract tests for the Brev adapter: a fake `brev` CLI plus the SSH adapter's local transport.
Nothing here talks to Brev; the adapter is NOT yet verified on the real platform."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpu_rich.backends import brev as brev_mod
from gpu_rich.backends.base import Backend, BackendError
from gpu_rich.backends.brev import WATCHDOG_SH, BrevBackend, instance_name
from gpu_rich.models import RemoteRef, RunState

from test_ssh_fake import SECRET, LocalSSH, make_bundle, spec, wait_finished, wait_until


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


class FakeBrev:
    """Instances live in a dict; each one's 'disk' is a folder used as the SSH remote home."""

    def __init__(self, root: Path):
        self.root = root
        self.instances: dict[str, dict] = {}
        self.calls: list[list[str]] = []
        self.create_rc = 0
        self.create_leaves_partial = False
        self.ready_after = 1  # `brev ls` calls before RUNNING
        self.final_status = "RUNNING"
        self.logged_in = True
        self.delete_fails = False

    def home(self, name: str) -> Path:
        return self.root / name

    def __call__(self, args: list[str], timeout: float = 120):
        self.calls.append(list(args))
        cmd = args[0]
        if cmd == "ls":
            if not self.logged_in:
                return 1, "", "you are not logged in, please run `brev login`"
            out = []
            for name, inst in self.instances.items():
                inst["seen"] += 1
                st = self.final_status if inst["seen"] > self.ready_after else "DEPLOYING"
                inst["status"] = inst.get("forced") or st
                out.append({"name": name, "id": "id-" + name, "status": inst["status"],
                            "shell_status": "READY" if inst["status"] == "RUNNING" else "NOT READY",
                            "build_status": "COMPLETED", "gpu": inst["gpu"]})
            return 0, json.dumps(out), ""
        if cmd == "create":
            name = args[1]
            gpu = args[args.index("--gpu-name") + 1]
            if self.create_rc != 0:
                if self.create_leaves_partial:
                    self.instances[name] = {"gpu": gpu, "seen": 0}
                return self.create_rc, "", "no capacity for T4"
            self.instances[name] = {"gpu": gpu, "seen": 0}
            self.home(name).mkdir(parents=True, exist_ok=True)
            return 0, name + "\n", ""
        if cmd == "refresh":
            return 0, "", ""
        if cmd == "delete":
            name = args[1]
            if self.delete_fails:
                return 1, "", "server error"
            if name not in self.instances:
                return 1, "", f"instance {name} not found"
            del self.instances[name]
            for pidfile in self.home(name).rglob("*pid"):  # the VM vanishes with its processes
                _kill_pidfile(pidfile)
            shutil.rmtree(self.home(name), ignore_errors=True)
            return 0, "", ""
        return 1, "", f"unknown command {cmd}"


class FakeBrevBackend(BrevBackend):
    ready_timeout = 3.0
    ssh_timeout = 2.0
    poll_s = 0.05
    idle_minutes = 60.0
    watchdog_poll_s = 1
    remote_python = sys.executable

    def __init__(self, fake: FakeBrev, ssh_down: bool = False):
        self.fake = fake
        self.ssh_down = ssh_down
        self.shutdown_command = f'touch "{fake.root}/SHUTDOWN"'

    def _brev(self, args, timeout=120):
        return self.fake(args, timeout)

    def _ssh_for(self, name):
        ssh = LocalSSH(name, self.fake.home(name),
                       settings={"host": name, "python": self.remote_python, "workdir": self.remote_workdir})
        if self.ssh_down:
            ssh._exec = lambda script, timeout: (255, "", "ssh: Could not resolve hostname " + name)
        return ssh


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path / "gpr-home"))
    f = FakeBrev(tmp_path / "instances")
    yield f
    for name in list(f.instances):  # never leave a watchdog or runner behind
        for pidfile in f.home(name).rglob("*pid"):
            _kill_pidfile(pidfile)


@pytest.fixture
def b(fake):
    return FakeBrevBackend(fake)


def creates(fake):
    return [c for c in fake.calls if c[0] == "create"]


def deletes(fake):
    return [c for c in fake.calls if c[0] == "delete"]


# ------------------------------------------------------------------- basics
def test_is_a_backend_and_offers(b):
    assert isinstance(b, Backend) and b.name == "brev"
    offers = b.offers()
    assert [o.gpu for o in offers][:2] == ["T4", "L4"] and len(offers) >= 3
    assert all(not o.free and o.usd_per_hour > 0 and "Brev credits" in o.note for o in offers)
    assert all(brev_mod.PRICES_AS_OF in o.note for o in offers)
    assert b.quota() is None


def test_instance_name():
    assert instance_name("r-abc123") == "gpr-r-abc123"
    assert instance_name("R x/y;$z") == "gpr-r-x-y-z"


def test_happy_path(tmp_path, fake, b, capsys):
    ref = b.submit(make_bundle(tmp_path), spec(), "r-abc123", secrets={"HF_TOKEN": SECRET})
    name = "gpr-r-abc123"
    assert ref.backend == "brev" and ref.id == name
    assert ref.extra["instance"] == name and ref.extra["run_dir"] == "~/.gpu-rich/runs/r-abc123"
    assert creates(fake) == [["create", name, "--gpu-name", "T4", "--detached"]]
    assert ["refresh"] in fake.calls
    run_dir = fake.home(name) / ".gpu-rich" / "runs" / "r-abc123"
    wd_pid = int((run_dir / "watchdog.pid").read_text())
    os.kill(wd_pid, 0)  # the watchdog runs next to the job

    b2 = FakeBrevBackend(fake)  # a new process
    ref2 = RemoteRef.model_validate(json.loads(ref.model_dump_json()))
    st = wait_finished(b2, ref2)
    assert st.state == RunState.succeeded and st.exit_code == 0
    lines = list(b2.logs(ref2))
    assert "secret names: HF_TOKEN" in lines and lines[-1] == "[gpr] done"

    files = b2.pull(ref2, tmp_path / "dest")
    assert {str(p.relative_to(tmp_path / "dest")) for p in files} >= {"outputs/model.txt", "_gpr/result.json", "_gpr/log.txt"}
    assert deletes(fake) == [["delete", name]], "pull of a finished run deletes the instance"
    assert name not in fake.instances
    wait_until(lambda: subprocess.run(["kill", "-0", str(wd_pid)], capture_output=True).returncode != 0, timeout=5)
    assert b2.status(ref2).state == RunState.unknown
    assert list(b2.logs(ref2)) == []
    assert not (fake.root / "SHUTDOWN").exists()
    assert SECRET not in json.dumps([fake.calls, ref.model_dump(mode="json")])
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_gpu_and_vram_from_spec(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path), spec(gpu="L4", min_vram_gb=20), "r-l4")
    assert creates(fake)[0] == ["create", "gpr-r-l4", "--gpu-name", "L4", "--detached", "--min-vram", "20"]
    wait_finished(b, ref)
    b.cancel(ref)


@pytest.mark.parametrize("partial", [False, True])
def test_create_fails_leaves_no_instance(tmp_path, fake, b, partial):
    fake.create_rc = 1
    fake.create_leaves_partial = partial
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-nocap")
    assert "no capacity" in str(e.value)
    assert fake.instances == {}


def test_never_ready_deletes_the_instance(tmp_path, fake, b):
    fake.ready_after = 10**9
    b.ready_timeout = 0.3
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-slow")
    assert "not ready" in str(e.value) and "was deleted" in str(e.value)
    assert fake.instances == {} and deletes(fake) == [["delete", "gpr-r-slow"]]


def test_build_failure_deletes_the_instance(tmp_path, fake, b):
    fake.final_status = "FAILURE"
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-broken")
    assert "could not start" in str(e.value)
    assert fake.instances == {}


def test_ssh_never_comes_up_deletes_the_instance(tmp_path, fake):
    b = FakeBrevBackend(fake, ssh_down=True)
    b.ssh_timeout = 0.3
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-nossh")
    assert "SSH" in str(e.value) and "was deleted" in str(e.value) and e.value.kind == "platform"
    assert fake.instances == {}


def test_ctrl_c_while_waiting_deletes_the_instance(tmp_path, fake, b, monkeypatch):
    def interrupt(name):
        raise KeyboardInterrupt

    monkeypatch.setattr(b, "_wait_ready", interrupt)
    with pytest.raises(KeyboardInterrupt):
        b.submit(make_bundle(tmp_path), spec(), "r-ctrlc")
    assert fake.instances == {}


def test_failed_delete_after_failed_submit_says_so(tmp_path, fake, b):
    fake.final_status = "FAILURE"
    fake.delete_fails = True
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-stuck")
    assert "brev delete gpr-r-stuck" in str(e.value)


def test_pull_unfinished_keeps_instance_then_cancel_twice(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 60}), spec(), "r-long")
    wait_until(lambda: "[gpr] start" in list(b.logs(ref)))
    assert b.status(ref).state == RunState.running
    b.pull(ref, tmp_path / "early")
    assert "gpr-r-long" in fake.instances and deletes(fake) == []
    b.cancel(ref)
    assert fake.instances == {} and deletes(fake) == [["delete", "gpr-r-long"]]
    b.cancel(ref)  # safe twice
    assert b.status(ref).state == RunState.unknown


def test_pull_with_failed_delete_raises_with_the_fix(tmp_path, fake, b):
    ref = b.submit(make_bundle(tmp_path), spec(), "r-del")
    wait_finished(b, ref)
    fake.delete_fails = True
    with pytest.raises(BackendError) as e:
        b.pull(ref, tmp_path / "d")
    assert e.value.fix == "brev delete gpr-r-del" and "still bills" in str(e.value)
    assert (tmp_path / "d" / "outputs" / "model.txt").is_file(), "the files arrived before the delete failed"
    run_dir = fake.home("gpr-r-del") / ".gpu-rich" / "runs" / "r-del"
    assert (run_dir / "pulled").is_file(), "pull marker stops the idle shutdown"
    fake.delete_fails = False
    b.pull(ref, tmp_path / "d2")  # a retry still works and then deletes
    assert fake.instances == {}


def test_status_of_stopped_or_missing_instance(tmp_path, fake, b):
    ref = RemoteRef(backend="brev", id="gpr-gone", extra={"instance": "gpr-gone", "run_dir": "~/.gpu-rich/runs/x"})
    assert b.status(ref).state == RunState.unknown
    with pytest.raises(BackendError):
        b.pull(ref, tmp_path / "x")
    fake.instances["gpr-gone"] = {"gpu": "T4", "seen": 5, "forced": "STOPPED"}
    st = b.status(ref)
    assert st.state == RunState.unknown and "STOPPED" in st.message


# ------------------------------------------------------------------- doctor
def test_doctor_ok_says_not_verified(b):
    st = b.doctor()
    assert st.ok and "not yet verified by a real run" in st.detail


def test_doctor_not_logged_in(fake, b):
    fake.logged_in = False
    st = b.doctor()
    assert not st.ok and st.fix == "Run `brev login`"


def test_doctor_cli_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path))
    monkeypatch.setattr(brev_mod.shutil, "which", lambda name: None)
    st = BrevBackend().doctor()
    assert not st.ok and "docs.nvidia.com/brev" in st.fix and "brev login" in st.fix


def test_real_cli_call_shape(monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return subprocess.CompletedProcess(argv, 0, "[]", "")

    monkeypatch.setattr(brev_mod.shutil, "which", lambda name: "/usr/local/bin/brev")
    monkeypatch.setattr(brev_mod.subprocess, "run", fake_run)
    assert BrevBackend()._instances() == []
    assert seen["argv"] == ["/usr/local/bin/brev", "ls", "--json"]
    assert seen["kw"]["stdin"] == subprocess.DEVNULL and seen["kw"]["timeout"] == 60


# ----------------------------------------------------------------- watchdog
def test_watchdog_script_content(b):
    sh = b.watchdog_sh(spec(max_hours=2.0))
    assert subprocess.run(["sh", "-n"], input=WATCHDOG_SH, text=True).returncode == 0
    full = 'd=/tmp/x\npy=python3\n' + sh
    assert subprocess.run(["sh", "-n"], input=full, text=True).returncode == 0
    words = shlex.split(sh.split("setsid nohup ", 1)[1].split("<", 1)[0])
    assert words[0] == "sh" and words[1] == "$d/watchdog.sh"
    idle, hard = int(words[3]), int(words[4])
    assert idle == 60 * 60 and hard == 2 * 3600 + 20 * 60
    assert words[6] == b.shutdown_command
    assert BrevBackend.shutdown_command == "sudo -n shutdown -h now"
    assert BrevBackend.idle_minutes == 20 and BrevBackend.hard_extra_minutes == 20


def _run_watchdog(tmp_path, d: Path, idle, hard, timeout=15):
    script = tmp_path / "watchdog.sh"
    script.write_text(WATCHDOG_SH)
    fired = tmp_path / "fired"
    t0 = time.time()
    p = subprocess.run(["sh", str(script), str(d), str(idle), str(hard), "0.2", f'touch "{fired}"'],
                       capture_output=True, text=True, timeout=timeout)
    return fired.exists(), p.stdout, time.time() - t0


def test_watchdog_fires_when_the_job_ended_and_nobody_pulled(tmp_path):
    d = tmp_path / "run dir"
    (d / "out" / "_gpr").mkdir(parents=True)
    (d / "out" / "_gpr" / "exit_code").write_text("0")
    fired, out, took = _run_watchdog(tmp_path, d, idle=1, hard=60)
    assert fired and "nobody pulled" in out and took < 5


def test_watchdog_fires_when_the_runner_died_without_result(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "pid").write_text("999999")
    fired, out, _ = _run_watchdog(tmp_path, d, idle=1, hard=60)
    assert fired and "nobody pulled" in out


def test_watchdog_pull_marker_stops_the_idle_rule_but_not_the_hard_limit(tmp_path):
    d = tmp_path / "run"
    (d / "out" / "_gpr").mkdir(parents=True)
    (d / "out" / "_gpr" / "exit_code").write_text("0")
    (d / "pulled").write_text("")
    fired, out, took = _run_watchdog(tmp_path, d, idle=1, hard=3)
    assert fired and "hard limit" in out and "nobody pulled" not in out and took >= 2.5


def test_watchdog_hard_limit_while_the_job_still_runs(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    job = subprocess.Popen(["sleep", "30"])
    try:
        (d / "pid").write_text(str(job.pid))
        fired, out, took = _run_watchdog(tmp_path, d, idle=1, hard=2)
        assert fired and "hard limit" in out and took >= 1.5
    finally:
        job.kill()
        job.wait()


def test_watchdog_fires_on_a_real_instance_after_the_job(tmp_path, fake):
    b = FakeBrevBackend(fake)
    b.idle_minutes = 1 / 60  # one second
    ref = b.submit(make_bundle(tmp_path), spec(), "r-forgot")
    wait_finished(b, ref)
    wait_until(lambda: (fake.root / "SHUTDOWN").exists(), timeout=10)
    log = (fake.home("gpr-r-forgot") / ".gpu-rich/runs/r-forgot/watchdog.log").read_text()
    assert "nobody pulled" in log
