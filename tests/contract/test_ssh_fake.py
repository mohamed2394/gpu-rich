"""Contract tests for the SSH adapter. No network: a LOCAL transport runs every remote
shell script for real with `sh -c` in a temporary "remote home" and copies files with shutil."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from gpu_rich import backends
from gpu_rich.backends import ssh as ssh_mod
from gpu_rich.backends.base import Backend, BackendError
from gpu_rich.backends.ssh import SSHBackend
from gpu_rich.models import Bundle, JobSpec, RemoteRef, RunState

SECRET = "sk-very-secret-value-0123456789"

STUB_RUNNER = r'''
import argparse, json, os, signal, sys, time
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir")
p.add_argument("--out-dir")
p.add_argument("--secrets-file")
a = p.parse_args()
with open(os.path.join(a.bundle_dir, "manifest.json")) as f:
    m = json.load(f)
gpr = os.path.join(a.out_dir, "_gpr")

def finish(code):
    os.makedirs(os.path.join(a.out_dir, "outputs"), exist_ok=True)
    os.makedirs(gpr, exist_ok=True)
    with open(os.path.join(a.out_dir, "outputs", "model.txt"), "w") as f:
        f.write("weights\n")
    with open(os.path.join(gpr, "result.json"), "w") as f:
        json.dump({"exit_code": code}, f)
    with open(os.path.join(gpr, "exit_code"), "w") as f:
        f.write(str(code))
    print("[gpr] exit_code=%d" % code, flush=True)
    print("[gpr] done", flush=True)
    sys.exit(code)

if m.get("stub_ignore_term"):
    signal.signal(signal.SIGTERM, lambda *_: None)
else:
    signal.signal(signal.SIGTERM, lambda *_: finish(143))
print("[gpr] start", flush=True)
names = []
if a.secrets_file:
    print("secrets mode %o" % (os.stat(a.secrets_file).st_mode & 0o777), flush=True)
    with open(a.secrets_file) as f:
        names = sorted(json.load(f))
    os.remove(a.secrets_file)
print("secret names: " + ",".join(names), flush=True)
print("train present: %s" % os.path.isfile(os.path.join(a.bundle_dir, "job", "train.py")), flush=True)
print("héllo ünicode", flush=True)
print("stderr line", file=sys.stderr, flush=True)
for i in range(int(m.get("stub_lines", 0))):
    print("line %d" % i, flush=True)
    time.sleep(float(m.get("stub_line_sleep", 0)))
end = time.time() + float(m.get("stub_sleep", 0))
while time.time() < end:
    time.sleep(0.05)
finish(int(m.get("stub_exit_code", 0)))
'''


def make_bundle(tmp_path: Path, manifest: dict | None = None) -> Bundle:
    files = {
        "manifest.json": json.dumps({"schema": 1, "kind": "script", "entry": "job/train.py", **(manifest or {})}),
        "runner.py": STUB_RUNNER,
        "job/train.py": "print('training')\n",
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    data = buf.getvalue()
    path = tmp_path / f"bundle-{hashlib.sha1(data).hexdigest()[:8]}.tar.gz"
    path.write_bytes(data)
    return Bundle(path=path, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), manifest={"schema": 1})


def spec(**kw) -> JobSpec:
    return JobSpec(source=Path("train.py"), kind="script", **kw)


class LocalSSH(SSHBackend):
    """The adapter with a local transport: same scripts, run by `sh -c` in a fake remote home."""

    poll_interval = 0.1
    cancel_wait = 5.0

    def __init__(self, host_name, remote_home: Path, settings=None, path_prefix: Path | None = None):
        super().__init__(host_name, settings=settings)
        self.remote_home = Path(remote_home)
        self.remote_home.mkdir(parents=True, exist_ok=True)
        self.path_prefix = path_prefix
        self.scripts: list[str] = []
        self.copies: list[tuple[str, str]] = []

    def _ssh_available(self) -> bool:
        return True

    def _env(self):
        env = dict(os.environ, HOME=str(self.remote_home))
        if self.path_prefix:
            env["PATH"] = f"{self.path_prefix}{os.pathsep}{env['PATH']}"
        return env

    def _exec(self, script, timeout):
        self.scripts.append(script)
        p = subprocess.run(["sh", "-c", script], cwd=self.remote_home, env=self._env(),
                           capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return p.returncode, ssh_mod.decode(p.stdout), ssh_mod.decode(p.stderr)

    def _put(self, local, remote):
        self.copies.append((str(local), remote))
        self._scp_target(remote)  # the same safety check as the real transport
        shutil.copyfile(local, self.remote_home / remote)

    def _get(self, remote, local):
        self.copies.append((remote, str(local)))
        self._scp_target(remote)
        shutil.copyfile(self.remote_home / remote, local)


def wait_until(fn, timeout=20.0, step=0.1):
    deadline = time.time() + timeout
    while time.time() < deadline:
        v = fn()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("condition not met in time")


def wait_finished(b, ref, timeout=20.0):
    return wait_until(lambda: (lambda s: s if s.state.finished else None)(b.status(ref)), timeout)


@pytest.fixture
def gpr_home(tmp_path, monkeypatch):
    home = tmp_path / "gpr-home"
    home.mkdir()
    monkeypatch.setenv("GPU_RICH_HOME", str(home))
    (home / "config.toml").write_text(
        '[ssh.hosts.lab]\nhost = "gpu.example.org"\nuser = "me"\nport = 2222\n'
        f'python = "{sys.executable}"\ngpu = "RTX 3090"\nvram_gb = 24\n'
    )
    return home


@pytest.fixture
def remote(tmp_path):
    return tmp_path / "remote home"


@pytest.fixture
def b(gpr_home, remote):
    return LocalSSH("lab", remote)


def fresh(b: LocalSSH) -> LocalSSH:
    """A new adapter object, as a new CLI process would build it."""
    return LocalSSH(b.host_name, b.remote_home, settings=b._settings_override, path_prefix=b.path_prefix)


# ---------------------------------------------------------------------- basics
def test_is_a_backend_and_registry_builds_it(gpr_home):
    obj = backends.get("ssh:lab")
    assert isinstance(obj, SSHBackend) and isinstance(obj, Backend)
    assert obj.name == "ssh:lab"
    assert "ssh:lab" in backends.names()
    assert obj.quota() is None


def test_offers_from_config(b):
    (o,) = b.offers()
    assert (o.backend, o.gpu, o.vram_gb, o.free, o.max_hours, o.usd_per_hour) == ("ssh:lab", "RTX 3090", 24, True, None, 0.0)
    assert o.note == "your own machine"


def test_happy_path_end_to_end(tmp_path, b, remote, capsys):
    ref = b.submit(make_bundle(tmp_path), spec(), "r-abc123")
    assert ref.backend == "ssh:lab" and ref.id == "lab:r-abc123"
    assert ref.extra == {"host": "lab", "run_dir": "~/.gpu-rich/runs/r-abc123", "run_id": "r-abc123"}
    run_dir = remote / ".gpu-rich" / "runs" / "r-abc123"
    assert (run_dir / "pid").is_file()
    assert oct(run_dir.stat().st_mode & 0o777) == "0o700"

    b2 = fresh(b)  # every other method works from a new process with only the ref
    ref2 = RemoteRef.model_validate(json.loads(ref.model_dump_json()))
    st = wait_finished(b2, ref2)
    assert st.state == RunState.succeeded and st.exit_code == 0

    lines = list(b2.logs(ref2))
    assert lines[0] == "[gpr] start"
    assert "train present: True" in lines
    assert "héllo ünicode" in lines
    assert "stderr line" in lines
    assert lines[-2:] == ["[gpr] exit_code=0", "[gpr] done"]
    assert all("\n" not in ln and not ln.endswith("\r") for ln in lines)

    dest = tmp_path / "dest"
    files = b2.pull(ref2, dest)
    rel = sorted(str(p.relative_to(dest)) for p in files)
    assert rel == ["_gpr/exit_code", "_gpr/log.txt", "_gpr/result.json", "outputs/model.txt"]
    assert (dest / "outputs" / "model.txt").read_text() == "weights\n"
    assert "[gpr] done" in (dest / "_gpr" / "log.txt").read_text()
    assert not run_dir.exists(), "a finished run's folder is removed after pull"
    assert not list(remote.glob(".gpr-*")), "no staging files left in the remote home"
    assert b2.status(ref2).state == RunState.unknown

    out = capsys.readouterr()
    assert out.out == "" and out.err == "", "adapters never print"


@pytest.mark.parametrize("code,state", [(3, RunState.failed), (124, RunState.timed_out), (97, RunState.failed)])
def test_failing_job(tmp_path, b, code, state):
    ref = b.submit(make_bundle(tmp_path, {"stub_exit_code": code}), spec(), "r-fail")
    st = wait_finished(b, ref)
    assert st.state == state and st.exit_code == code
    assert f"[gpr] exit_code={code}" in list(b.logs(ref))


def test_runner_dies_without_result(tmp_path, b, remote):
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 30}), spec(), "r-die")
    wait_until(lambda: "[gpr] start" in list(b.logs(ref)))
    pid = int((remote / ".gpu-rich/runs/r-die/pid").read_text())
    os.killpg(pid, 9)
    st = wait_until(lambda: (lambda s: s if s.state != RunState.running else None)(b.status(ref)))
    assert st.state == RunState.failed and st.message == "the runner stopped without a result"


def test_cancel_while_running_then_again(tmp_path, b, remote):
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 60}), spec(), "r-cancel")
    wait_until(lambda: "[gpr] start" in list(b.logs(ref)))
    assert b.status(ref).state == RunState.running
    t0 = time.time()
    b.cancel(ref)
    assert time.time() - t0 < 10
    st = b.status(ref)
    assert st.state == RunState.cancelled and st.exit_code == 143, "the runner wrote its result after SIGTERM"
    assert "[gpr] exit_code=143" in list(b.logs(ref))
    b.cancel(ref)  # safe twice
    assert b.status(ref).state == RunState.cancelled
    b.pull(ref, tmp_path / "d")
    b.cancel(ref)  # run folder gone: still success
    assert b.status(ref).state == RunState.unknown


def test_cancel_kills_a_runner_that_ignores_sigterm(tmp_path, b, remote):
    b.cancel_wait = 1.0
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 60, "stub_ignore_term": True}), spec(), "r-stubborn")
    wait_until(lambda: "[gpr] start" in list(b.logs(ref)))
    b.cancel(ref)
    pid = int((remote / ".gpu-rich/runs/r-stubborn/pid").read_text())
    wait_until(lambda: subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode != 0, timeout=5)
    st = b.status(ref)
    assert st.state == RunState.cancelled and st.exit_code is None


def test_log_offsets_and_follow(tmp_path, b):
    ref = b.submit(make_bundle(tmp_path, {"stub_lines": 25, "stub_line_sleep": 0.04}), spec(), "r-follow")
    followed = list(b.logs(ref, follow=True))
    assert followed[-1] == "[gpr] done"
    nums = [ln for ln in followed if ln.startswith("line ")]
    assert nums == [f"line {i}" for i in range(25)], "no line lost or repeated across polls"
    assert followed == list(b.logs(ref)), "follow and a later full read agree"
    tails = [s for s in b.scripts if "tail -c +" in s]
    offsets = {int(s.split("tail -c +")[1].split()[0]) for s in tails}
    assert len(offsets) > 1 and 1 in offsets, "follow read with growing byte offsets"


def test_logs_last_partial_line_and_missing_dir(b, remote):
    d = remote / ".gpu-rich" / "runs" / "r-manual"
    (d / "out" / "_gpr").mkdir(parents=True)
    (d / "out" / "_gpr" / "exit_code").write_text("0")
    (d / "log.txt").write_bytes("a\r\nnohup: ignoring input\nb\nno newline é".encode())
    ref = RemoteRef(backend="ssh:lab", id="lab:r-manual", extra={"host": "lab", "run_dir": "~/.gpu-rich/runs/r-manual", "run_id": "r-manual"})
    assert list(b.logs(ref)) == ["a", "b", "no newline é"]
    assert list(b.logs(ref, follow=True)) == ["a", "b", "no newline é"]
    gone = RemoteRef(backend="ssh:lab", id="lab:x", extra={"run_dir": "~/.gpu-rich/runs/none"})
    assert list(b.logs(gone)) == []
    assert b.status(gone).state == RunState.unknown
    with pytest.raises(BackendError):
        b.pull(gone, remote.parent / "nowhere")


def test_pull_while_running_keeps_the_remote_folder(tmp_path, b, remote):
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 60}), spec(), "r-early")
    wait_until(lambda: "[gpr] start" in list(b.logs(ref)))
    b.pull(ref, tmp_path / "early")
    assert (tmp_path / "early" / "_gpr" / "log.txt").is_file()
    assert (remote / ".gpu-rich/runs/r-early").is_dir()
    b.cancel(ref)


def test_secrets_file_mode_temp_deleted_and_never_on_a_command_line(tmp_path, b, remote, monkeypatch):
    made = []
    real = ssh_mod.tempfile.mkstemp

    def spy(*a, **k):
        fd, path = real(*a, **k)
        made.append((path, os.stat(path).st_mode & 0o777))
        return fd, path

    monkeypatch.setattr(ssh_mod.tempfile, "mkstemp", spy)
    ref = b.submit(make_bundle(tmp_path), spec(secrets=["HF_TOKEN"]), "r-secret", secrets={"HF_TOKEN": SECRET})
    assert len(made) == 1 and made[0][1] == 0o600
    assert not os.path.exists(made[0][0]), "the local temp copy is deleted"
    wait_finished(b, ref)
    lines = list(b.logs(ref))
    assert "secrets mode 600" in lines
    assert "secret names: HF_TOKEN" in lines
    assert not (remote / ".gpu-rich/runs/r-secret/secrets.json").exists()
    blob = json.dumps([b.scripts, b.copies, ref.model_dump(mode="json"), lines])
    assert SECRET not in blob


def test_secrets_never_reach_ssh_argv(tmp_path, gpr_home, monkeypatch):
    calls = []

    def fake_run(argv, **kw):
        calls.append((argv, kw.get("input")))
        if argv[0] == "ssh":
            script = kw["input"].decode()
            out = b"gpr-ready\n" if "mkdir -m 700" in script else b"gpr-started 42\n"
            return subprocess.CompletedProcess(argv, 0, out, b"")
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(ssh_mod.subprocess, "run", fake_run)
    real = SSHBackend("lab")
    real.submit(make_bundle(tmp_path), spec(), "r-x", secrets={"T": SECRET})
    assert calls and all(SECRET not in " ".join(argv) for argv, _ in calls)
    assert all(SECRET.encode() not in (inp or b"") for _, inp in calls)


def test_nasty_workdir_and_run_id_are_quoted(tmp_path, gpr_home, remote):
    nasty = "~/my wd 'q\" $(touch PWNED) `touch PWNED2`; x"
    b = LocalSSH("lab", remote, settings={"host": "h", "python": sys.executable, "workdir": nasty})
    run_id = "r 1;$(touch PWNED3)'\""
    ref = b.submit(make_bundle(tmp_path), spec(), run_id, secrets={"K": "v"})
    st = wait_finished(b, ref)
    assert st.state == RunState.succeeded
    run_dir = remote / nasty[2:] / "runs" / run_id
    assert (run_dir / "out" / "_gpr" / "exit_code").read_text() == "0"
    assert "[gpr] done" in list(b.logs(ref))
    b.pull(ref, tmp_path / "out")
    assert (tmp_path / "out" / "outputs" / "model.txt").is_file()
    assert not run_dir.exists()
    for root in (remote, Path.cwd(), tmp_path):
        assert not list(root.rglob("PWNED*")), "no command injection"


def test_bad_run_id_and_existing_run_dir(tmp_path, b):
    for bad in ("a/b", "..", "", "x\ny"):
        with pytest.raises(BackendError) as e:
            b.submit(make_bundle(tmp_path), spec(), bad)
        assert e.value.kind == "usage"
    ref = b.submit(make_bundle(tmp_path), spec(), "r-twice")
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-twice")
    assert e.value.kind == "usage"
    wait_finished(b, ref)


def test_unsafe_bundle_is_refused_on_the_host(tmp_path, b, remote):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    p = tmp_path / "evil.tar.gz"
    p.write_bytes(buf.getvalue())
    evil = Bundle(path=p, sha256="0", size_bytes=p.stat().st_size, manifest={})
    with pytest.raises(BackendError):
        b.submit(evil, spec(), "r-evil")
    assert not (remote / ".gpu-rich/runs/escape.txt").exists()
    assert not (remote / ".gpu-rich/runs/r-evil").exists()


def test_missing_python_on_host(tmp_path, gpr_home, remote):
    b = LocalSSH("lab", remote, settings={"host": "h", "python": "no-such-python-xyz"})
    with pytest.raises(BackendError) as e:
        b.submit(make_bundle(tmp_path), spec(), "r-nopy")
    assert "no-such-python-xyz" in str(e.value)
    assert not list(remote.glob(".gpr-*"))


# ---------------------------------------------------------- ssh failure mapping
class DownSSH(LocalSSH):
    def _exec(self, script, timeout):
        self.scripts.append(script)
        return 255, "", "ssh: connect to host gpu.example.org port 2222: Connection refused"


def test_ssh_failure_maps_to_platform_error(gpr_home, remote):
    b = DownSSH("lab", remote)
    ref = RemoteRef(backend="ssh:lab", id="lab:r", extra={"run_dir": "~/.gpu-rich/runs/r"})
    for call in (lambda: b.status(ref), lambda: list(b.logs(ref)), lambda: b.cancel(ref),
                 lambda: b.pull(ref, remote / "d")):
        with pytest.raises(BackendError) as e:
            call()
        assert e.value.kind == "platform"
        assert "Connection refused" in str(e.value)
        assert e.value.fix == "Check `ssh gpu.example.org` works without a password prompt"
    st = b.doctor()
    assert not st.ok and "password prompt" in st.fix


# ---------------------------------------------------------------------- doctor
def test_doctor_ok_with_gpu_and_probe_cache(tmp_path, gpr_home, remote):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    smi = fakebin / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'NVIDIA L4, 23034'\n")
    smi.chmod(0o755)
    b = LocalSSH("box", remote, settings={"host": "box", "python": sys.executable}, path_prefix=fakebin)
    st = b.doctor()
    assert st.ok and "NVIDIA L4" in st.detail and "22.5 GB" in st.detail
    (o,) = b.offers()
    assert (o.gpu, o.vram_gb, o.free) == ("NVIDIA L4", 22.5, True), "offers use the cached probe"


def test_doctor_ok_without_gpu(tmp_path, gpr_home, remote):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    smi = fakebin / "nvidia-smi"  # present but failing counts as no usable GPU line
    smi.write_text("#!/bin/sh\nexit 0\n")
    smi.chmod(0o755)
    b = LocalSSH("cpu", remote, settings={"host": "cpu", "python": sys.executable}, path_prefix=fakebin)
    st = b.doctor()
    assert st.ok and "no NVIDIA GPU" in st.detail
    assert b.offers()[0].gpu == "unknown"


def test_doctor_missing_python(gpr_home, remote):
    st = LocalSSH("lab", remote, settings={"host": "h", "python": "no-such-python-xyz"}).doctor()
    assert not st.ok and "no-such-python-xyz" in st.detail and "python" in st.fix


def test_doctor_without_ssh_binary(gpr_home, monkeypatch):
    monkeypatch.setattr(ssh_mod.shutil, "which", lambda name: None)
    st = SSHBackend("lab").doctor()
    assert not st.ok and "OpenSSH" in st.fix


def test_unknown_host_is_a_usage_error_listing_hosts(gpr_home):
    b = backends.get("ssh:nope")
    ref = RemoteRef(backend="ssh:nope", id="nope:r", extra={"run_dir": "~/.gpu-rich/runs/r"})
    with pytest.raises(BackendError) as e:
        b.status(ref)
    assert e.value.kind == "usage"
    msg = str(e.value)
    assert "Configured hosts: lab" in msg and "[ssh.hosts.nope]" in msg and "config.toml" in msg
    st = b.doctor()
    assert not st.ok and "[ssh.hosts.nope]" in st.fix


# ------------------------------------------------------------ real transport argv
def test_real_transport_builds_ssh_and_scp_argv(gpr_home, tmp_path, monkeypatch):
    calls = []

    def fake_run(argv, **kw):
        calls.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0, b"ok\n", b"")

    monkeypatch.setattr(ssh_mod.subprocess, "run", fake_run)
    b = SSHBackend("lab")
    opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "User=me", "-o", "Port=2222"]
    rc, out, _ = b._exec("echo hi", 5)
    assert (rc, out) == (0, "ok\n")
    argv, kw = calls[-1]
    assert argv == ["ssh", *opts, "--", "gpu.example.org", "sh -s"]
    assert kw["input"] == b"echo hi" and kw["timeout"] == 5
    b._put(tmp_path / "a b.tgz", ".gpr-up-1/bundle.tar.gz")
    assert calls[-1][0] == ["scp", "-q", *opts, "--", str(tmp_path / "a b.tgz"), "gpu.example.org:.gpr-up-1/bundle.tar.gz"]
    assert calls[-1][1]["stdin"] == subprocess.DEVNULL
    b._get(".gpr-dl-1.tgz", tmp_path / "x.tgz")
    assert calls[-1][0] == ["scp", "-q", *opts, "--", "gpu.example.org:.gpr-dl-1.tgz", str(tmp_path / "x.tgz")]
    with pytest.raises(BackendError):
        b._put(tmp_path / "x", "dir with space/x")
    with pytest.raises(BackendError):
        b._get("$(id)", tmp_path / "x")


def test_real_transport_timeout_and_scp_failure(gpr_home, tmp_path, monkeypatch):
    def timeout_run(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw.get("timeout"))

    monkeypatch.setattr(ssh_mod.subprocess, "run", timeout_run)
    b = SSHBackend("lab")
    rc, _, err = b._exec("true", 3)
    assert rc == 255 and "timed out" in err
    with pytest.raises(BackendError) as e:
        b.status(RemoteRef(backend="ssh:lab", id="x", extra={"run_dir": "~/r"}))
    assert e.value.kind == "platform"

    monkeypatch.setattr(ssh_mod.subprocess, "run",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, b"", b"Permission denied (publickey)."))
    with pytest.raises(BackendError) as e:
        b._put(tmp_path / "f", "f")
    assert "Permission denied" in str(e.value) and e.value.kind == "platform"


def test_host_option_injection_is_refused(gpr_home):
    with pytest.raises(BackendError):
        SSHBackend("x", settings={"host": "-oProxyCommand=evil"})._exec("true", 1)


def test_setsid_branch_when_the_host_has_setsid(tmp_path, gpr_home, remote):
    """Linux hosts have `setsid`; macOS (where these tests run) does not. A stand-in covers that branch."""
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    marker = tmp_path / "setsid-used"
    tool = fakebin / "setsid"
    tool.write_text(f'#!/bin/sh\n: > "{marker}"\nexec "{sys.executable}" -c "import os,sys; os.setsid(); '
                    'os.execvp(sys.argv[1], sys.argv[1:])" "$@"\n')
    tool.chmod(0o755)
    b = LocalSSH("lab", remote, settings={"host": "h", "python": sys.executable}, path_prefix=fakebin)
    ref = b.submit(make_bundle(tmp_path, {"stub_sleep": 60}), spec(), "r-setsid")
    wait_until(lambda: "[gpr] start" in list(b.logs(ref)))
    assert marker.exists()
    pid = int((remote / ".gpu-rich/runs/r-setsid/pid").read_text())
    assert os.getpgid(pid) == pid, "the runner leads its own process group"
    b.cancel(ref)
    assert b.status(ref).state == RunState.cancelled
