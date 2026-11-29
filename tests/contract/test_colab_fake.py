"""Contract tests for the Colab adapter against a fake `colab` CLI. No network.

The fake runs the adapter's remote snippets for real, with local Python, against a temp
folder that stands in for the VM's /content. So the extract, the detached launcher, the
status JSON, the log offsets, the output tar and the secrets clean-up are all exercised.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from gpu_rich.backends import colab as cb
from gpu_rich.backends.base import Backend, BackendError
from gpu_rich.backends.colab import INSTALL_FIX, SIGNIN_FIX, ColabBackend, _Result
from gpu_rich.models import Bundle, JobSpec, RemoteRef, RunState

SECRET = "hf_fake_secret_value_9f8e7d"

STUB_RUNNER = r'''
import argparse, json, os, signal, sys, time
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir")
p.add_argument("--out-dir")
p.add_argument("--secrets-file")
a = p.parse_args()
m = json.load(open(os.path.join(a.bundle_dir, "manifest.json")))
res = {"exit_code": int(m.get("stub_exit_code", 0)), "secret_names": [], "secret_ok": None}
if a.secrets_file:
    data = json.load(open(a.secrets_file))
    os.remove(a.secrets_file)
    res["secret_names"] = sorted(data)
    res["secret_ok"] = data.get("HF_TOKEN") == m.get("stub_expect_secret")


def finish(code):
    res["exit_code"] = code
    os.makedirs(os.path.join(a.out_dir, "_gpr"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "outputs"), exist_ok=True)
    open(os.path.join(a.out_dir, "outputs", "model.txt"), "w").write("weights\n")
    json.dump(res, open(os.path.join(a.out_dir, "_gpr", "result.json"), "w"))
    open(os.path.join(a.out_dir, "_gpr", "exit_code"), "w").write("%d\n" % code)
    print("[gpr] exit_code=%d" % code, flush=True)
    print("[gpr] done", flush=True)
    sys.exit(code)


signal.signal(signal.SIGTERM, lambda *_: finish(143))
print("[gpr] start", flush=True)
print("[gpr] phase=run", flush=True)
print("train present:", os.path.isfile(os.path.join(a.bundle_dir, "job", "train.py")), flush=True)
print("to stderr", file=sys.stderr, flush=True)
sys.stdout.buffer.write(b"bytes \xff\xfe ok\n")
sys.stdout.flush()
for i in range(int(m.get("stub_lines", 3))):
    print("epoch %d loss=0.%d" % (i, i), flush=True)
if m.get("stub_kill_self"):
    os.kill(os.getpid(), signal.SIGKILL)
end = time.time() + float(m.get("stub_sleep", 0))
while time.time() < end:
    time.sleep(0.05)
finish(res["exit_code"])
'''


def make_bundle(tmp: Path, run_id: str, **manifest_extra) -> Bundle:
    manifest = {"schema": 1, "run_id": run_id, "kind": "script", "entry": "train.py", "args": [],
                "dependencies": [], "outputs": ["outputs"], "env": {}, "secret_names": [],
                "max_seconds": 600, **manifest_extra}
    path = tmp / f"{run_id}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in (("manifest.json", json.dumps(manifest).encode()),
                           ("runner.py", STUB_RUNNER.encode()),
                           ("job/train.py", b"print('hi')\n")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return Bundle(path=path, sha256="0" * 64, size_bytes=path.stat().st_size, manifest=manifest)


def spec(tmp: Path) -> JobSpec:
    return JobSpec(source=tmp / "train.py", kind="script", secrets=["HF_TOKEN"])


class FakeColab:
    """Emulates the `colab` CLI: sessions, usage, upload/download to a temp VM, and exec."""

    def __init__(self, root: Path):
        self.root = root
        self.sessions: dict[str, Path] = {}
        self.calls: list[list[str]] = []
        self.inputs: list[str | None] = []
        self.usage = "Current balance: 334.83 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
        self.usage_rc = 0
        self.new_mode = "ok"
        self.upload_fails = False

    def vm(self, name: str) -> Path:
        return self.root / name

    def __call__(self, args, input=None, timeout=60):
        args = list(args)
        self.calls.append(args)
        self.inputs.append(input)
        cmd = args[0]
        name = args[args.index("-s") + 1] if "-s" in args else None
        if cmd == "usage":
            return _Result(self.usage_rc, self.usage, "")
        if cmd == "sessions":
            if not self.sessions:
                return _Result(0, "[colab] No active sessions found on server.\n", "")
            lines = [f"[{n}] gpu-t4-s-{n} | Hardware: T4 | Shape: Standard | Variant: GPU" for n in self.sessions]
            return _Result(0, "\n".join(lines) + "\n", "")
        if cmd == "new":
            if self.new_mode == "nocap":
                return _Result(1, f"[colab] Creating session '{name}'...\n",
                               "Traceback (most recent call last):\ncolab_cli.client.ColabRequestError: 503\n")
            if self.new_mode == "hang":
                raise BackendError("`colab new` did not answer within 240 s.")
            self.sessions[name] = self.vm(name)
            (self.vm(name) / "content").mkdir(parents=True, exist_ok=True)
            return _Result(0, f"[colab] Creating session '{name}'...\n[colab] Session READY.\n", "")
        if name not in self.sessions:
            return _Result(0 if cmd == "stop" else 1, f"[colab] Session '{name}' not found.\n", "")
        vm = self.sessions[name]
        if cmd == "stop":
            del self.sessions[name]
            return _Result(0, f"[colab] Stopping session '{name}'...\n[colab] Session terminated.\n", "")
        if cmd == "upload":
            if self.upload_fails:
                return _Result(1, "[colab] Upload failed: boom\n", "")
            local, remote = args[-2], args[-1]
            assert remote.startswith("content/"), remote
            shutil.copyfile(local, vm / remote)
            return _Result(0, f"[colab] Uploaded '{local}' to '{remote}'\n", "")
        if cmd == "download":
            remote, local = args[-2], args[-1]
            src = vm / remote.lstrip("/")
            if not src.is_file():
                return _Result(1, f"[colab] Download failed: File or directory not found: {remote}\n", "")
            shutil.copyfile(src, local)
            return _Result(0, "", "")
        if cmd == "exec":
            assert args[args.index("--timeout") + 1] == "0"
            code = input.replace("/content/", f"{vm}/content/")
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               cwd=vm / "content", timeout=timeout)
            return _Result(0, p.stdout, p.stderr)  # like the real CLI: exec always exits 0
        raise AssertionError(f"unexpected colab call {args}")


@pytest.fixture
def fake(tmp_path):
    return FakeColab(tmp_path / "vms")


@pytest.fixture
def backend(fake, monkeypatch):
    # The tests must pass on a machine that does not have the real `colab` CLI.
    monkeypatch.setattr(cb.shutil, "which", lambda name: "/usr/bin/colab" if name == "colab" else None)
    b = ColabBackend()
    b._colab = fake
    b.release_after_s = 0  # no watchdog wait: the launcher exits with the runner
    b.poll_s = 0.1
    return b


def wait_finished(backend, ref, limit=30.0):
    end = time.time() + limit
    while time.time() < end:
        st = backend.status(ref)
        if st.state.finished:
            return st
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def remote_dir(fake, ref) -> Path:
    return fake.vm(ref.id) / ref.extra["dir"].lstrip("/")


def test_is_a_backend():
    assert isinstance(ColabBackend(), Backend)
    assert ColabBackend.name == "colab"


def test_happy_path_end_to_end(backend, fake, tmp_path, monkeypatch, capsys):
    made: list[str] = []
    real_mkstemp = cb.tempfile.mkstemp

    def spy(*a, **k):
        fd, path = real_mkstemp(*a, **k)
        made.append(path)
        return fd, path

    monkeypatch.setattr(cb.tempfile, "mkstemp", spy)
    bundle = make_bundle(tmp_path, "run1", stub_expect_secret=SECRET)
    t0 = time.time()
    ref = backend.submit(bundle, spec(tmp_path), "run1", secrets={"HF_TOKEN": SECRET})
    assert time.time() - t0 < 15
    assert ref.backend == "colab" and ref.id == "gpr-run1"
    assert ref.extra["run_id"] == "run1" and ref.extra["dir"] == "/content/gpr/run1"
    ref = RemoteRef.model_validate_json(ref.model_dump_json())  # a new process only has the JSON

    st = wait_finished(backend, ref)
    assert st.state == RunState.succeeded and st.exit_code == 0

    lines = list(backend.logs(ref))
    assert lines[0] == "[gpr] start"
    assert "train present: True" in lines
    assert "to stderr" in lines
    assert "bytes �� ok" in lines
    assert lines[-2:] == ["[gpr] exit_code=0", "[gpr] done"]
    assert list(backend.logs(ref, follow=True)) == lines

    rdir = remote_dir(fake, ref)
    assert not (rdir / "secrets.json").exists()
    assert not (fake.vm(ref.id) / "content" / "gpr-run1.secrets.json").exists()
    assert not (fake.vm(ref.id) / "content" / "gpr-run1.tar.gz").exists()
    assert made and not any(os.path.exists(p) for p in made)

    dest = tmp_path / "dest"
    files = backend.pull(ref, dest)
    rel = sorted(str(p.relative_to(dest)) for p in files)
    assert {"_gpr/result.json", "_gpr/exit_code", "_gpr/log.txt", "outputs/model.txt"} <= set(rel)
    result = json.loads((dest / "_gpr" / "result.json").read_text())
    assert result["secret_ok"] is True and result["secret_names"] == ["HF_TOKEN"]
    assert b"[gpr] done" in (dest / "_gpr" / "log.txt").read_bytes()
    assert ref.id not in fake.sessions  # released after the pull of a finished run
    assert fake.calls[-1][:1] == ["stop"]

    # secrets never in argv, never via --env, never in exec code (the CLI logs exec code)
    for args, stdin in zip(fake.calls, fake.inputs):
        assert "--env" not in args
        assert not any(SECRET in a for a in args)
        assert SECRET not in (stdin or "")
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_failing_job_is_failed(backend, fake, tmp_path):
    ref = backend.submit(make_bundle(tmp_path, "run3", stub_exit_code=3), spec(tmp_path), "run3")
    st = wait_finished(backend, ref)
    assert st.state == RunState.failed and st.exit_code == 3
    assert "[gpr] exit_code=3" in list(backend.logs(ref))
    files = backend.pull(ref, tmp_path / "d")
    assert any(p.name == "result.json" for p in files)
    assert ref.id not in fake.sessions


def test_runner_killed_without_result(backend, fake, tmp_path):
    ref = backend.submit(make_bundle(tmp_path, "runk", stub_kill_self=True), spec(tmp_path), "runk")
    st = wait_finished(backend, ref)
    assert st.state == RunState.failed and st.exit_code == 137
    lines = list(backend.logs(ref, follow=True))
    assert lines[-1] == "[gpr] done" and "[gpr] exit_code=137" in lines
    backend.cancel(ref)


def test_running_state_logs_offsets_and_follow(backend, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "LOG_CHUNK", 7)  # force many small reads: offsets must stitch lines back together
    ref = backend.submit(make_bundle(tmp_path, "runr", stub_sleep=1.5, stub_lines=5), spec(tmp_path), "runr")
    assert backend.status(ref).state == RunState.running
    lines = list(backend.logs(ref, follow=True))
    assert lines[-1] == "[gpr] done"
    assert [l for l in lines if l.startswith("epoch")] == [f"epoch {i} loss=0.{i}" for i in range(5)]
    assert backend.status(ref).state == RunState.succeeded
    backend.cancel(ref)


def test_no_capacity_on_new_is_quota_and_leaves_no_session(backend, fake, tmp_path):
    for mode in ("nocap", "hang"):
        fake.new_mode = mode
        with pytest.raises(BackendError) as e:
            backend.submit(make_bundle(tmp_path, "runq"), spec(tmp_path), "runq")
        assert e.value.kind == "quota"
        assert not fake.sessions
        assert fake.calls[-1] == ["stop", "-s", "gpr-runq"]


def test_failure_after_session_exists_stops_it(backend, fake, tmp_path):
    fake.upload_fails = True
    with pytest.raises(BackendError):
        backend.submit(make_bundle(tmp_path, "runu"), spec(tmp_path), "runu", secrets={"HF_TOKEN": SECRET})
    assert not fake.sessions


def test_start_snippet_refuses_unsafe_bundle(backend, fake, tmp_path):
    path = tmp_path / "bad.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    bad = Bundle(path=path, sha256="0" * 64, size_bytes=1, manifest={"max_seconds": 60})
    with pytest.raises(BackendError) as e:
        backend.submit(bad, spec(tmp_path), "runbad", secrets={"HF_TOKEN": SECRET})
    assert "unsafe" in str(e.value)
    assert not fake.sessions
    assert not (fake.root / "gpr-runbad" / "evil.txt").exists()
    assert not list(fake.root.rglob("*secrets*"))


def test_session_vanished_is_unknown(backend, fake, tmp_path):
    ref = backend.submit(make_bundle(tmp_path, "runv"), spec(tmp_path), "runv")
    wait_finished(backend, ref)
    del fake.sessions[ref.id]  # reaped by Colab
    st = backend.status(ref)
    assert st.state == RunState.unknown
    assert list(backend.logs(ref)) == []
    with pytest.raises(BackendError):
        backend.pull(ref, tmp_path / "d")
    backend.cancel(ref)


def test_unknown_exec_answer_with_session_listed_is_platform_error(backend, fake, tmp_path):
    ref = backend.submit(make_bundle(tmp_path, "runx"), spec(tmp_path), "runx")
    real = fake.__call__

    def broken(args, input=None, timeout=60):
        if args[0] == "exec":
            return _Result(0, "", "RuntimeError: Connection was lost.\n")
        return real(args, input, timeout)

    backend._colab = broken
    with pytest.raises(BackendError) as e:
        backend.status(ref)
    assert e.value.kind == "platform" and "Connection was lost" in str(e.value)
    backend._colab = fake
    backend.cancel(ref)


def test_cancel_running_job_twice(backend, fake, tmp_path):
    ref = backend.submit(make_bundle(tmp_path, "runc", stub_sleep=30), spec(tmp_path), "runc")
    assert backend.status(ref).state == RunState.running
    backend.cancel(ref)
    assert ref.id not in fake.sessions
    code = (remote_dir(fake, ref) / "out" / "_gpr" / "exit_code").read_text().strip()
    assert code == "143"  # SIGTERM reached the runner and it wrote its result before the stop
    backend.cancel(ref)  # safe twice
    assert backend.status(ref).state == RunState.unknown


def test_watchdog_releases_runtime(backend, fake, tmp_path, monkeypatch):
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("TBE_RUNTIME_ADDR", f"127.0.0.1:{server.server_port}")
    backend.release_after_s = 1
    try:
        ref = backend.submit(make_bundle(tmp_path, "runw"), spec(tmp_path), "runw")
        end = time.time() + 20
        while time.time() < end and not hits:
            time.sleep(0.1)
        assert hits == ["/unassign"]
        rdir = remote_dir(fake, ref)
        time.sleep(0.3)
        assert (rdir / "watchdog").read_text().startswith("unassign 200")
    finally:
        server.shutdown()
    backend.cancel(ref)


def test_usage_parsing_with_balance(backend, fake):
    offers = backend.offers()
    assert len(offers) == 1
    o = offers[0]
    assert o.gpu == "T4" and o.vram_gb == 15.0 and o.max_hours == 12
    assert o.free is False and o.usd_per_hour == pytest.approx(0.124)
    assert "compute units" in o.note
    q = backend.quota()
    assert q.unit == "compute_units" and q.remaining == pytest.approx(334.83)
    assert sum(1 for c in fake.calls if c[0] == "usage") == 1  # cached


def test_usage_parsing_zero_balance(backend, fake):
    fake.usage = "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\n"
    o = backend.offers()[0]
    assert o.free is True and o.usd_per_hour == 0
    assert backend.quota().remaining == 0


def test_usage_parsing_unknown_format(backend, fake):
    fake.usage = "Something new: 12\n"
    with pytest.raises(BackendError) as e:
        backend.quota()
    assert e.value.kind == "platform" and "Something new: 12" in str(e.value)


def test_sessions_parsing_unknown_format(backend, fake):
    backend._colab = lambda args, input=None, timeout=60: _Result(0, "totally new format\n", "")
    with pytest.raises(BackendError) as e:
        backend._sessions()
    assert e.value.kind == "platform" and "totally new format" in str(e.value)


def test_sessions_parsing_pruned_and_listed(backend):
    text = ("[colab] Pruned 1 stale local session(s).\n"
            "[gpr-a] gpu-t4-s-xyz | Hardware: T4 | Shape: Standard | Variant: GPU\n"
            "[?] gpu-t4-s-orphan | Hardware: T4 | Shape: Standard | Variant: GPU\n")
    backend._colab = lambda args, input=None, timeout=60: _Result(0, text, "")
    assert backend._sessions() == {"gpr-a": "gpu-t4-s-xyz", "?": "gpu-t4-s-orphan"}


def test_doctor_ok(backend):
    st = backend.doctor()
    assert st.ok and "334.83" in st.detail


def test_doctor_not_signed_in(backend, fake):
    fake.usage, fake.usage_rc = "", 1
    st = backend.doctor()
    assert not st.ok and st.fix == SIGNIN_FIX


def test_doctor_blocks(backend):
    def hang(args, input=None, timeout=60):
        raise BackendError("`colab usage` did not answer within 30 s.")

    backend._colab = hang
    st = backend.doctor()
    assert not st.ok and st.fix == SIGNIN_FIX


def test_doctor_cli_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(cb.shutil, "which", lambda _: None)
    monkeypatch.setenv("HOME", str(tmp_path))
    st = ColabBackend().doctor()
    assert not st.ok and st.fix == INSTALL_FIX
    with pytest.raises(BackendError) as e:
        ColabBackend()._colab(["usage"])
    assert e.value.kind == "auth" and e.value.fix == INSTALL_FIX


def test_doctor_windows(monkeypatch):
    monkeypatch.setattr(cb.sys, "platform", "win32")
    assert not ColabBackend().doctor().ok


def test_real_colab_call_never_blocks_on_input(monkeypatch, tmp_path):
    """An expired sign-in makes the CLI wait on input(): stdin must be closed, not a TTY."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "colab"
    script.write_text("#!/bin/sh\necho 'Enter the authorization code: ' >&2\nread code || exit 1\necho never\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    t0 = time.time()
    st = ColabBackend().doctor()
    assert time.time() - t0 < 10
    assert not st.ok and st.fix == SIGNIN_FIX


def test_submit_rejects_other_gpus(backend, tmp_path):
    s = JobSpec(source=tmp_path / "train.py", kind="script", gpu="A100")
    with pytest.raises(BackendError) as e:
        backend.submit(make_bundle(tmp_path, "rung"), s, "rung")
    assert e.value.kind == "usage"


def test_read_exec_retries_after_a_hung_call(backend, fake, tmp_path):
    ref = backend.submit(make_bundle(tmp_path, "runh"), spec(tmp_path), "runh")
    real = fake.__call__
    hung = {"n": 0}

    def flaky(args, input=None, timeout=60):
        if args[0] == "exec" and hung["n"] == 0:
            hung["n"] += 1
            raise cb._Timeout("`colab exec` did not answer within 50 s.")
        return real(args, input, timeout)

    backend._colab = flaky
    assert wait_finished(backend, ref).state == RunState.succeeded
    assert hung["n"] == 1
    backend._colab = fake
    backend.cancel(ref)
