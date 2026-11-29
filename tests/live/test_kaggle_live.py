"""Live tests for the Kaggle adapter. They use the real account and real GPU quota.

Run:  GPU_RICH_LIVE=1 uv run --group dev pytest tests/live/test_kaggle_live.py -q -m live -x -s

Each test creates one private kernel and always deletes it.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import time
import uuid
from pathlib import Path

import pytest

from gpu_rich.backends.kaggle import KaggleBackend
from gpu_rich.models import Bundle, JobSpec, RemoteRef, RunState

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("GPU_RICH_LIVE") != "1", reason="set GPU_RICH_LIVE=1 to use the real Kaggle account"),
]

QUEUE_LIMIT_S = 15 * 60
RUN_LIMIT_S = 6 * 60

# A stand-in for the bootstrap runner. It prints the markers, works for a while and writes the result.
STUB_RUNNER = '''\
import argparse, json, os, subprocess, sys, time
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir")
p.add_argument("--out-dir")
a = p.parse_args()
with open(os.path.join(a.bundle_dir, "manifest.json")) as f:
    manifest = json.load(f)
print("[gpr] start", flush=True)
print("[gpr] phase=run", flush=True)
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().replace("\\n", " + ")
except Exception as exc:
    gpu = "nvidia-smi failed: %r" % (exc,)
print("gpu: " + gpu, flush=True)
print("stderr line from the job", file=sys.stderr, flush=True)
for i in range(int(manifest["stub_steps"])):
    print("step %d" % (i + 1), flush=True)
    time.sleep(float(manifest["stub_step_seconds"]))
print("[gpr] phase=collect", flush=True)
os.makedirs(os.path.join(a.out_dir, "_gpr"), exist_ok=True)
os.makedirs(os.path.join(a.out_dir, "outputs"), exist_ok=True)
with open(os.path.join(a.out_dir, "outputs", "hello.txt"), "w") as f:
    f.write("hello from " + gpu + "\\n")
with open(os.path.join(a.out_dir, "_gpr", "exit_code"), "w") as f:
    f.write("0")
with open(os.path.join(a.out_dir, "_gpr", "result.json"), "w") as f:
    json.dump({"schema": 1, "exit_code": 0, "gpu": gpu}, f)
print("[gpr] exit_code=0", flush=True)
print("[gpr] done", flush=True)
'''


def make_bundle(tmp_path: Path, steps: int, step_seconds: float) -> Bundle:
    files = {
        "manifest.json": json.dumps({"schema": 1, "kind": "script", "stub_steps": steps, "stub_step_seconds": step_seconds}),
        "runner.py": STUB_RUNNER,
        "job/train.py": "print('not used by the stub runner')\n",
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    path = tmp_path / "bundle.tar.gz"
    path.write_bytes(buf.getvalue())
    return Bundle(path=path, sha256=hashlib.sha256(buf.getvalue()).hexdigest(), size_bytes=len(buf.getvalue()), manifest={})


def note(*parts) -> None:
    print("[live]", *parts, flush=True)


def wait_for(backend: KaggleBackend, ref: RemoteRef, wanted, limit_s: float, what: str) -> tuple[RunState, float]:
    """Poll until the state is in `wanted`. Returns (state, seconds waited)."""
    started = time.monotonic()
    last = None
    while True:
        status = backend.status(ref)
        if status.state != last:
            note(f"{time.monotonic() - started:6.1f}s state={status.state.value}", status.message or "")
            last = status.state
        if status.state in wanted:
            return status.state, time.monotonic() - started
        if time.monotonic() - started > limit_s:
            pytest.fail(f"still {status.state.value} after {limit_s:.0f} s while waiting for {what}")
        time.sleep(4)


FINISHED = {RunState.succeeded, RunState.failed, RunState.cancelled, RunState.timed_out, RunState.unknown}


def test_full_life_cycle_on_t4(tmp_path):
    backend = KaggleBackend()
    assert backend.doctor().ok
    run_id = "live-" + uuid.uuid4().hex[:8]
    spec = JobSpec(source=Path("train.py"), kind="script", gpu="T4", max_hours=0.1)  # 6 minute limit
    t0 = time.monotonic()
    ref = backend.submit(make_bundle(tmp_path, steps=10, step_seconds=3), spec, run_id)
    note("submitted", ref.id, f"in {time.monotonic() - t0:.1f}s", ref.url)
    try:
        assert ref.extra["gpu"] == "T4" and ref.id.endswith("/gpr-" + run_id)
        # Every later call works from a new process that has only the stored ref.
        other = KaggleBackend()
        ref2 = RemoteRef.model_validate_json(ref.model_dump_json())

        _, queue_s = wait_for(other, ref2, {RunState.running} | FINISHED, QUEUE_LIMIT_S, "the run to start")
        note(f"queue seconds: {queue_s:.1f}")

        t_run = time.monotonic()
        followed = []
        for line in other.logs(ref2, follow=True):
            followed.append(line)
            note(f"{time.monotonic() - t_run:6.1f}s LOG {line}")
        note(f"follow ended after {time.monotonic() - t_run:.1f}s with {len(followed)} lines")
        assert followed[-1] == "[gpr] done", "follow stops at the done marker"

        state, wait_s = wait_for(other, ref2, FINISHED, RUN_LIMIT_S, "the run to finish")
        note(f"run seconds (start of running to finished): {time.monotonic() - t_run:.1f}")
        status = other.status(ref2)
        assert status.state is RunState.succeeded and status.exit_code == 0

        lines = list(other.logs(ref2))
        note("stored log lines:", lines)
        for marker in ("[gpr] start", "[gpr] phase=run", "[gpr] exit_code=0", "[gpr] done"):
            assert marker in lines
        assert lines[-1] == "[gpr] done"
        assert "step 10" in lines and "stderr line from the job" in lines
        assert not any("NbConvertApp" in line or "SyntaxWarning" in line for line in lines)
        if followed != lines:
            note("ORDER DIFFERS between the live stream and the stored log:", followed)
        assert sorted(followed) == sorted(lines), "the live stream and the stored log give the same lines"
        assert any(line.startswith("gpu: Tesla T4") for line in lines)

        dest = tmp_path / "pulled"
        files = other.pull(ref2, dest)
        note("pulled:", [p.relative_to(dest).as_posix() for p in files])
        assert json.loads((dest / "_gpr" / "result.json").read_text())["exit_code"] == 0
        assert (dest / "outputs" / "hello.txt").read_text().startswith("hello from Tesla T4")
        assert (dest / "_gpr" / "log.txt").read_text().splitlines() == lines

        other.cancel(ref2)
        state, _ = wait_for(other, ref2, {RunState.unknown}, 60, "the deleted kernel to disappear")
        assert state is RunState.unknown
        other.cancel(ref2)  # safe to call twice
    finally:
        backend.cancel(ref)


def test_cancel_stops_quota_use(tmp_path):
    backend = KaggleBackend()
    run_id = "live-" + uuid.uuid4().hex[:8]
    spec = JobSpec(source=Path("train.py"), kind="script", gpu="T4", max_hours=0.1)
    before = backend.quota()
    note("quota before:", before)
    ref = backend.submit(make_bundle(tmp_path, steps=60, step_seconds=2), spec, run_id)  # sleeps 120 s
    note("submitted", ref.id)
    try:
        state, queue_s = wait_for(backend, ref, {RunState.running} | FINISHED, QUEUE_LIMIT_S, "the run to start")
        note(f"queue seconds: {queue_s:.1f}")
        assert state is RunState.running
        time.sleep(12)

        t = time.monotonic()
        snapshot = list(backend.logs(ref, follow=False))
        took = time.monotonic() - t
        note(f"snapshot of the live log took {took:.1f}s:", snapshot)
        assert took < 20, "a log snapshot of a live run must not block"
        assert "[gpr] start" in snapshot and "[gpr] done" not in snapshot

        t_cancel = time.monotonic()
        backend.cancel(ref)
        note(f"cancel took {time.monotonic() - t_cancel:.1f}s")
        assert backend.status(ref).state is RunState.unknown
        backend.cancel(ref)  # safe to call twice

        time.sleep(25)
        first = backend.quota()
        time.sleep(30)
        second = backend.quota()
        note("quota 25 s after cancel:", first.used, "and 30 s later:", second.used)
        assert first is not None and second is not None
        assert second.used == pytest.approx(first.used, abs=1e-4), "GPU time still grows after cancel"
        if before is not None:
            note(f"GPU hours used by this test: {second.used - before.used:.4f}")
    finally:
        backend.cancel(ref)
