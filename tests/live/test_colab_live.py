"""Live tests for the Colab adapter. They use the real account and spend compute units.

Run:  GPU_RICH_LIVE=1 uv run --group dev pytest tests/live/test_colab_live.py -q -m live -x -s

Each test creates one T4 session named gpr-live-..., and always stops it (in `finally`,
plus a timer that stops it after 330 s whatever happens).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from gpu_rich.backends.colab import ColabBackend
from gpu_rich.models import Bundle, JobSpec, RunState

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("GPU_RICH_LIVE") != "1", reason="set GPU_RICH_LIVE=1 to use the real Colab account"),
]

SESSION_LIMIT_S = 330

TRAIN = '''\
import os, subprocess, sys, time
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("gpu: " + gpu, flush=True)
for i in range(steps):
    print("step %d" % (i + 1), flush=True)
    time.sleep(4)
os.makedirs("outputs", exist_ok=True)
open("outputs/model.txt", "w").write("weights after %d steps\\n" % steps)
print("saved", flush=True)
'''

STUB_RUNNER = '''\
import argparse, json, os, shutil, subprocess, sys
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir"); p.add_argument("--out-dir"); p.add_argument("--secrets-file")
a = p.parse_args()
m = json.load(open(os.path.join(a.bundle_dir, "manifest.json")))
print("[gpr] start", flush=True)
print("[gpr] phase=run", flush=True)
job = os.path.join(a.bundle_dir, "job")
code = subprocess.call([sys.executable, "-u", m["entry"]] + m["args"], cwd=job)
for o in m["outputs"]:
    if os.path.exists(os.path.join(job, o)):
        shutil.copytree(os.path.join(job, o), os.path.join(a.out_dir, o), dirs_exist_ok=True)
os.makedirs(os.path.join(a.out_dir, "_gpr"), exist_ok=True)
json.dump({"exit_code": code}, open(os.path.join(a.out_dir, "_gpr", "result.json"), "w"))
open(os.path.join(a.out_dir, "_gpr", "exit_code"), "w").write("%d\\n" % code)
print("[gpr] exit_code=%d" % code, flush=True)
print("[gpr] done", flush=True)
sys.exit(code)
'''


def make_bundle(tmp: Path, run_id: str, steps: int) -> tuple[Bundle, JobSpec]:
    src = tmp / "src"
    src.mkdir()
    (src / "train.py").write_text(TRAIN)
    spec = JobSpec(source=src / "train.py", kind="script", args=[str(steps)], gpu="T4", max_hours=0.1)
    try:
        from gpu_rich.bundle import build_bundle

        return build_bundle(spec, run_id, tmp / "b"), spec
    except ImportError:
        pass
    manifest = {"schema": 1, "run_id": run_id, "kind": "script", "entry": "train.py", "args": [str(steps)],
                "dependencies": [], "outputs": ["outputs"], "env": {}, "secret_names": [], "max_seconds": 360}
    path = tmp / f"{run_id}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in (("manifest.json", json.dumps(manifest).encode()), ("runner.py", STUB_RUNNER.encode()),
                           ("job/train.py", TRAIN.encode())):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return Bundle(path=path, sha256="0" * 64, size_bytes=path.stat().st_size, manifest=manifest), spec


def colab(*args: str, timeout: float = 60, input: str = "") -> str:
    p = subprocess.run(["colab", *args], input=input, capture_output=True, text=True, timeout=timeout)
    return p.stdout + p.stderr


def session_listed(name: str) -> bool:
    return f"[{name}]" in colab("sessions")


class Guard:
    """Stops the session in `finally` and, whatever happens, after SESSION_LIMIT_S."""

    def __init__(self, name: str):
        self.name = name
        self.timer = threading.Timer(SESSION_LIMIT_S, self.stop)
        self.timer.daemon = True

    def stop(self):
        try:
            colab("stop", "-s", self.name)
        except Exception:
            pass

    def __enter__(self):
        self.timer.start()
        return self

    def __exit__(self, *exc):
        self.timer.cancel()
        self.stop()


def test_t4_run_end_to_end(tmp_path):
    run_id = "live-" + uuid.uuid4().hex[:6]
    bundle, spec = make_bundle(tmp_path, run_id, steps=12)
    b = ColabBackend()
    with Guard(f"gpr-{run_id}"):
        t0 = time.time()
        ref = b.submit(bundle, spec, run_id)
        t_submit = time.time() - t0
        print(f"\nsubmit {t_submit:.1f}s")
        assert t_submit < 240
        seen = []
        end = time.time() + 240
        while time.time() < end:
            st = b.status(ref)
            seen.append(st.state)
            if st.state.finished:
                break
            time.sleep(5)
        print(f"states {[s.value for s in seen]} finished after {time.time() - t0:.1f}s")
        # A status exec can take up to ~60 s when the CLI's websocket hangs and is retried,
        # so a short job may already be done at the first look.
        assert seen.count(RunState.running) + 1 == len(seen)
        assert st.state == RunState.succeeded, st
        lines = list(b.logs(ref))
        print("log tail", lines[-4:])
        assert any(line.startswith("[gpr] start") for line in lines) and lines[-1] == "[gpr] done" and "[gpr] exit_code=0" in lines
        assert any(line.startswith("gpu: Tesla T4") for line in lines)
        t1 = time.time()
        files = b.pull(ref, tmp_path / "dest")
        print(f"pull {time.time() - t1:.1f}s; total {time.time() - t0:.1f}s")
        names = {str(p.relative_to(tmp_path / "dest")) for p in files}
        assert {"_gpr/result.json", "_gpr/log.txt", "outputs/model.txt"} <= names
        assert not session_listed(ref.id)


def test_cancel_running_job(tmp_path):
    run_id = "live-" + uuid.uuid4().hex[:6]
    bundle, spec = make_bundle(tmp_path, run_id, steps=60)
    b = ColabBackend()
    with Guard(f"gpr-{run_id}"):
        t0 = time.time()
        ref = b.submit(bundle, spec, run_id)
        print(f"\nsubmit {time.time() - t0:.1f}s")
        time.sleep(10)
        assert b.status(ref).state == RunState.running
        # Evidence for the watchdog: does the detached launcher see the runtime service address?
        probe = colab("exec", "-s", ref.id, "--timeout", "0", timeout=90, input=(
            "import os\n"
            "pid = open('/content/gpr/%s/launcher.pid').read().strip()\n"
            "env = open('/proc/%%s/environ' %% pid, 'rb').read().split(b'\\0')\n"
            "print('launcher_has_TBE_RUNTIME_ADDR', any(e.startswith(b'TBE_RUNTIME_ADDR=') for e in env))\n"
        ) % run_id)
        print("probe:", probe.strip()[-200:])
        t1 = time.time()
        b.cancel(ref)
        print(f"cancel {time.time() - t1:.1f}s")
        assert not session_listed(ref.id)
        assert b.status(ref).state == RunState.unknown
        b.cancel(ref)  # safe twice


@pytest.mark.skipif(os.environ.get("GPU_RICH_LIVE_WATCHDOG") != "1",
                    reason="spends one more session; set GPU_RICH_LIVE_WATCHDOG=1")
def test_watchdog_releases_unpulled_session(tmp_path):
    """The launcher releases the runtime by itself when nobody pulls after the job ends."""
    run_id = "live-" + uuid.uuid4().hex[:6]
    bundle, spec = make_bundle(tmp_path, run_id, steps=2)
    b = ColabBackend()
    b.release_after_s = 30
    with Guard(f"gpr-{run_id}"):
        t0 = time.time()
        ref = b.submit(bundle, spec, run_id)
        print(f"\nsubmit {time.time() - t0:.1f}s")
        gone = None
        end = time.time() + 180
        while time.time() < end:  # only `colab sessions`: status/logs would count as a visit
            time.sleep(10)
            if not session_listed(ref.id):
                gone = time.time() - t0
                break
        print(f"session released by the watchdog after {gone}s" if gone else "watchdog did NOT release")
        assert gone is not None
