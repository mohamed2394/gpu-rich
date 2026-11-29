"""Live tests for the Modal adapter. They spend real credits (about $0.01 per run).

    GPU_RICH_LIVE=1 uv run --group dev pytest tests/live/test_modal_live.py -q -m live -x

Rules: T4 only, each job under 2 minutes, sandbox timeout <= 300 s, cleanup in `finally`.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
import time
import uuid
from pathlib import Path

import pytest

from gpu_rich.models import Bundle, JobSpec, RunState

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("GPU_RICH_LIVE") != "1", reason="set GPU_RICH_LIVE=1 to run live tests"),
]

TRAIN = '''\
import os, subprocess, sys, time
steps = int(sys.argv[sys.argv.index("--steps") + 1])
try:
    print("nvidia-smi:", subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip())
except OSError:
    print("nvidia-smi: missing")
os.makedirs("outputs", exist_ok=True)
for i in range(steps):
    print(f"step {i + 1}/{steps}", flush=True)
    with open("outputs/progress.txt", "a") as f:
        f.write(f"{i + 1}\\n")
    time.sleep(3)
open("outputs/result.txt", "w").write("done\\n")
'''

STUB_RUNNER = '''\
import argparse, json, os, subprocess, sys, shutil
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir"); p.add_argument("--out-dir"); p.add_argument("--secrets-file")
a = p.parse_args()
man = json.load(open(os.path.join(a.bundle_dir, "manifest.json")))
print("[gpr] start", flush=True); print("[gpr] phase=run", flush=True)
job = os.path.join(a.bundle_dir, "job")
code = subprocess.call([sys.executable, "-u", man["entry"]] + man["args"], cwd=job)
os.makedirs(os.path.join(a.out_dir, "_gpr"), exist_ok=True)
if os.path.isdir(os.path.join(job, "outputs")):
    shutil.copytree(os.path.join(job, "outputs"), os.path.join(a.out_dir, "outputs"), dirs_exist_ok=True)
json.dump({"exit_code": code}, open(os.path.join(a.out_dir, "_gpr", "result.json"), "w"))
open(os.path.join(a.out_dir, "_gpr", "exit_code"), "w").write("%d\\n" % code)
print("[gpr] exit_code=%d" % code, flush=True); print("[gpr] done", flush=True)
sys.exit(code)
'''


def make_bundle(spec: JobSpec, run_id: str, dest: Path) -> Bundle:
    try:
        from gpu_rich.bundle import build_bundle
    except ImportError:
        build_bundle = None
    if build_bundle is not None:
        return build_bundle(spec, run_id, dest)
    manifest = {"schema": 1, "run_id": run_id, "kind": "script", "entry": spec.source.name, "args": spec.args,
                "dependencies": [], "requires_python": None, "outputs": spec.outputs, "env": {},
                "secret_names": [], "max_seconds": int(spec.max_hours * 3600), "created_at": "now"}
    path = dest / f"{run_id}.tar.gz"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, data in (("manifest.json", json.dumps(manifest).encode()), ("runner.py", STUB_RUNNER.encode()),
                           (f"job/{spec.source.name}", spec.source.read_bytes())):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return Bundle(path=path, sha256="0" * 64, size_bytes=path.stat().st_size, manifest=manifest)


def app_state(app_id: str) -> str | None:
    out = subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True, check=True).stdout
    for row in json.loads(out):
        if row["app_id"] == app_id:
            return row["state"]
    return None


@pytest.fixture
def backend():
    from gpu_rich.backends.modal import ModalBackend

    be = ModalBackend()
    if not be.doctor().ok:
        pytest.skip("Modal is not signed in")
    return be


def new_job(tmp_path: Path, steps: int) -> tuple[JobSpec, str]:
    src = tmp_path / "train.py"
    src.write_text(TRAIN)
    # max_hours 2 min -> sandbox timeout 180 s (rule: <= 300 s)
    spec = JobSpec(source=src, kind="script", args=["--steps", str(steps)], gpu="T4", max_hours=2 / 60)
    return spec, "live-" + time.strftime("%H%M%S-") + uuid.uuid4().hex[:4]


def wait_for(be, ref, states, deadline_s):
    t0, seen = time.time(), []
    while time.time() - t0 < deadline_s:
        st = be.status(ref)
        seen.append(st.state)
        if st.state in states:
            return st, seen, time.time() - t0
        time.sleep(3)
    raise AssertionError(f"no state in {states} after {deadline_s} s; seen {seen}")


def cleanup(be, ref):
    be.cancel(ref)  # terminate + app stop; safe when already done
    be._vol_remove(ref.extra["run_dir"])


def test_t4_end_to_end(backend, tmp_path):
    spec, run_id = new_job(tmp_path, steps=8)  # about 25 s of work
    bundle = make_bundle(spec, run_id, tmp_path / "bundle")
    t0 = time.time()
    ref = backend.submit(bundle, spec, run_id)
    submit_s = time.time() - t0
    try:
        assert ref.id.startswith("sb-") and ref.extra["app"] == f"gpr-{run_id}"
        assert submit_s < 30, f"submit took {submit_s:.1f} s"
        st, seen, end_s = wait_for(backend, ref, {s for s in RunState if s.finished}, 240)
        print(f"\n[live] submit {submit_s:.1f} s, finished after {end_s:.1f} s, states {seen}")
        assert RunState.running in seen or RunState.queued in seen
        assert st.state == RunState.succeeded, st
        time.sleep(4)  # the log store lags the exit status
        lines = list(backend.logs(ref))
        assert any(line.startswith("[gpr] start") for line in lines)
        assert "[gpr] exit_code=0" in lines and "step 8/8" in lines
        assert any("Tesla T4" in line or "T4" in line for line in lines), lines[:10]
        dest = tmp_path / "pulled"
        files = backend.pull(ref, dest)
        rels = {str(p.relative_to(dest)) for p in files}
        assert {"_gpr/result.json", "_gpr/log.txt", "outputs/result.txt"} <= rels, rels
        assert json.loads((dest / "_gpr/result.json").read_text())["exit_code"] == 0
        assert backend._vol_list(ref.extra["run_dir"]) == []
        time.sleep(2)
        assert app_state(ref.extra["app_id"]) == "stopped"
    finally:
        cleanup(backend, ref)


def test_t4_cancel_running(backend, tmp_path):
    spec, run_id = new_job(tmp_path, steps=30)  # would take 90 s; cancelled early
    bundle = make_bundle(spec, run_id, tmp_path / "bundle")
    ref = backend.submit(bundle, spec, run_id)
    try:
        wait_for(backend, ref, {RunState.running}, 120)
        time.sleep(3)
        t0 = time.time()
        backend.cancel(ref)
        cancel_s = time.time() - t0
        backend.cancel(ref)  # safe twice
        st = backend.status(ref)
        print(f"\n[live] cancel took {cancel_s:.1f} s, status {st}")
        assert st.state == RunState.cancelled
        time.sleep(2)
        assert app_state(ref.extra["app_id"]) == "stopped"
        files = backend.pull(ref, tmp_path / "partial")  # partial outputs stay on the Volume
        assert any(p.name == "log.txt" for p in files)
        assert backend._vol_list(ref.extra["run_dir"]) == []
    finally:
        cleanup(backend, ref)
