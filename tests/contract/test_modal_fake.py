"""Contract tests for the Modal adapter. Every SDK call is faked; no network.

The fake "sandbox" really runs the adapter's bash launcher on this machine, with /vol
and /tmp/gpr rewritten to temp folders, against a stub runner. So the launcher itself
(extract, tee to _gpr/log.txt, exit code fallback, secrets file) is tested here.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpu_rich.backends import modal as mb
from gpu_rich.backends.base import Backend, BackendError
from gpu_rich.models import Bundle, JobSpec, RemoteRef, RunState

SECRET = "s3cr3t-value-0123456789"

STUB_RUNNER = '''\
import argparse, json, os, subprocess, sys
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--secrets-file")
a = p.parse_args()
secrets = {}
if a.secrets_file:
    with open(a.secrets_file) as f:
        secrets = json.load(f)
    os.remove(a.secrets_file)
man = json.load(open(os.path.join(a.bundle_dir, "manifest.json")))
print("[gpr] start run_id=%s" % man["run_id"], flush=True)
print("[gpr] phase=run", flush=True)
job = os.path.join(a.bundle_dir, "job")
env = dict(os.environ, **secrets)
code = subprocess.call([sys.executable, "-u", "train.py"] + man["args"], cwd=job, env=env)
os.makedirs(os.path.join(a.out_dir, "_gpr"), exist_ok=True)
if os.path.isdir(os.path.join(job, "outputs")):
    import shutil
    shutil.copytree(os.path.join(job, "outputs"), os.path.join(a.out_dir, "outputs"), dirs_exist_ok=True)
json.dump({"exit_code": code, "error": None if code == 0 else "job exited with code %d" % code,
           "secrets_file_given": bool(a.secrets_file)},
          open(os.path.join(a.out_dir, "_gpr", "result.json"), "w"))
open(os.path.join(a.out_dir, "_gpr", "exit_code"), "w").write("%d\\n" % code)
print("[gpr] exit_code=%d" % code, flush=True)
print("[gpr] done", flush=True)
sys.exit(code)
'''

TRAIN = '''\
import os, sys
code = int(sys.argv[sys.argv.index("--exit") + 1]) if "--exit" in sys.argv else 0
print("epoch 1 loss=0.5")
print("a warning", file=sys.stderr)
os.makedirs("outputs", exist_ok=True)
open("outputs/out.txt", "w").write("trained\\n")
open("outputs/secret_seen.txt", "w").write(str(os.environ.get("HF_TOKEN") == %r))
sys.exit(code)
''' % SECRET


def make_bundle(tmp: Path, run_id: str, args: list[str] | None = None, broken: bool = False) -> Bundle:
    manifest = {"schema": 1, "run_id": run_id, "kind": "script", "entry": "train.py", "args": args or [],
                "dependencies": [], "requires_python": None, "outputs": ["outputs"], "env": {},
                "secret_names": [], "max_seconds": 60, "created_at": "2026-11-29T00:00:00Z"}
    path = tmp / f"{run_id}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, text in (("manifest.json", json.dumps(manifest)), ("runner.py", STUB_RUNNER), ("job/train.py", TRAIN)):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    if broken:
        path.write_bytes(b"not a tarball")
    return Bundle(path=path, sha256="0" * 64, size_bytes=path.stat().st_size, manifest=manifest)


class FakeSecret:
    def __init__(self, values):
        self.values = dict(values)


class FakeModal(mb.ModalBackend):
    """ModalBackend with every private SDK method replaced. The Volume is a temp folder."""

    _poll_interval = 0.0

    def __init__(self, tmp: Path, start_now: bool = True):
        self.tmp = tmp
        self.vol = tmp / "volume"
        self.vol.mkdir(parents=True, exist_ok=True)
        self.start_now = start_now
        self.sandboxes: dict[str, dict] = {}
        self.secrets_made: list[dict] = []
        self.created: list[dict] = []
        self.stopped: list[str] = []
        self.terminated: list[str] = []
        self.hello_error: Exception | None = None

    def _sdk(self):
        return object()

    # Volume
    def _vol_upload(self, local, remote):
        dst = self.vol / remote
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dst)

    def _vol_write(self, remote, data):
        dst = self.vol / remote
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    def _vol_list(self, path):
        root = self.vol / path
        if not root.is_dir():
            return []
        return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())

    def _vol_read(self, path):
        p = self.vol / path
        return p.read_bytes() if p.is_file() else None

    def _vol_remove(self, path):
        p = self.vol / path
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()

    # Auth and billing
    def _hello(self):
        if self.hello_error:
            raise self.hello_error
        return "ws-test"

    def _credits_used(self):
        return 26.12

    # Sandbox
    def _make_secret(self, values):
        self.secrets_made.append(dict(values))
        return FakeSecret(values)

    def _create_sandbox(self, app_name, command, python, packages, gpu, timeout, secrets, tags):
        sb_id = f"sb-{len(self.sandboxes) + 1:04d}"
        self.created.append(dict(app_name=app_name, command=command, python=python, packages=packages, gpu=gpu,
                                 timeout=timeout, secrets=secrets, tags=tags))
        self.sandboxes[sb_id] = {"code": None, "entries": [], "command": command, "secrets": secrets}
        if self.start_now:
            self.run(sb_id)
        return sb_id, f"ap-{app_name}"

    def run(self, sb_id):
        """Run the launcher locally, like the container would."""
        sb = self.sandboxes[sb_id]
        work = self.tmp / f"work-{sb_id}"
        script = sb["command"][2].replace("/tmp/gpr_secrets.json", str(self.tmp / f"secrets-{sb_id}.json"))
        script = script.replace(mb.WORK, str(work)).replace(mb.MOUNT + "/", str(self.vol) + "/")
        shim = self.tmp / "bin"
        shim.mkdir(exist_ok=True)
        if not (shim / "python").exists():
            (shim / "python").symlink_to(sys.executable)
        env = dict(os.environ, PATH=f"{shim}{os.pathsep}{os.environ['PATH']}")
        for s in sb["secrets"]:
            env.update(s.values)
        proc = subprocess.run(sb["command"][:2] + [script], capture_output=True, text=True, env=env)
        t0 = datetime.now(timezone.utc)
        entries = [(t0, "system", "Sandbox started\n")]
        for i, line in enumerate(proc.stdout.splitlines(keepends=True)):
            entries.append((t0 + timedelta(seconds=i + 1), "stdout", line))
        if proc.stderr:
            entries.append((t0 + timedelta(seconds=999), "stderr", proc.stderr))
        sb["entries"], sb["code"] = entries, proc.returncode

    def _poll(self, sb_id):
        if sb_id not in self.sandboxes:
            raise mb._Missing(sb_id)
        return self.sandboxes[sb_id]["code"]

    def _terminate(self, sb_id):
        self.terminated.append(sb_id)
        sb = self.sandboxes.get(sb_id)
        if sb and sb["code"] is None:
            sb["code"] = 137

    def _log_entries(self, sb_id, since):
        if sb_id not in self.sandboxes:
            raise mb._Missing(sb_id)
        return [e for e in self.sandboxes[sb_id]["entries"] if e[0] >= since]

    def _app_stop(self, app):
        self.stopped.append(app)


def spec_for(tmp: Path, **kw) -> JobSpec:
    src = tmp / "train.py"
    src.write_text(TRAIN)
    return JobSpec(source=src, kind="script", **kw)


@pytest.fixture
def fake(tmp_path):
    return FakeModal(tmp_path)


def submit(fake, tmp, run_id="r1", args=None, secrets=None, **kw):
    bundle = make_bundle(tmp, run_id, args)
    return fake.submit(bundle, spec_for(tmp, **kw), run_id, secrets)


def test_is_a_backend(fake):
    assert isinstance(fake, Backend)
    assert mb.ModalBackend.name == "modal"


def test_happy_path(fake, tmp_path, capfd):
    ref = submit(fake, tmp_path, max_hours=0.5)
    assert ref.backend == "modal" and ref.id == "sb-0001"
    assert ref.extra["app"] == "gpr-r1" and ref.extra["volume"] == "gpu-rich-runs"
    assert ref.extra["run_dir"] == "runs/r1" and ref.extra["run_id"] == "r1" and ref.extra["app_id"]
    c = fake.created[0]
    assert c["gpu"] == "T4" and c["python"] == "3.12" and c["packages"] == ["uv"]
    assert c["timeout"] == 1800 + 180
    assert c["command"][:2] == ["bash", "-c"]
    assert "--bundle-dir /tmp/gpr --out-dir /vol/runs/r1/out" in c["command"][2]

    ref = RemoteRef.model_validate_json(ref.model_dump_json())  # as read back by a new process
    st = fake.status(ref)
    assert st.state == RunState.succeeded and st.exit_code == 0

    lines = list(fake.logs(ref))
    assert lines[0].startswith("[gpr] start run_id=r1")
    assert "epoch 1 loss=0.5" in lines and "a warning" in lines
    assert "[gpr] exit_code=0" in lines and lines[-1] == "[gpr] done"
    assert not any("Sandbox started" in line for line in lines)  # system lines are dropped
    assert list(fake.logs(ref, follow=True)) == lines

    # the launcher tees everything to the Volume
    stored = (fake.vol / "runs/r1/out/_gpr/log.txt").read_text().splitlines()
    assert stored == lines

    dest = tmp_path / "pulled"
    files = fake.pull(ref, dest)
    rels = {str(p.relative_to(dest)) for p in files}
    assert {"_gpr/result.json", "_gpr/exit_code", "_gpr/log.txt", "outputs/out.txt"} <= rels
    assert "bundle.tar.gz" not in " ".join(rels)
    assert (dest / "outputs/out.txt").read_text() == "trained\n"
    # finished run: the app is stopped and the run folder is gone
    assert fake.stopped == ["ap-gpr-r1"]
    assert not (fake.vol / "runs/r1").exists()
    out = capfd.readouterr()
    assert out.out == "" and out.err == ""


def test_failing_job(fake, tmp_path):
    ref = submit(fake, tmp_path, args=["--exit", "3"])
    st = fake.status(ref)
    assert st.state == RunState.failed and st.exit_code == 3
    assert "code 3" in (st.message or "")
    assert "[gpr] exit_code=3" in list(fake.logs(ref))


def test_queued_then_running_then_done(tmp_path):
    fake = FakeModal(tmp_path, start_now=False)
    ref = submit(fake, tmp_path)
    assert fake.status(ref).state == RunState.queued
    (fake.vol / "runs/r1/out/_gpr").mkdir(parents=True)
    (fake.vol / "runs/r1/out/_gpr/log.txt").write_text("")
    assert fake.status(ref).state == RunState.running
    # pull of a running run copies what exists and releases nothing
    fake.pull(ref, tmp_path / "early")
    assert fake.stopped == [] and (fake.vol / "runs/r1").exists()
    fake.run(ref.id)
    assert fake.status(ref).state == RunState.succeeded


def test_killed_137_without_runner_result(tmp_path):
    fake = FakeModal(tmp_path, start_now=False)
    ref = submit(fake, tmp_path)
    fake.sandboxes[ref.id]["code"] = 137  # killed before the runner wrote anything
    st = fake.status(ref)
    assert st.state == RunState.failed and st.exit_code == 137 and st.message == mb.KILLED


def test_launcher_writes_exit_code_when_runner_cannot(tmp_path):
    fake = FakeModal(tmp_path)
    bundle = make_bundle(tmp_path, "bad", broken=True)
    ref = fake.submit(bundle, spec_for(tmp_path), "bad")
    assert (fake.vol / "runs/bad/out/_gpr/exit_code").read_text().strip() == "98"
    st = fake.status(ref)
    assert st.state == RunState.failed and st.exit_code == 98
    lines = list(fake.logs(ref))
    assert "[gpr] exit_code=98" in lines and lines[-1] == "[gpr] done"


def test_runner_exit_code_beats_sandbox_code(fake, tmp_path):
    ref = submit(fake, tmp_path, args=["--exit", "2"])
    fake.sandboxes[ref.id]["code"] = 0  # the Volume result is the truth
    assert fake.status(ref).exit_code == 2


def test_unknown_sandbox_with_volume_result(fake, tmp_path):
    ref = submit(fake, tmp_path)
    del fake.sandboxes[ref.id]
    st = fake.status(ref)
    assert st.state == RunState.succeeded and st.exit_code == 0
    # Modal has no logs any more: the Volume copy is used
    lines = list(fake.logs(ref))
    assert lines[-1] == "[gpr] done"
    assert list(fake.logs(ref, follow=True))[-1] == "[gpr] done"


def test_unknown_sandbox_without_volume_result(fake, tmp_path):
    ref = RemoteRef(backend="modal", id="sb-gone", extra={"app": "gpr-x", "app_id": "ap-x", "volume": mb.VOLUME,
                                                          "run_dir": "runs/x", "run_id": "x"})
    assert fake.status(ref).state == RunState.unknown
    assert list(fake.logs(ref)) == []
    with pytest.raises(BackendError):
        fake.pull(ref, tmp_path / "d")


def test_cancel_twice_and_status(tmp_path):
    fake = FakeModal(tmp_path, start_now=False)
    ref = submit(fake, tmp_path)
    fake.cancel(ref)
    assert fake.terminated == [ref.id] and fake.stopped == ["ap-gpr-r1"]
    assert (fake.vol / "runs/r1/cancelled").exists()
    fake.cancel(ref)  # safe twice
    assert fake.terminated == [ref.id]
    st = fake.status(ref)
    assert st.state == RunState.cancelled
    assert (fake.vol / "runs/r1/bundle.tar.gz").exists()  # Volume files stay after cancel


def test_cancel_missing_sandbox_is_success(fake):
    ref = RemoteRef(backend="modal", id="sb-gone", extra={"app": "gpr-x", "app_id": "ap-x", "run_dir": "runs/x"})
    fake.cancel(ref)
    fake.cancel(ref)
    assert fake.terminated == []


def test_cancel_after_finish_keeps_result(fake, tmp_path):
    ref = submit(fake, tmp_path)
    fake.cancel(ref)
    assert fake.terminated == []
    assert fake.status(ref).state == RunState.succeeded


def test_secrets_only_through_secret_from_dict(fake, tmp_path):
    ref = submit(fake, tmp_path, secrets={"HF_TOKEN": SECRET})
    assert fake.secrets_made == [{"HF_TOKEN": SECRET}]
    c = fake.created[0]
    assert SECRET not in json.dumps(c["command"]) and SECRET not in c["app_name"]
    assert SECRET not in json.dumps(c["tags"])
    assert SECRET not in ref.model_dump_json()
    assert "HF_TOKEN" in c["command"][2]  # the name only
    # the job got the value from the environment; the runner got a secrets file to mask it
    assert (fake.vol / "runs/r1/out/outputs/secret_seen.txt").read_text() == "True"
    assert json.loads((fake.vol / "runs/r1/out/_gpr/result.json").read_text())["secrets_file_given"] is True
    assert not (tmp_path / "secrets-sb-0001.json").exists()


def test_bad_secret_name(fake, tmp_path):
    with pytest.raises(BackendError) as e:
        submit(fake, tmp_path, secrets={"BAD NAME; rm -rf /": "x"})
    assert e.value.kind == "usage" and fake.created == []


def test_no_secrets_no_secret_object(fake, tmp_path):
    submit(fake, tmp_path)
    assert fake.secrets_made == [] and fake.created[0]["secrets"] == []
    assert "--secrets-file" not in fake.created[0]["command"][2]


@pytest.mark.parametrize("gpu,expected", [("t4", "T4"), ("A10G", "A10G"), ("none", None), (None, "T4")])
def test_gpu_choice(fake, tmp_path, gpu, expected):
    submit(fake, tmp_path, gpu=gpu)
    assert fake.created[0]["gpu"] == expected


def test_min_vram_picks_cheapest_fit(fake, tmp_path):
    submit(fake, tmp_path, min_vram_gb=20)
    assert fake.created[0]["gpu"] == "L4"


def test_unsupported_gpu(fake, tmp_path):
    with pytest.raises(BackendError) as e:
        submit(fake, tmp_path, gpu="H100")
    assert e.value.kind == "usage" and "T4" in str(e.value)
    assert fake.created == [] and not (fake.vol / "runs").exists()


def test_notebook_image_and_timeout_cap(fake, tmp_path):
    bundle = make_bundle(tmp_path, "nb")
    nb = tmp_path / "x.ipynb"
    nb.write_text("{}")
    fake.start_now = False
    fake.submit(bundle, JobSpec(source=nb, kind="notebook", max_hours=30, requires_python=">=3.10,<3.12"), "nb")
    c = fake.created[0]
    assert c["packages"] == ["uv", "papermill", "ipykernel"]
    assert c["timeout"] == 24 * 3600 and c["python"] == "3.11"


@pytest.mark.parametrize("req,py", [(None, "3.12"), (">=3.11", "3.12"), (">=3.13", "3.13"), ("==3.10.*", "3.10"),
                                    ("~=3.11", "3.11"), ("<3.12", "3.11"), ("garbage", "3.12")])
def test_python_version(req, py):
    assert mb._python_version(req) == py


def test_python_version_unsupported():
    with pytest.raises(BackendError):
        mb._python_version("==3.8")


def test_doctor_ok(fake):
    a = fake.doctor()
    assert a.ok and a.account == "ws-test"


def test_doctor_bad_token(fake):
    fake.hello_error = RuntimeError("Token not found")
    a = fake.doctor()
    assert not a.ok and a.fix == "modal token new" and "Token not found" in a.detail


def test_doctor_sdk_missing(tmp_path, monkeypatch):
    import importlib

    real = importlib.import_module

    def fake_import(name, *a, **kw):
        if name == "modal":
            raise ImportError("No module named 'modal'")
        return real(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(BackendError) as e:
        mb.ModalBackend().doctor()
    assert e.value.kind == "auth" and "modal" in (e.value.fix or "")


def test_offers_and_quota(fake):
    offers = fake.offers()
    assert offers[0].gpu == "T4" and offers[0].vram_gb == 16
    assert len(offers) >= 3
    assert all(not o.free and o.usd_per_hour > 0 and o.max_hours == 24 and o.note for o in offers)
    q = fake.quota()
    assert q.unit == "usd" and q.used == 26.12 and q.remaining is None


def test_quota_none_when_billing_fails(fake, monkeypatch):
    monkeypatch.setattr(fake, "_credits_used", lambda: (_ for _ in ()).throw(RuntimeError("no access")))
    assert fake.quota() is None


def test_import_does_not_import_or_shadow_sdk():
    code = (
        "import sys\n"
        "import gpu_rich.backends.modal as m\n"
        "assert 'modal' not in sys.modules, 'SDK imported at module import time'\n"
        "sdk = m.ModalBackend()._sdk()\n"
        "assert sdk.__name__ == 'modal' and hasattr(sdk, 'Sandbox') and 'gpu_rich' not in sdk.__file__\n"
        "import modal\n"
        "assert modal is sdk\n"
        "from gpu_rich.backends import get\n"
        "assert type(get('modal')).__name__ == 'ModalBackend'\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
