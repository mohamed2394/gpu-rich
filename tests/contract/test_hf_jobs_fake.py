"""Contract tests for the Hugging Face Jobs adapter. No network, no SDK calls.

The fake replaces the adapter's private SDK methods. Its `run_job` really runs the
adapter's inline launcher locally, against a tmp folder that acts as the bucket.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpu_rich.backends import hf_jobs as hf
from gpu_rich.backends.base import Backend, BackendError
from gpu_rich.backends.hf_jobs import HFJobsBackend
from gpu_rich.models import Bundle, JobSpec, RemoteRef, RunState

SECRET_VALUE = "s3cr3t-value-0123456789"

STUB_RUNNER = '''\
import argparse, json, os, shutil, subprocess, sys
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir")
p.add_argument("--out-dir")
p.add_argument("--secrets-file")
a = p.parse_args()
with open(os.path.join(a.bundle_dir, "manifest.json")) as f:
    manifest = json.load(f)
env = dict(os.environ)
if a.secrets_file:
    with open(a.secrets_file) as f:
        env.update(json.load(f))
    os.remove(a.secrets_file)
print("[gpr] start", flush=True)
print("[gpr] phase=run", flush=True)
job = os.path.join(a.bundle_dir, "job")
code = subprocess.call([sys.executable, "-u", manifest["entry"]] + manifest["args"], cwd=job, env=env)
if os.path.isdir(os.path.join(job, "outputs")):
    shutil.copytree(os.path.join(job, "outputs"), os.path.join(a.out_dir, "outputs"))
os.makedirs(os.path.join(a.out_dir, "_gpr"), exist_ok=True)
with open(os.path.join(a.out_dir, "_gpr", "result.json"), "w") as f:
    json.dump({"exit_code": code}, f)
with open(os.path.join(a.out_dir, "_gpr", "exit_code"), "w") as f:
    f.write(str(code))
print("[gpr] exit_code=%d" % code, flush=True)
print("[gpr] done", flush=True)
sys.exit(code)
'''

TRAIN = '''\
import os, sys
print("epoch 1 loss=0.5", flush=True)
print("secret seen:", "yes" if os.environ.get("MY_SECRET") else "no", "len", len(os.environ.get("MY_SECRET", "")))
os.makedirs("outputs", exist_ok=True)
with open("outputs/model.txt", "w") as f:
    f.write("weights")
sys.exit(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
'''


def make_bundle(tmp: Path, run_id: str = "r1", exit_code: int = 0, extra_members=None) -> Bundle:
    manifest = {"schema": 1, "run_id": run_id, "kind": "script", "entry": "train.py", "args": [str(exit_code)],
                "dependencies": [], "requires_python": None, "outputs": ["outputs"], "env": {},
                "secret_names": ["MY_SECRET"], "max_seconds": 3600, "created_at": "2026-11-29T00:00:00Z"}
    path = tmp / f"{run_id}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in [("manifest.json", json.dumps(manifest)), ("runner.py", STUB_RUNNER),
                           ("job/train.py", TRAIN)] + list(extra_members or []):
            raw = data.encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(raw))
    data = path.read_bytes()
    return Bundle(path=path, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), manifest=manifest)


def spec(tmp: Path, **kw) -> JobSpec:
    src = tmp / "train.py"
    src.write_text(TRAIN)
    return JobSpec(source=src, kind="script", **kw)


class HTTPError(Exception):
    def __init__(self, status: int, text: str = "error"):
        super().__init__(text)
        self.response = SimpleNamespace(status_code=status)


def hw(name, model, qty, vram, per_min):
    acc = None if model is None else SimpleNamespace(type="gpu", model=model, quantity=str(qty), vram=f"{vram} GB",
                                                     manufacturer="Nvidia")
    return SimpleNamespace(name=name, accelerator=acc, unit_cost_usd=per_min, unit_label="minute")


HARDWARE = [
    hw("cpu-basic", None, 0, 0, 0.000167),
    hw("t4-small", "T4", 1, 16, 0.006667),
    hw("t4-medium", "T4", 1, 16, 0.01),
    hw("a10g-small", "A10G", 1, 24, 0.016667),
    hw("a10g-large", "A10G", 1, 24, 0.025),
    hw("a10g-largex2", "A10G", 2, 48, 0.05),
    hw("a100-large", "A100", 1, 80, 0.041667),
    hw("l4x1", "L4", 1, 24, 0.013333),
    hw("l40sx1", "L40S", 1, 48, 0.03),
    hw("rtx-pro-6000", "RTX PRO 6000", 1, 96, 0.045833),
]


class FakeHF(HFJobsBackend):
    """Replaces every private SDK method. `bucket_root` is a local folder acting as storage."""

    def __init__(self, tmp: Path, who=None, hardware=None):
        super().__init__()
        self.tmp = tmp
        self.bucket_root = tmp / "buckets"
        self.work = tmp / "work"
        self.who = who if who is not None else {"name": "alice", "canPay": True}
        self.hardware = HARDWARE if hardware is None else hardware
        self.jobs: dict[str, dict] = {}
        self.calls: list[tuple] = []
        self.created: list[str] = []
        self.run_error: Exception | None = None
        self.cancel_error_after_finish = HTTPError(400, "job already finished")

    # storage helpers
    def _bdir(self, bucket_id: str) -> Path:
        return self.bucket_root / bucket_id

    def _whoami(self):
        self.calls.append(("whoami",))
        if isinstance(self.who, Exception):
            raise self._convert(self.who, "check the token")
        return self.who

    def _list_hardware(self):
        self.calls.append(("hardware",))
        if isinstance(self.hardware, Exception):
            raise self._convert(self.hardware, "list the Jobs hardware")
        return self.hardware

    def _ensure_bucket(self, bucket_id):
        self.created.append(bucket_id)
        self._bdir(bucket_id).mkdir(parents=True, exist_ok=True)

    def _upload(self, bucket_id, local, remote):
        target = self._bdir(bucket_id) / remote
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(local).read_bytes())

    def _run_job(self, *, volume, **kwargs):
        self.calls.append(("run_job", dict(kwargs, volume=volume)))
        if self.run_error is not None:
            raise self._convert(self.run_error, "start the job", list((kwargs.get("secrets") or {}).values()))
        assert kwargs["command"][:2] == ["python", "-c"]
        job_id = f"job{len(self.jobs) + 1}"
        store = self._bdir(volume["source"]) / volume["path"]
        env = {"PATH": os.environ.get("PATH", ""), **kwargs["env"], **(kwargs.get("secrets") or {}),
               "GPR_STORE": str(store), "GPR_WORK": str(self.work / job_id)}
        (self.work / job_id).mkdir(parents=True)
        proc = subprocess.run([sys.executable, "-c", kwargs["command"][2]], env=env, capture_output=True, text=True,
                              timeout=60, check=False)
        self.jobs[job_id] = {
            "stage": "COMPLETED" if proc.returncode == 0 else "ERROR",
            "message": None if proc.returncode == 0 else f"exit code {proc.returncode}",
            "logs": proc.stdout.splitlines(),
            "returncode": proc.returncode,
            "stderr": proc.stderr,
            "work": self.work / job_id,
        }
        return SimpleNamespace(id=job_id, url=f"https://huggingface.co/jobs/alice/{job_id}")

    def _inspect_job(self, job_id, namespace):
        self.calls.append(("inspect", job_id, namespace))
        if job_id not in self.jobs:
            raise self._convert(HTTPError(404), "read the job")
        j = self.jobs[job_id]
        return SimpleNamespace(id=job_id, status=SimpleNamespace(stage=j["stage"], message=j["message"]))

    def _job_logs(self, job_id, namespace, follow):
        self.calls.append(("logs", job_id, follow))
        if job_id not in self.jobs:
            raise self._convert(HTTPError(404), "read the job logs")
        yield from self.jobs[job_id]["logs"]

    def _cancel_job(self, job_id, namespace):
        self.calls.append(("cancel", job_id))
        if job_id not in self.jobs:
            raise self._convert(HTTPError(404), "cancel the job")
        j = self.jobs[job_id]
        if j["stage"] in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            raise self._convert(self.cancel_error_after_finish, "cancel the job")
        j["stage"] = "CANCELED"

    def _list_files(self, bucket_id, prefix):
        root = self._bdir(bucket_id)
        out = []
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel.startswith(prefix):
                out.append(SimpleNamespace(path=rel, type="file"))
        return out

    def _download(self, bucket_id, files):
        for f, local in files:
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            Path(local).write_bytes((self._bdir(bucket_id) / f.path).read_bytes())

    def _delete_files(self, bucket_id, paths):
        self.calls.append(("delete", list(paths)))
        for p in paths:
            (self._bdir(bucket_id) / p).unlink(missing_ok=True)


@pytest.fixture
def be(tmp_path):
    return FakeHF(tmp_path)


def run_kwargs(be: FakeHF) -> dict:
    return [c for c in be.calls if c[0] == "run_job"][-1][1]


# --------------------------------------------------------------------------- happy path and failure


def test_happy_path_end_to_end(be, tmp_path, capsys):
    assert isinstance(be, Backend)
    bundle = make_bundle(tmp_path)
    ref = be.submit(bundle, spec(tmp_path, gpu="T4", secrets=["MY_SECRET"]), "r1", {"MY_SECRET": SECRET_VALUE})
    assert be.jobs["job1"]["returncode"] == 0, be.jobs["job1"]["stderr"]
    assert ref.backend == "hf" and ref.id == "job1"
    assert ref.extra["namespace"] == "alice"
    assert ref.extra["bucket"] == "alice/gpu-rich-runs"
    assert ref.extra["run_dir"] == "runs/r1"
    assert ref.extra["flavor"] == "t4-small"

    # a new process: a fresh adapter with only the RemoteRef
    other = FakeHF(tmp_path)
    other.jobs = be.jobs
    ref = RemoteRef.model_validate_json(ref.model_dump_json())
    st = other.status(ref)
    assert st.state == RunState.succeeded and st.exit_code == 0

    lines = list(other.logs(ref))
    assert lines[0] == "[gpr] start"
    assert lines[-1] == "[gpr] done"
    assert "epoch 1 loss=0.5" in lines
    assert f"secret seen: yes len {len(SECRET_VALUE)}" in lines
    assert not any(line.startswith(hf.LAUNCH_MARK) for line in lines)

    dest = tmp_path / "dest"
    files = other.pull(ref, dest)
    assert (dest / "outputs" / "model.txt").read_text() == "weights"
    assert json.loads((dest / "_gpr" / "result.json").read_text())["exit_code"] == 0
    assert (dest / "_gpr" / "exit_code").read_text().strip() == "0"
    log = (dest / "_gpr" / "log.txt").read_text()
    assert "[gpr] done" in log and SECRET_VALUE not in log
    assert dest / "outputs" / "model.txt" in files
    # the secrets file never survives the job
    assert not (be.jobs["job1"]["work"] / "gpr-secrets.json").exists()
    # the adapter printed nothing
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_failing_job(be, tmp_path):
    ref = be.submit(make_bundle(tmp_path, exit_code=3), spec(tmp_path, gpu="T4"), "r1")
    assert be.jobs["job1"]["returncode"] == 3
    st = be.status(ref)
    assert st.state == RunState.failed and st.exit_code == 3
    dest = tmp_path / "dest"
    be.pull(ref, dest)
    assert (dest / "_gpr" / "exit_code").read_text().strip() == "3"


def test_completed_stage_with_nonzero_runner_code_is_failed(be, tmp_path):
    ref = be.submit(make_bundle(tmp_path, exit_code=0), spec(tmp_path, gpu="T4"), "r1")
    store = be.bucket_root / "alice/gpu-rich-runs/runs/r1/out/_gpr/exit_code"
    store.write_text("1")
    assert be.status(ref).state == RunState.failed


def test_exit_code_from_logs_after_storage_is_gone(be, tmp_path):
    ref = be.submit(make_bundle(tmp_path, exit_code=124), spec(tmp_path, gpu="T4"), "r1")
    be.pull(ref, tmp_path / "dest")  # deletes the remote folder
    st = be.status(ref)
    assert st.state == RunState.timed_out and st.exit_code == 124


# --------------------------------------------------------------------------- stage mapping


@pytest.mark.parametrize(
    "stage,message,code,expected",
    [
        ("SCHEDULING", None, None, RunState.queued),
        ("RUNNING", None, None, RunState.running),
        ("COMPLETED", None, None, RunState.succeeded),
        ("COMPLETED", None, "0", RunState.succeeded),
        ("COMPLETED", None, "2", RunState.failed),
        ("ERROR", "exit code 1", None, RunState.failed),
        ("ERROR", "exit code 1", "1", RunState.failed),
        ("ERROR", None, "124", RunState.timed_out),
        ("ERROR", "Job timeout reached", None, RunState.timed_out),
        ("CANCELED", None, None, RunState.cancelled),
        ("DELETED", None, None, RunState.cancelled),
        ("SOMETHING_NEW", None, None, RunState.unknown),
    ],
)
def test_stage_mapping(be, stage, message, code, expected):
    be.jobs["j"] = {"stage": stage, "message": message, "logs": []}
    if code is not None:
        p = be.bucket_root / "alice/gpu-rich-runs/runs/r/out/_gpr/exit_code"
        p.parent.mkdir(parents=True)
        p.write_text(code)
    ref = RemoteRef(backend="hf", id="j", extra={"namespace": "alice", "bucket": "alice/gpu-rich-runs",
                                                  "run_dir": "runs/r"})
    assert be.status(ref).state == expected


def test_unknown_job_is_unknown(be):
    ref = RemoteRef(backend="hf", id="missing", extra={"namespace": "alice"})
    assert be.status(ref).state == RunState.unknown
    assert list(be.logs(ref)) == []


def test_logs_follow_is_passed_and_stops_at_done(be):
    be.jobs["j"] = {"stage": "COMPLETED", "message": None,
                    "logs": ["[gpr-launch] hello", "[gpr] start", "a\r", "[gpr] done", "after done"]}
    ref = RemoteRef(backend="hf", id="j", extra={"namespace": "alice"})
    assert list(be.logs(ref, follow=True)) == ["[gpr] start", "a", "[gpr] done"]
    assert ("logs", "j", True) in be.calls


# --------------------------------------------------------------------------- job arguments


@pytest.mark.parametrize("hours,expected", [(1.0, 3600), (0.5, 1800), (2.25, 8100)])
def test_timeout_always_explicit(be, tmp_path, hours, expected):
    be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4", max_hours=hours), "r1")
    kw = run_kwargs(be)
    assert isinstance(kw["timeout"], int)
    assert kw["timeout"] == expected + hf.SETUP_MARGIN_S
    assert kw["image"] == hf.IMAGE
    assert kw["namespace"] == "alice"
    assert kw["volume"] == {"type": "bucket", "source": "alice/gpu-rich-runs", "mount_path": hf.MOUNT_PATH,
                            "path": "runs/r1", "read_only": False}


@pytest.mark.parametrize(
    "gpu,min_vram,flavor",
    [
        ("T4", None, "t4-small"),
        ("t4", None, "t4-small"),
        ("A10G", None, "a10g-small"),
        ("A100", None, "a100-large"),
        ("L4", None, "l4x1"),
        ("a10g-large", None, "a10g-large"),
        ("rtx pro 6000", None, "rtx-pro-6000"),
        (None, None, "t4-small"),
        (None, 40, "l40sx1"),
    ],
)
def test_flavor_mapping(be, tmp_path, gpu, min_vram, flavor):
    be.submit(make_bundle(tmp_path), spec(tmp_path, gpu=gpu, min_vram_gb=min_vram), "r1")
    assert run_kwargs(be)["flavor"] == flavor


def test_unsupported_gpu(be, tmp_path):
    with pytest.raises(BackendError) as e:
        be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="V100"), "r1")
    assert e.value.kind == "usage" and "T4" in str(e.value)
    assert be.created == [] and not any(c[0] == "run_job" for c in be.calls)


def test_offers_from_live_listing(be):
    offers = be.offers()
    assert offers and all(not o.free and o.backend == "hf" for o in offers)
    by = {o.accelerator_id: o for o in offers}
    assert "cpu-basic" not in by
    assert by["t4-small"].usd_per_hour == 0.4 and by["t4-small"].vram_gb == 16
    assert by["a10g-largex2"].gpu_count == 2 and by["a10g-largex2"].vram_gb == 24
    assert by["a100-large"].usd_per_hour == 2.5
    be.offers()
    assert sum(1 for c in be.calls if c[0] == "hardware") == 1  # cached per object
    assert be.quota() is None


def test_offers_fallback_table(tmp_path):
    be = FakeHF(tmp_path, hardware=OSError("offline"))
    offers = be.offers()
    by = {o.accelerator_id: o for o in offers}
    assert by["t4-small"].usd_per_hour == 0.40 and by["a10g-small"].usd_per_hour == 1.00
    assert hf.PRICES_DATE in by["t4-small"].note
    assert all(not o.free for o in offers)


# --------------------------------------------------------------------------- secrets


def test_secrets_only_in_secrets_argument(be, tmp_path):
    ref = be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4", secrets=["MY_SECRET"]), "r1",
                    {"MY_SECRET": SECRET_VALUE})
    kw = run_kwargs(be)
    assert kw["secrets"] == {"MY_SECRET": SECRET_VALUE}
    public = dict(kw)
    public.pop("secrets")
    assert SECRET_VALUE not in json.dumps(public, default=str)
    assert kw["env"]["GPR_SECRET_NAMES"] == "MY_SECRET"
    assert SECRET_VALUE not in ref.model_dump_json()
    # no HF token is passed to the job: the bucket is mounted instead
    assert set(kw["secrets"]) == {"MY_SECRET"}


def test_no_secrets_means_no_secrets_argument(be, tmp_path):
    be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4"), "r1")
    assert run_kwargs(be)["secrets"] is None


def test_bad_secret_name(be, tmp_path):
    with pytest.raises(BackendError) as e:
        be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4"), "r1", {"BAD-NAME": "x"})
    assert e.value.kind == "usage"


# --------------------------------------------------------------------------- pull and cancel


def test_pull_deletes_remote_run_folder(be, tmp_path):
    ref = be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4"), "r1")
    run_dir = be.bucket_root / "alice/gpu-rich-runs/runs/r1"
    assert (run_dir / "bundle.tar.gz").exists() and (run_dir / "out").exists()
    be.pull(ref, tmp_path / "dest")
    assert not [p for p in run_dir.rglob("*") if p.is_file()]
    deleted = [c for c in be.calls if c[0] == "delete"][-1][1]
    assert "runs/r1/bundle.tar.gz" in deleted


def test_pull_of_running_job_keeps_remote_folder(be, tmp_path):
    ref = be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4"), "r1")
    be.jobs["job1"]["stage"] = "RUNNING"
    be.pull(ref, tmp_path / "dest")
    assert (be.bucket_root / "alice/gpu-rich-runs/runs/r1/bundle.tar.gz").exists()
    assert not any(c[0] == "delete" for c in be.calls)


def test_cancel_twice(be, tmp_path):
    be.jobs["j"] = {"stage": "RUNNING", "message": None, "logs": []}
    ref = RemoteRef(backend="hf", id="j", extra={"namespace": "alice"})
    be.cancel(ref)
    assert be.status(ref).state == RunState.cancelled
    be.cancel(ref)  # the platform refuses; the job is finished, so this is success
    assert be.status(ref).state == RunState.cancelled


def test_cancel_missing_job(be):
    be.cancel(RemoteRef(backend="hf", id="nope", extra={"namespace": "alice"}))


def test_cancel_real_failure_is_raised(be):
    be.jobs["j"] = {"stage": "RUNNING", "message": None, "logs": []}

    def boom(job_id, namespace):
        raise be._convert(HTTPError(500, "server down"), "cancel the job")

    be._cancel_job = boom
    with pytest.raises(BackendError):
        be.cancel(RemoteRef(backend="hf", id="j", extra={"namespace": "alice"}))


# --------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    "exc,kind,fix",
    [
        (HTTPError(402, "Payment Required"), "quota", hf.BILLING_FIX),
        (HTTPError(400, "You need to add credits to your account to run jobs"), "quota", hf.BILLING_FIX),
        (HTTPError(401, "Invalid token"), "auth", hf.LOGIN_FIX),
        (HTTPError(403, "Forbidden"), "auth", hf.LOGIN_FIX),
    ],
)
def test_error_mapping_on_submit(be, tmp_path, exc, kind, fix):
    be.run_error = exc
    with pytest.raises(BackendError) as e:
        be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4"), "r1", {"MY_SECRET": SECRET_VALUE})
    assert e.value.kind == kind and e.value.fix == fix
    # the uploaded bundle is removed when the job does not start
    assert not (be.bucket_root / "alice/gpu-rich-runs/runs/r1/bundle.tar.gz").exists()


def test_error_messages_hide_secrets_and_tokens(be, tmp_path):
    be.run_error = HTTPError(500, f"bad value {SECRET_VALUE} with token hf_abcdefghijklmnopqrstuvwx")
    with pytest.raises(BackendError) as e:
        be.submit(make_bundle(tmp_path), spec(tmp_path, gpu="T4"), "r1", {"MY_SECRET": SECRET_VALUE})
    assert SECRET_VALUE not in str(e.value) and "hf_abcdefghij" not in str(e.value)


# --------------------------------------------------------------------------- doctor


def test_doctor_ok(be):
    st = be.doctor()
    assert st.ok and st.account == "alice"
    assert hf.UNVERIFIED in st.detail


def test_doctor_cannot_pay(tmp_path):
    st = FakeHF(tmp_path, who={"name": "bob", "canPay": False}).doctor()
    assert not st.ok and st.account == "bob"
    assert st.detail == "signed in, but this account cannot pay for Jobs"
    assert st.fix == hf.BILLING_FIX == "Add a payment method or credit at huggingface.co/settings/billing"


def test_doctor_bad_token(tmp_path):
    st = FakeHF(tmp_path, who=HTTPError(401, "Invalid user token")).doctor()
    assert not st.ok and st.fix == hf.LOGIN_FIX


def test_doctor_sdk_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # makes `import huggingface_hub` fail
    st = HFJobsBackend().doctor()
    assert not st.ok and st.fix == hf.INSTALL_FIX


def test_registry_name():
    from gpu_rich import backends

    assert backends.get("hf").name == "hf"


def test_module_import_does_not_import_sdk():
    code = "import sys, gpu_rich.backends.hf_jobs; print('huggingface_hub' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------- launcher


def test_launcher_is_python38_syntax():
    ast.parse(hf.LAUNCHER, feature_version=(3, 8))
    compile(hf.LAUNCHER, "<launcher>", "exec")


def test_launcher_rejects_unsafe_bundle(be, tmp_path):
    bundle = make_bundle(tmp_path, extra_members=[("../escape.txt", "x")])
    be.submit(bundle, spec(tmp_path, gpu="T4"), "r1")
    job = be.jobs["job1"]
    assert job["returncode"] == 98
    assert not (job["work"].parent / "escape.txt").exists()
    assert any("unsafe path" in line for line in job["logs"])
    assert be.status(RemoteRef(backend="hf", id="job1", extra={"namespace": "alice", "run_dir": "runs/r1"})).state \
        == RunState.failed
