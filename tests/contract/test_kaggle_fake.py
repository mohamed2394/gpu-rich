"""Contract tests for the Kaggle adapter against a fake KaggleApi. No network."""
from __future__ import annotations

import ast
import enum
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpu_rich.backends import kaggle as kg
from gpu_rich.backends.base import Backend, BackendError
from gpu_rich.backends.kaggle import MAX_EMBED_BYTES, TOKEN_FIX, KaggleBackend
from gpu_rich.models import Bundle, JobSpec, RemoteRef, RunState

TOKEN = "KGAT_0123456789abcdef_secret_token"

STUB_RUNNER = '''\
import argparse, json, os, sys
p = argparse.ArgumentParser()
p.add_argument("--bundle-dir")
p.add_argument("--out-dir")
a = p.parse_args()
with open(os.path.join(a.bundle_dir, "manifest.json")) as f:
    manifest = json.load(f)
code = int(manifest.get("stub_exit_code", 0))
print("[gpr] start", flush=True)
print("[gpr] phase=run", flush=True)
print("train file present:", os.path.isfile(os.path.join(a.bundle_dir, "job", "train.py")), flush=True)
print("stub stderr line", file=sys.stderr, flush=True)
if manifest.get("stub_write_result", True):
    os.makedirs(os.path.join(a.out_dir, "_gpr"), exist_ok=True)
    with open(os.path.join(a.out_dir, "_gpr", "result.json"), "w") as f:
        json.dump({"exit_code": code, "bundle_dir": a.bundle_dir, "argv": sys.argv[1:]}, f)
    print("[gpr] exit_code=%d" % code, flush=True)
    print("[gpr] done", flush=True)
sys.exit(code)
'''

JOB_EVENTS = [
    ("stdout", "[gpr] start\n"),
    ("stdout", "[gpr] phase=run\n"),
    ("stdout", "epoch 1 loss=0.5\nepoch 2 loss=0.4\n"),
    ("stderr", "a warning from the job\r\n"),
    ("stdout", "[gpr] exit_code=0\n"),
    ("stdout", "[gpr] done\n"),
]
JOB_LINES = [
    "[gpr] start",
    "[gpr] phase=run",
    "epoch 1 loss=0.5",
    "epoch 2 loss=0.4",
    "a warning from the job",
    "[gpr] exit_code=0",
    "[gpr] done",
]
NOISE_EVENTS = [
    ("stderr", "/usr/local/lib/python3.13/dist-packages/mistune.py:435: SyntaxWarning: invalid escape sequence '\\|'\n"),
    ("stderr", "  cells[i][c] = re.sub('\\\\\\\\\\|', '|', cell)\n"),
    ("stderr", "/usr/local/lib/python3.13/dist-packages/nbconvert/filters/filter_links.py:36: SyntaxWarning: invalid escape sequence '\\_'\n"),
    ("stderr", "  text = re.sub(r'_', '\\_', text) # Escape underscores in display text\n"),
    ("stderr", "[NbConvertApp] Converting notebook __script__.ipynb to html\n"),
    ("stderr", "[NbConvertApp] Writing 278367 bytes to __results__.html\n"),
]


def events(pairs):
    return [{"stream_name": s, "time": round(1.0 + i * 0.5, 9), "data": d} for i, (s, d) in enumerate(pairs)]


def stored_log(pairs) -> str:
    """Kaggle's stored log: a JSON array written one object per line."""
    out = []
    for i, ev in enumerate(events(pairs)):
        out.append(("[" if i == 0 else ",") + json.dumps(ev, separators=(",", ":")))
    return "\n".join(out) + "\n]" if out else ""


def job_events(code: int):
    return [(s, d.replace("exit_code=0", f"exit_code={code}")) for s, d in JOB_EVENTS]


class FakeHTTPError(OSError):
    """Like requests.HTTPError: an OSError that carries `.response.status_code`."""

    def __init__(self, status: int):
        super().__init__(f"{status} Client Error for url: https://api.kaggle.com/v1/kernels")
        self.response = SimpleNamespace(status_code=status)


KernelWorkerStatus = enum.Enum(
    "KernelWorkerStatus", "QUEUED RUNNING COMPLETE ERROR CANCEL_REQUESTED CANCEL_ACKNOWLEDGED NEW_SCRIPT"
)


class FakeKaggleApi:
    CONFIG_NAME_USER = "username"
    CONFIG_NAME_TOKEN = "token"

    def __init__(self, user: str = "alice", auth: str = "ok"):
        self.user = user
        self.auth = auth
        self.config_values: dict = {}
        self.calls: list[tuple] = []
        self.exists = True
        self.pushed: dict | None = None
        self.push_error = ""
        self.push_raises: Exception | None = None
        self.push_url: str | None = None
        self.statuses = ["COMPLETE"]
        self.status_raises: Exception | None = None
        self.failure_message = ""
        self.log_text = stored_log(JOB_EVENTS + NOISE_EVENTS)
        self.stream_plans: list[list] = []
        self.stream_opens = 0
        self.outputs = {"_gpr/result.json": '{"exit_code": 0}', "_gpr/exit_code": "0", "outputs/model.txt": "weights"}
        self.write_log_file = True
        self.quota_raises: Exception | None = None
        self.quota_used = timedelta(hours=1, minutes=30)

    # -- helpers
    def _check(self, kernel: str, http: bool = False):
        if not self.exists:
            if http:
                raise FakeHTTPError(404)
            raise ValueError(
                f"Cannot access kernel '{kernel}' (Permission 'kernels.get' was denied). "
                "The most likely cause is a wrong kernel slug."
            )

    # -- SDK surface
    def authenticate(self):
        self.calls.append(("authenticate",))
        if self.auth == "exit":
            print("Authentication required to call the Kaggle API.")
            raise SystemExit(1)
        if self.auth == "network":
            raise ConnectionError(f"Max retries exceeded (token {TOKEN})")
        self.config_values[self.CONFIG_NAME_USER] = self.user
        self.config_values[self.CONFIG_NAME_TOKEN] = TOKEN

    def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
        self.calls.append(("kernels_push", folder, timeout, acc, no_run))
        print("Your kernel title does not resolve to the specified id.")  # the real SDK can print here
        if self.push_raises:
            raise self.push_raises
        folder = Path(folder)
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        self.pushed = {
            "folder": folder,
            "files": sorted(p.name for p in folder.iterdir()),
            "metadata": meta,
            "code": (folder / meta["code_file"]).read_text(),
            "timeout": timeout,
            "acc": acc,
            "no_run": no_run,
        }
        if self.push_error:
            return SimpleNamespace(ref="", url="", version_number=None, kernel_id=None, error=self.push_error)
        ref = "/code/" + meta["id"]
        return SimpleNamespace(
            ref=ref,
            url=self.push_url if self.push_url is not None else "https://www.kaggle.com" + ref,
            version_number=1,
            kernel_id=4242,
            error="",
        )

    def kernels_status(self, kernel):
        self.calls.append(("kernels_status", kernel))
        if self.status_raises:
            raise self.status_raises
        self._check(kernel)
        name = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if name == "GONE":
            self.exists = False
            self._check(kernel)
        return SimpleNamespace(status=KernelWorkerStatus[name], failure_message=self.failure_message)

    def kernels_logs(self, kernel):
        self.calls.append(("kernels_logs", kernel))
        self._check(kernel)
        return self.log_text

    def kernels_logs_stream(self, kernel):
        self.calls.append(("kernels_logs_stream", kernel))
        self._check(kernel)
        plan = self.stream_plans[min(self.stream_opens, len(self.stream_plans) - 1)]
        self.stream_opens += 1

        def gen():
            for item in plan:
                if isinstance(item, Exception):
                    raise item
                if isinstance(item, threading.Event):
                    item.wait(10)
                    return
                yield item

        return gen()

    def kernels_output(self, kernel, path, quiet=True):
        self.calls.append(("kernels_output", kernel, path, quiet))
        self._check(kernel)
        print("Output file downloaded to", path)
        root = Path(path)
        written = []
        for rel, text in self.outputs.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
            written.append(str(target))
        if self.write_log_file and self.log_text:
            log = root / (kernel.split("/")[1] + ".log")
            log.write_text(self.log_text)
            written.append(str(log))
        return written, None

    def kernels_delete(self, kernel, no_confirm=False):
        self.calls.append(("kernels_delete", kernel, no_confirm))
        assert no_confirm is True, "the adapter must never wait for a confirmation prompt"
        self._check(kernel, http=True)
        self.exists = False
        print(f"Kernel {kernel} deleted successfully")

    @contextmanager
    def build_kaggle_client(self):
        self.calls.append(("build_kaggle_client",))
        api = self

        class Client:
            def get_accelerator_quota_statistics(self, request):
                if api.quota_raises:
                    raise api.quota_raises
                return SimpleNamespace(
                    gpu_quota=SimpleNamespace(
                        time_used=api.quota_used,
                        time_reserved=timedelta(0),
                        total_time_allowed=timedelta(hours=30),
                        has_ever_run=True,
                    ),
                    quota_refresh_time=datetime(2026, 12, 5, 0, 0, 0),
                )

        yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=Client()))

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]


# ---------------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def adapter_prints_nothing(capsys):
    yield
    out, err = capsys.readouterr()
    assert out == "" and err == "", "the adapter (or the SDK through it) printed something"


@pytest.fixture
def fake():
    return FakeKaggleApi()


def backend_for(fake: FakeKaggleApi) -> KaggleBackend:
    backend = KaggleBackend(api=fake)
    backend.poll_interval_s = 0.01
    backend.stream_idle_s = 0.05
    backend.reconnect_delay_s = 0.01
    backend.snapshot_budget_s = 0.6
    backend.snapshot_idle_s = 0.1
    backend.retry_delay_s = 0.001
    return backend


@pytest.fixture
def backend(fake):
    return backend_for(fake)


def make_bundle(tmp_path: Path, manifest: dict | None = None, members: dict | None = None, raw: bytes | None = None) -> Bundle:
    """A hand-made bundle: manifest.json, a stub runner.py and job/train.py."""
    files = {
        "manifest.json": json.dumps({"schema": 1, "kind": "script", "entry": "job/train.py", **(manifest or {})}),
        "runner.py": STUB_RUNNER,
        "job/train.py": "print('training')\n",
    }
    files.update(members or {})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            if text is None:
                continue
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    data = raw if raw is not None else buf.getvalue()
    path = tmp_path / "bundle.tar.gz"
    path.write_bytes(data)
    return Bundle(path=path, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), manifest={"schema": 1})


def spec(**kw) -> JobSpec:
    return JobSpec(source=Path("train.py"), kind="script", **kw)


REF = RemoteRef(backend="kaggle", id="alice/gpr-r1", url="https://www.kaggle.com/code/alice/gpr-r1", extra={"slug": "gpr-r1"})


# ---------------------------------------------------------------------------- account


def test_is_a_backend_and_offers_need_no_network(fake, backend):
    assert isinstance(backend, Backend)
    assert backend.name == "kaggle"
    t4, cpu = backend.offers()
    assert (t4.backend, t4.gpu, t4.gpu_count, t4.vram_gb, t4.max_hours) == ("kaggle", "T4", 2, 15, 12)
    assert t4.free is True and t4.usd_per_hour == 0 and t4.accelerator_id == "NvidiaTeslaT4"
    assert (cpu.gpu, cpu.gpu_count, cpu.max_hours, cpu.accelerator_id, cpu.note) == ("none", 0, 12, None, "CPU only")
    assert fake.calls == []


def test_doctor_ok(fake, backend):
    state = backend.doctor()
    assert state.ok is True and state.account == "alice" and state.fix is None
    assert TOKEN not in state.model_dump_json()


def test_doctor_missing_token(backend, fake):
    fake.auth = "exit"  # the SDK prints help and calls exit(1)
    state = backend.doctor()
    assert state.ok is False and state.account is None
    assert state.fix == TOKEN_FIX
    assert state.fix == "Create a token at kaggle.com > Settings > API and save it to ~/.kaggle/access_token"


def test_doctor_network_error_does_not_leak_the_token(backend, fake):
    fake.auth = "network"
    state = backend.doctor()
    assert state.ok is False and "reach Kaggle" in state.detail
    assert TOKEN not in state.model_dump_json()


def test_authentication_happens_once_and_lazily(fake, backend):
    assert fake.calls == []
    backend.status(REF)
    backend.status(REF)
    assert fake.names().count("authenticate") == 1


def test_quota(backend):
    q = backend.quota()
    assert q.unit == "hours" and q.used == 1.5 and q.total == 30 and q.remaining == 28.5
    assert datetime.fromisoformat(q.resets_at).date().isoformat() == "2026-12-05"


def test_quota_failure_returns_none(backend, fake):
    fake.quota_raises = FakeHTTPError(500)
    assert backend.quota() is None
    fake.quota_raises = ConnectionError("down")
    assert backend.quota() is None


def test_quota_auth_failure_is_raised(backend, fake):
    fake.auth = "exit"
    with pytest.raises(BackendError) as err:
        backend.quota()
    assert err.value.kind == "auth" and err.value.fix == TOKEN_FIX


# ---------------------------------------------------------------------------- submit


def test_submit_pushes_one_private_script_kernel(tmp_path, fake, backend):
    ref = backend.submit(make_bundle(tmp_path), spec(max_hours=0.5), "r1")

    assert fake.pushed["files"] == ["kernel-metadata.json", "main.py"]
    assert fake.pushed["metadata"] == {
        "id": "alice/gpr-r1",
        "title": "gpr-r1",
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    assert fake.pushed["timeout"] == "1800"
    assert fake.pushed["acc"] == "NvidiaTeslaT4"
    assert fake.pushed["no_run"] is False
    assert not fake.pushed["folder"].exists(), "the push folder is temporary"

    assert ref.backend == "kaggle" and ref.id == "alice/gpr-r1"
    assert ref.url == "https://www.kaggle.com/code/alice/gpr-r1"
    assert ref.extra == {"version": 1, "kernel_id": 4242, "slug": "gpr-r1", "gpu": "T4"}
    assert fake.names() == ["authenticate", "kernels_push"], "submit must not wait for the job"
    assert TOKEN not in fake.pushed["code"]


def test_submit_makes_a_relative_url_absolute(tmp_path, fake, backend):
    fake.push_url = "/code/alice/gpr-r1"
    assert backend.submit(make_bundle(tmp_path), spec(), "r1").url == "https://www.kaggle.com/code/alice/gpr-r1"


@pytest.mark.parametrize(
    "gpu, enable, acc, label",
    [(None, True, "NvidiaTeslaT4", "T4"), ("T4", True, "NvidiaTeslaT4", "T4"), ("t4", True, "NvidiaTeslaT4", "T4"),
     ("none", False, None, "none"), ("cpu", False, None, "none")],
)
def test_submit_gpu_choice(tmp_path, fake, backend, gpu, enable, acc, label):
    ref = backend.submit(make_bundle(tmp_path), spec(gpu=gpu), "r1")
    assert fake.pushed["metadata"]["enable_gpu"] is enable
    assert fake.pushed["acc"] == acc
    assert ref.extra["gpu"] == label


def test_submit_unsupported_gpu(tmp_path, fake, backend):
    with pytest.raises(BackendError) as err:
        backend.submit(make_bundle(tmp_path), spec(gpu="A100"), "r1")
    assert err.value.kind == "usage"
    assert "A100" in str(err.value) and "T4" in str(err.value) and "none" in str(err.value)
    assert "kernels_push" not in fake.names()


@pytest.mark.parametrize("hours, seconds", [(0.001, "60"), (0.05, "180"), (1, "3600"), (12, "43200"), (100, "43200")])
def test_submit_timeout_is_clamped(tmp_path, fake, backend, hours, seconds):
    backend.submit(make_bundle(tmp_path), spec(max_hours=hours), "r1")
    assert fake.pushed["timeout"] == seconds


def test_submit_slug_is_lowercase_and_clean(tmp_path, fake, backend):
    ref = backend.submit(make_bundle(tmp_path), spec(), "Run_ABC.12")
    assert ref.id == "alice/gpr-run-abc-12" and ref.extra["slug"] == "gpr-run-abc-12"
    assert fake.pushed["metadata"]["title"] == "gpr-run-abc-12"
    assert len(fake.pushed["metadata"]["title"]) >= 5


def test_submit_size_guard(tmp_path, fake, backend):
    import os

    big = make_bundle(tmp_path, raw=os.urandom(MAX_EMBED_BYTES * 3 // 4 + 1024))
    with pytest.raises(BackendError) as err:
        backend.submit(big, spec(), "r1")
    assert err.value.kind == "usage"
    assert "Bundle too large for the Kaggle backend" in str(err.value) and "include" in str(err.value)
    assert fake.calls == []


def test_submit_refuses_secrets(tmp_path, fake, backend):
    with pytest.raises(BackendError) as err:
        backend.submit(make_bundle(tmp_path), spec(secrets=["HF_TOKEN"]), "r1")
    assert err.value.kind == "usage"
    assert "Secrets are not supported on the Kaggle backend yet" in str(err.value)
    assert fake.calls == []


def test_submit_refuses_secret_values(tmp_path, fake, backend):
    with pytest.raises(BackendError) as err:
        backend.submit(make_bundle(tmp_path), spec(), "r1", secrets={"HF_TOKEN": "hf_value_123"})
    assert err.value.kind == "usage"
    assert "hf_value_123" not in str(err.value)
    assert fake.calls == []
    backend.submit(make_bundle(tmp_path), spec(), "r1", secrets={})  # empty mapping is fine
    assert "kernels_push" in fake.names()


def test_submit_push_error_field(tmp_path, fake, backend):
    fake.push_error = "Notebook not found"
    with pytest.raises(BackendError) as err:
        backend.submit(make_bundle(tmp_path), spec(), "r1")
    assert err.value.kind == "platform" and "Notebook not found" in str(err.value)

    fake.push_error = "Maximum weekly GPU quota of 30 hrs reached"
    with pytest.raises(BackendError) as err:
        backend.submit(make_bundle(tmp_path), spec(), "r1")
    assert err.value.kind == "quota"


@pytest.mark.parametrize(
    "exc, kind",
    [(FakeHTTPError(500), "platform"), (FakeHTTPError(401), "auth"), (FakeHTTPError(429), "quota"),
     (ConnectionError(f"reset by peer {TOKEN}"), "platform"), (ValueError(f"bad thing {TOKEN}"), "platform")],
)
def test_submit_push_exception(tmp_path, fake, backend, exc, kind):
    fake.push_raises = exc
    with pytest.raises(BackendError) as err:
        backend.submit(make_bundle(tmp_path), spec(), "r1")
    assert err.value.kind == kind
    assert TOKEN not in str(err.value)


# ---------------------------------------------------------------------------- launcher


def pushed_launcher(tmp_path, fake, backend, bundle, run_id="r1") -> tuple[Path, Path, Path]:
    """Push, then point the pushed launcher at tmp dirs. Returns (main.py, bundle root, out dir)."""
    backend.submit(bundle, spec(), run_id)
    code = fake.pushed["code"]
    ast.parse(code, feature_version=(3, 8))
    root, out = tmp_path / "remote_tmp", tmp_path / "remote_working"
    assert "BUNDLE_ROOT = '/tmp/gpr'\n" in code and "OUT_DIR = '/kaggle/working'\n" in code
    code = code.replace("BUNDLE_ROOT = '/tmp/gpr'\n", f"BUNDLE_ROOT = {str(root)!r}\n")
    code = code.replace("OUT_DIR = '/kaggle/working'\n", f"OUT_DIR = {str(out)!r}\n")
    main = tmp_path / "main.py"
    main.write_text(code)
    return main, root, out


def run_launcher(main: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(main)], capture_output=True, text=True, timeout=60)


def test_launcher_is_python38_syntax_and_stdlib_only(tmp_path, fake, backend):
    backend.submit(make_bundle(tmp_path), spec(), "r1")
    tree = ast.parse(fake.pushed["code"], feature_version=(3, 8))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported <= {"base64", "hashlib", "io", "os", "shutil", "subprocess", "sys", "tarfile"}


def test_launcher_extracts_the_bundle_and_runs_the_runner(tmp_path, fake, backend):
    main, root, out = pushed_launcher(tmp_path, fake, backend, make_bundle(tmp_path))
    done = run_launcher(main)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines == ["[gpr] start", "[gpr] phase=run", "train file present: True", "[gpr] exit_code=0", "[gpr] done"]
    assert "stub stderr line" in done.stderr, "the runner inherits stderr"
    bundle_dir = root / "r1"
    assert (bundle_dir / "manifest.json").is_file() and (bundle_dir / "job" / "train.py").is_file()
    result = json.loads((out / "_gpr" / "result.json").read_text())
    assert result["argv"] == ["--bundle-dir", result["bundle_dir"], "--out-dir", str(out)]
    assert Path(result["bundle_dir"]).resolve() == bundle_dir.resolve()


def test_launcher_exits_zero_when_the_job_fails(tmp_path, fake, backend):
    main, _, out = pushed_launcher(tmp_path, fake, backend, make_bundle(tmp_path, manifest={"stub_exit_code": 3}))
    done = run_launcher(main)
    assert done.returncode == 0
    assert done.stdout.splitlines()[-2:] == ["[gpr] exit_code=3", "[gpr] done"]
    assert done.stdout.count("[gpr] done") == 1
    assert json.loads((out / "_gpr" / "result.json").read_text())["exit_code"] == 3


def test_launcher_reports_a_runner_that_died_without_a_result(tmp_path, fake, backend):
    bundle = make_bundle(tmp_path, manifest={"stub_exit_code": 7, "stub_write_result": False})
    main, _, _ = pushed_launcher(tmp_path, fake, backend, bundle)
    done = run_launcher(main)
    assert done.returncode == 0
    assert done.stdout.splitlines()[-2:] == ["[gpr] exit_code=7", "[gpr] done"]


def test_launcher_reports_a_bad_archive(tmp_path, fake, backend):
    main, _, _ = pushed_launcher(tmp_path, fake, backend, make_bundle(tmp_path, raw=b"this is not a tar.gz"))
    done = run_launcher(main)
    assert done.returncode == 0
    lines = done.stdout.splitlines()
    assert lines[0].startswith("[gpr] launcher failed:")
    assert lines[-2:] == ["[gpr] exit_code=98", "[gpr] done"]


def test_launcher_reports_a_missing_runner(tmp_path, fake, backend):
    main, _, _ = pushed_launcher(tmp_path, fake, backend, make_bundle(tmp_path, members={"runner.py": None}))
    done = run_launcher(main)
    assert done.returncode == 0
    assert done.stdout.splitlines()[-2:] == ["[gpr] exit_code=98", "[gpr] done"]


def test_launcher_refuses_paths_outside_the_bundle_dir(tmp_path, fake, backend):
    main, root, _ = pushed_launcher(tmp_path, fake, backend, make_bundle(tmp_path, members={"../escaped.txt": "x"}))
    done = run_launcher(main)
    assert done.returncode == 0
    assert done.stdout.splitlines()[-2:] == ["[gpr] exit_code=98", "[gpr] done"]
    assert not (root / "escaped.txt").exists()


def test_launcher_detects_a_corrupted_payload(tmp_path):
    data = make_bundle(tmp_path).path.read_bytes()
    code = kg.build_launcher(data, "r1", "0" * 64, bundle_root=str(tmp_path / "t"), out_dir=str(tmp_path / "o"))
    main = tmp_path / "main.py"
    main.write_text(code)
    done = run_launcher(main)
    assert done.returncode == 0
    assert "checksum mismatch" in done.stdout
    assert done.stdout.splitlines()[-2:] == ["[gpr] exit_code=98", "[gpr] done"]


# ---------------------------------------------------------------------------- status


@pytest.mark.parametrize(
    "platform, state",
    [("QUEUED", RunState.queued), ("NEW_SCRIPT", RunState.queued), ("RUNNING", RunState.running),
     ("CANCEL_REQUESTED", RunState.cancelled), ("CANCEL_ACKNOWLEDGED", RunState.cancelled)],
)
def test_status_mapping_without_log(fake, backend, platform, state):
    fake.statuses = [platform]
    got = backend.status(REF)
    assert got.state is state and got.exit_code is None
    assert "kernels_logs" not in fake.names()


@pytest.mark.parametrize(
    "code, state", [(0, RunState.succeeded), (1, RunState.failed), (124, RunState.timed_out), (137, RunState.failed)]
)
def test_status_complete_uses_the_job_exit_code(fake, backend, code, state):
    fake.statuses = ["COMPLETE"]
    fake.log_text = stored_log(job_events(code) + NOISE_EVENTS)
    got = backend.status(REF)
    assert got.state is state and got.exit_code == code


def test_status_complete_without_marker(fake, backend):
    fake.log_text = stored_log([("stdout", "hello\n")] + NOISE_EVENTS)
    got = backend.status(REF)
    assert got.state is RunState.succeeded and got.exit_code is None
    assert "marker" in got.message and "missing" in got.message


def test_status_ignores_an_exit_code_after_the_done_marker(fake, backend):
    fake.log_text = stored_log(job_events(0) + [("stderr", "[gpr] exit_code=55\n")])
    assert backend.status(REF).exit_code == 0


def test_status_error_uses_failure_message(fake, backend):
    fake.statuses = ["ERROR"]
    fake.failure_message = "Your notebook tried to allocate more memory than is available."
    fake.log_text = ""
    got = backend.status(REF)
    assert got.state is RunState.failed and got.exit_code is None
    assert got.message == fake.failure_message


def test_status_error_prefers_the_logged_exit_code(fake, backend):
    fake.statuses = ["ERROR"]
    fake.failure_message = "boom"
    fake.log_text = stored_log(job_events(2))
    got = backend.status(REF)
    assert got.state is RunState.failed and got.exit_code == 2 and got.message == "boom"
    fake.log_text = stored_log(job_events(124))
    assert backend.status(REF).state is RunState.timed_out


@pytest.mark.parametrize("exc", [None, FakeHTTPError(404), FakeHTTPError(403)])
def test_status_of_a_missing_kernel_is_unknown(fake, backend, exc):
    if exc is None:
        fake.exists = False  # the SDK raises ValueError("Cannot access kernel ...")
    else:
        fake.status_raises = exc
    got = backend.status(REF)
    assert got.state is RunState.unknown
    assert got.message == "kernel not found (deleted or never created)"


@pytest.mark.parametrize("exc", [ConnectionError("dns"), TimeoutError("slow"), FakeHTTPError(502)])
def test_status_network_error_is_a_platform_error(fake, backend, exc):
    fake.status_raises = exc
    with pytest.raises(BackendError) as err:
        backend.status(REF)
    assert err.value.kind == "platform"


def test_status_retries_a_dropped_request(fake, backend):
    real = fake.kernels_status
    failures = [ConnectionError("reset by peer"), FakeHTTPError(503)]

    def flaky(kernel):
        if failures:
            fake.calls.append(("kernels_status", kernel))
            raise failures.pop(0)
        return real(kernel)

    fake.kernels_status = flaky
    assert backend.status(REF).state is RunState.succeeded
    assert fake.names().count("kernels_status") == 3


def test_status_does_not_retry_a_client_error(fake, backend):
    fake.status_raises = FakeHTTPError(401)
    with pytest.raises(BackendError) as err:
        backend.status(REF)
    assert err.value.kind == "auth"
    assert fake.names().count("kernels_status") == 1


def test_submit_is_never_retried(tmp_path, fake, backend):
    fake.push_raises = ConnectionError("reset by peer")
    with pytest.raises(BackendError):
        backend.submit(make_bundle(tmp_path), spec(), "r1")
    assert fake.names().count("kernels_push") == 1, "a retried push could start two kernels"


def test_status_works_from_a_new_process_given_only_the_ref(fake):
    ref = RemoteRef.model_validate_json(REF.model_dump_json())
    assert backend_for(fake).status(ref).state is RunState.succeeded
    assert ("kernels_status", "alice/gpr-r1") in fake.calls


# ---------------------------------------------------------------------------- log parsing


def test_parse_stored_log_formats():
    real = stored_log(JOB_EVENTS)
    assert real.startswith('[{"stream_name":"stdout"') and "\n,{" in real and real.endswith("\n]")
    assert kg.clean_lines(kg.parse_stored_log(real)) == JOB_LINES
    assert kg.clean_lines(kg.parse_stored_log(json.dumps(events(JOB_EVENTS)))) == JOB_LINES
    truncated = real[: real.rindex("\n]")]  # a log that is still being written
    assert kg.clean_lines(kg.parse_stored_log(truncated)) == JOB_LINES
    broken = truncated + '\n,{"stream_name":"stdout","time":9,"da'
    assert kg.clean_lines(kg.parse_stored_log(broken))[: len(JOB_LINES)] == JOB_LINES
    assert kg.clean_lines(kg.parse_stored_log('plain text\n{"loss": 0.1}\n[gpr] done\nafter\n')) == [
        "plain text", '{"loss": 0.1}', "[gpr] done"
    ]
    assert kg.parse_stored_log("") == [] and kg.parse_stored_log("  \n") == []


def test_exit_code_extraction():
    assert kg.exit_code_from_lines(["a", "[gpr] exit_code=3", "b"]) == 3
    assert kg.exit_code_from_lines(["[gpr] exit_code=1", "[gpr] exit_code=0"]) == 0
    assert kg.exit_code_from_lines(["[gpr] exit_code=oops", "x"]) is None
    assert kg.exit_code_from_lines([]) is None


def test_progress_bars_and_blank_lines():
    evs = [{"data": "10%\r50%\r100%\n\nnext\n"}, {"data": None}, "bare string\n"]
    assert kg.clean_lines(evs) == ["100%", "", "next", "bare string"]


# ---------------------------------------------------------------------------- logs


def test_logs_of_a_finished_run_are_clean(fake, backend):
    lines = list(backend.logs(REF))
    assert lines == JOB_LINES
    assert not any("NbConvertApp" in line or "SyntaxWarning" in line for line in lines)
    assert all(not line.endswith(("\n", "\r")) for line in lines)
    assert "kernels_logs_stream" not in fake.names()


def test_logs_follow_on_a_finished_run_ends(fake, backend):
    assert list(backend.logs(REF, follow=True)) == JOB_LINES


def test_logs_without_done_marker_still_drop_known_noise(fake, backend):
    fake.statuses = ["ERROR"]
    fake.log_text = stored_log([("stdout", "step 1\n"), ("stderr", "Killed\n")] + NOISE_EVENTS)
    assert list(backend.logs(REF)) == ["step 1", "Killed"]


def test_logs_follow_reconnects_without_repeating_lines(fake, backend):
    fake.statuses = ["RUNNING"]
    all_events = events(JOB_EVENTS + NOISE_EVENTS)
    fake.stream_plans = [all_events[:3] + [ConnectionError("stream dropped")], all_events]
    started = time.monotonic()
    lines = list(backend.logs(REF, follow=True))
    assert lines == JOB_LINES, "no repeated line, nothing after the done marker"
    assert fake.stream_opens == 2
    assert time.monotonic() - started < 5


def test_logs_follow_waits_in_the_queue_then_streams(fake, backend):
    fake.statuses = ["QUEUED", "QUEUED", "NEW_SCRIPT", "RUNNING"]
    fake.stream_plans = [events(JOB_EVENTS)]
    assert list(backend.logs(REF, follow=True)) == JOB_LINES
    assert fake.stream_opens == 1


def test_logs_follow_finishes_from_the_stored_log_when_the_stream_ends_early(fake, backend):
    crashed = [("stdout", "[gpr] start\n"), ("stdout", "working\n")]
    rest = [("stdout", "late line\n"), ("stdout", "[gpr] exit_code=3\n"), ("stdout", "[gpr] done\n")]
    fake.statuses = ["RUNNING", "RUNNING", "COMPLETE"]
    fake.stream_plans = [events(crashed)]  # the stream ends before the done marker
    fake.log_text = stored_log(crashed + rest + NOISE_EVENTS)
    assert list(backend.logs(REF, follow=True)) == ["[gpr] start", "working", "late line", "[gpr] exit_code=3", "[gpr] done"]


def test_logs_follow_stops_when_the_kernel_is_deleted(fake, backend):
    gate = threading.Event()
    fake.statuses = ["RUNNING", "RUNNING", "GONE"]
    fake.stream_plans = [events(JOB_EVENTS[:2]) + [gate]]  # then the stream hangs
    try:
        started = time.monotonic()
        assert list(backend.logs(REF, follow=True)) == JOB_LINES[:2]
        assert time.monotonic() - started < 5
    finally:
        gate.set()


def test_logs_follow_gives_up_when_the_stream_keeps_failing(fake, backend):
    fake.statuses = ["RUNNING"]
    fake.stream_plans = [[ConnectionError("no route")]]
    with pytest.raises(BackendError) as err:
        list(backend.logs(REF, follow=True))
    assert err.value.kind == "platform"
    assert fake.stream_opens == backend.max_stream_failures


def test_logs_snapshot_of_a_running_run_does_not_block(fake, backend):
    gate = threading.Event()
    fake.statuses = ["RUNNING"]
    fake.stream_plans = [events(JOB_EVENTS[:3]) + [gate]]  # a live stream stays open
    try:
        started = time.monotonic()
        lines = list(backend.logs(REF, follow=False))
        assert lines == JOB_LINES[:4]
        assert time.monotonic() - started < 3
    finally:
        gate.set()


def test_logs_snapshot_budget_caps_a_chatty_stream(fake, backend):
    def chatty():
        i = 0
        while True:
            i += 1
            time.sleep(0.02)
            yield {"stream_name": "stdout", "data": f"line {i}\n"}

    fake.statuses = ["RUNNING"]
    fake.kernels_logs_stream = lambda kernel: chatty()
    started = time.monotonic()
    lines = list(backend.logs(REF))
    assert 1 <= len(lines) and lines[0] == "line 1"
    assert time.monotonic() - started < 3


def test_logs_of_a_queued_run_are_empty(fake, backend):
    fake.statuses = ["QUEUED"]
    assert list(backend.logs(REF)) == []
    assert "kernels_logs_stream" not in fake.names()


def test_logs_of_a_missing_kernel(fake, backend):
    fake.exists = False
    with pytest.raises(BackendError) as err:
        list(backend.logs(REF))
    assert err.value.kind == "platform" and "not found" in str(err.value)


# ---------------------------------------------------------------------------- pull


def test_pull_moves_outputs_and_writes_the_log(tmp_path, fake, backend):
    dest = tmp_path / "run"
    files = backend.pull(REF, dest)
    rel = [p.relative_to(dest).as_posix() for p in files]
    assert rel == ["_gpr/exit_code", "_gpr/kaggle_raw_log.json", "_gpr/log.txt", "_gpr/result.json", "outputs/model.txt"]
    assert files == sorted(files) and all(p.is_file() for p in files)
    assert (dest / "_gpr" / "log.txt").read_text().splitlines() == JOB_LINES
    assert (dest / "_gpr" / "kaggle_raw_log.json").read_text() == fake.log_text
    assert (dest / "outputs" / "model.txt").read_text() == "weights"
    assert not (dest / "gpr-r1.log").exists()
    staging = [c for c in fake.calls if c[0] == "kernels_output"][0][2]
    assert not Path(staging).exists(), "the download folder is temporary"


def test_pull_twice_overwrites(tmp_path, fake, backend):
    dest = tmp_path / "run"
    backend.pull(REF, dest)
    fake.outputs["outputs/model.txt"] = "better weights"
    backend.pull(REF, dest)
    assert (dest / "outputs" / "model.txt").read_text() == "better weights"


def test_pull_writes_the_cleaned_log_when_the_raw_file_is_missing(tmp_path, fake, backend):
    fake.write_log_file = False
    dest = tmp_path / "run"
    files = backend.pull(REF, dest)
    assert dest / "_gpr" / "log.txt" in files
    assert (dest / "_gpr" / "log.txt").read_text().splitlines() == JOB_LINES
    assert not (dest / "_gpr" / "kaggle_raw_log.json").exists()


def test_pull_without_output_yet(tmp_path, fake, backend):
    fake.outputs, fake.log_text, fake.statuses = {}, "", ["RUNNING"]
    with pytest.raises(BackendError) as err:
        backend.pull(REF, tmp_path / "run")
    assert err.value.kind == "platform"
    assert "No output yet" in str(err.value) and "running" in str(err.value)


def test_pull_of_a_missing_kernel(tmp_path, fake, backend):
    fake.exists = False
    with pytest.raises(BackendError) as err:
        backend.pull(REF, tmp_path / "run")
    assert err.value.kind == "platform" and "not found" in str(err.value)


# ---------------------------------------------------------------------------- cancel


def test_cancel_deletes_the_kernel_and_is_safe_twice(fake, backend):
    fake.statuses = ["RUNNING"]
    assert backend.status(REF).state is RunState.running
    assert backend.cancel(REF) is None
    assert ("kernels_delete", "alice/gpr-r1", True) in fake.calls
    assert backend.cancel(REF) is None  # the second delete gets HTTP 404
    assert fake.names().count("kernels_delete") == 2
    assert backend.status(REF).state is RunState.unknown


def test_cancel_network_error(fake, backend):
    fake.kernels_delete = lambda kernel, no_confirm=False: (_ for _ in ()).throw(ConnectionError("down"))
    with pytest.raises(BackendError) as err:
        backend.cancel(REF)
    assert err.value.kind == "platform"


def test_no_method_uses_no_run_or_pushes_twice(tmp_path, fake, backend):
    ref = backend.submit(make_bundle(tmp_path), spec(), "r1")
    backend.status(ref), list(backend.logs(ref)), backend.pull(ref, tmp_path / "o"), backend.cancel(ref)
    pushes = [c for c in fake.calls if c[0] == "kernels_push"]
    assert len(pushes) == 1 and pushes[0][4] is False
