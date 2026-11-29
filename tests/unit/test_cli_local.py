"""End-to-end through the real CLI with the local backend: no account, no network."""
import json
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gpu_rich.cli import app

runner = CliRunner()

OK = '''import json, os, sys, time
print("hello from job", sys.argv[1:], os.environ.get("MODE"), flush=True)
time.sleep(float(os.environ.get("NAP", "0")))
os.makedirs("outputs", exist_ok=True)
json.dump({"acc": 0.9}, open("outputs/metrics.json", "w"))
'''
OOM = 'raise RuntimeError("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB")\n'


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def cli(*args, code=0):
    res = runner.invoke(app, ["--json", "--quiet", *args])
    assert res.exit_code == code, f"exit {res.exit_code}, wanted {code}\n{res.output}"
    return json.loads(res.stdout) if res.stdout.strip() else None


def write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return str(p)


def test_detached_run_wait_pull(tmp_path):
    f = write(tmp_path, "train.py", OK)
    run = cli("run", f, "--backend", "local", "--gpu", "none", "--detach", "--env", "MODE=fast", "--", "--epochs", "2")
    assert run["state"] in ("queued", "running", "succeeded") and run["backend"] == "local"
    rid = run["run_id"]
    done = cli("wait", rid, "--timeout", "60")
    assert done["state"] == "succeeded" and done["exit_code"] == 0 and done["error"] is None
    out = Path(done["outputs_dir"])
    assert json.loads((out / "outputs" / "metrics.json").read_text()) == {"acc": 0.9}
    assert json.loads((out / "_gpr" / "result.json").read_text())["exit_code"] == 0
    logs = cli("logs", rid)["lines"]
    assert any("hello from job ['--epochs', '2'] fast" in l for l in logs)
    pulled = cli("pull", rid)
    assert "outputs/metrics.json" in pulled["files"]
    assert cli("status")["runs"][0]["run_id"] == rid
    assert cli("status", rid[:4])["state"] == "succeeded"


def test_attached_run_fails_with_hint(tmp_path):
    f = write(tmp_path, "oom.py", OOM)
    run = cli("run", f, "--backend", "local", "--gpu", "none", code=1)
    assert run["state"] == "failed" and run["exit_code"] == 1
    assert run["error"]["error_class"] == "out_of_memory" and "batch size" in run["error"]["hint"]
    assert any("CUDA out of memory" in l for l in run["last_lines"])


def test_cancel_running(tmp_path, monkeypatch):
    f = write(tmp_path, "slow.py", OK)
    run = cli("run", f, "--backend", "local", "--gpu", "none", "--detach", "--env", "NAP=60")
    time.sleep(1.5)
    out = cli("cancel", run["run_id"])
    assert out["state"] == "cancelled" and out["error"]["error_class"] == "cancelled"
    assert cli("cancel", run["run_id"])["state"] == "cancelled"  # safe twice
    assert cli("wait", run["run_id"], "--timeout", "5", code=1)["state"] == "cancelled"


def test_secret_reaches_job_and_is_masked(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "s3cr3t-value-123")
    f = write(tmp_path, "sec.py", 'import os\nprint("token is", os.environ["MY_TOKEN"])\n')
    run = cli("run", f, "--backend", "local", "--gpu", "none", "--secret", "MY_TOKEN")
    assert run["state"] == "succeeded"
    text = "\n".join(cli("logs", run["run_id"])["lines"])
    assert "token is" in text and "s3cr3t-value-123" not in text
    assert "s3cr3t-value-123" not in json.dumps(run)


def test_usage_errors(tmp_path):
    assert cli("run", "nope.py", "--backend", "local", code=2)["error"]["kind"] == "usage"
    f = write(tmp_path, "a.py", "print(1)\n")
    assert cli("run", f, "--backend", "local", "--gpu", "none", "--secret", "NOT_SET_ANYWHERE", code=2)["error"]
    assert cli("run", f, "--backend", "nonsense", code=4)["error"]["kind"] == "quota"
    assert cli("wait", "r-missing", code=2)["error"]["kind"] == "usage"
    assert cli("plan", f, "--backend", "local", "--gpu", "none")["chosen"] == "local"


def test_notebook_run(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("papermill")
    nb = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_code_cell("import os\nos.makedirs('outputs', exist_ok=True)\nopen('outputs/x.txt','w').write('nb')\nprint('cell ran')"),
    ])
    p = tmp_path / "nb.ipynb"
    nbformat.write(nb, p)
    run = cli("run", str(p), "--backend", "local", "--gpu", "none")
    assert run["state"] == "succeeded", run
    out = Path(run["outputs_dir"])
    assert (out / "outputs" / "x.txt").read_text() == "nb"
    assert (out / "_gpr" / "executed.ipynb").exists()


def test_stalled_queue_is_submitted_again(tmp_path, monkeypatch):
    """A backend whose first run never leaves the queue gets a second submission."""
    from gpu_rich import backends as reg
    from gpu_rich.backends.local import LocalBackend
    from gpu_rich.models import RunState, RunStatus

    class Stalling(LocalBackend):
        submitted, cancelled = [], []

        def submit(self, bundle, spec, run_id, secrets=None):
            Stalling.submitted.append(run_id)
            return super().submit(bundle, spec, run_id, secrets)

        def status(self, ref):
            if ref.id == Stalling.submitted[0] and ref.id not in Stalling.cancelled:
                return RunStatus(state=RunState.queued)
            return super().status(ref)

        def cancel(self, ref):
            Stalling.cancelled.append(ref.id)
            super().cancel(ref)

    monkeypatch.setattr(reg, "get", lambda name: Stalling())
    f = write(tmp_path, "train.py", OK)
    run = cli("run", f, "--backend", "local", "--gpu", "none", "--queue-timeout", "1", "--requeue", "1")
    assert len(Stalling.submitted) == 2 and Stalling.cancelled == [Stalling.submitted[0]]
    assert run["state"] == "succeeded" and run["run_id"] == Stalling.submitted[1]
