"""Tests for the bootstrap runner. Each test builds a real bundle, extracts it, and runs the
bundled runner.py as a subprocess, the same way a backend does on the remote machine."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from gpu_rich.bundle import build_bundle, extract_bundle
from gpu_rich.models import RESULT_SCHEMA, JobSpec

RUNNER_SOURCE = Path(__file__).resolve().parents[2] / "src" / "gpu_rich" / "bootstrap" / "runner.py"
posix_only = pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")


class Job:
    """One extracted bundle in tmp_path, ready to run."""

    def __init__(self, tmp_path: Path, code: str, *, name: str = "main.py", kind: str = "script", **spec) -> None:
        self.tmp = tmp_path
        src = tmp_path / "src"
        src.mkdir(exist_ok=True)
        (src / name).write_text(textwrap.dedent(code))
        built = build_bundle(JobSpec(source=src / name, kind=kind, **spec), "run-test", tmp_path / "bundles")
        self.dir = extract_bundle(built.path, tmp_path / "bundle")
        self.out = tmp_path / "out"

    def edit_manifest(self, **changes) -> None:
        path = self.dir / "manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    def command(self, *extra: str, no_install: bool = True) -> list[str]:
        cmd = [sys.executable, str(self.dir / "runner.py"), "--bundle-dir", str(self.dir), "--out-dir", str(self.out)]
        return cmd + (["--no-install"] if no_install else []) + list(extra)

    def env(self, **extra: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GPU_RICH_")}
        env.update(HOME=str(self.tmp / "home"), GPU_RICH_HOME=str(self.tmp / "home"), **extra)
        (self.tmp / "home").mkdir(exist_ok=True)
        return env

    def run(self, *extra: str, no_install: bool = True, timeout: float = 120, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            self.command(*extra, no_install=no_install), env=self.env(**env), cwd=self.tmp,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
        )

    def popen(self, *extra: str) -> subprocess.Popen:
        return subprocess.Popen(
            self.command(*extra), env=self.env(), cwd=self.tmp,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    @property
    def result(self) -> dict:
        return json.loads((self.out / "_gpr" / "result.json").read_text())

    def check_exit(self, done: subprocess.CompletedProcess | subprocess.Popen, stdout: str, code: int) -> dict:
        """The exit code must agree everywhere: process, marker lines, result.json, exit_code file."""
        lines = stdout.splitlines()
        assert done.returncode == code, stdout
        assert lines[-2:] == [f"[gpr] exit_code={code}", "[gpr] done"], stdout
        assert (self.out / "_gpr" / "exit_code").read_text() == f"{code}\n"
        result = self.result
        assert result["exit_code"] == code
        assert result["schema"] == RESULT_SCHEMA
        assert set(result) == {
            "schema", "run_id", "kind", "exit_code", "phase", "timed_out", "started_at", "ended_at",
            "duration_s", "outputs", "python", "gpus", "error",
        }
        assert not list((self.out / "_gpr").glob(".tmp-*"))
        return result


def test_runner_source_is_python_38_compatible() -> None:
    source = RUNNER_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 8))
    assert len(source.splitlines()) <= 400
    stdlib = {"argparse", "json", "os", "re", "shutil", "signal", "subprocess", "sys", "tempfile", "threading",
              "time", "datetime"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert {alias.name.split(".")[0] for alias in node.names} <= stdlib
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in stdlib
        assert not isinstance(node, (ast.Match, ast.NamedExpr))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):  # no `X | Y` on dicts or types
            raise AssertionError(f"line {node.lineno}: `|` operator")


def test_script_success_collects_outputs(tmp_path: Path) -> None:
    job = Job(tmp_path, """
        import os, sys
        os.makedirs("outputs/nested", exist_ok=True)
        open("outputs/metrics.json", "w").write('{"loss": 0.1}')
        open("outputs/nested/model.bin", "wb").write(b"abc")
        print("hello from the job")
        print("to stderr", file=sys.stderr)
    """)
    done = job.run()
    result = job.check_exit(done, done.stdout, 0)
    lines = done.stdout.splitlines()

    version = "%d.%d.%d" % sys.version_info[:3]
    assert lines[0] == f"[gpr] start run_id=run-test kind=script python={version}"
    assert lines[1].startswith("[gpr] gpu=")
    markers = [line for line in lines if line.startswith("[gpr] phase=")]
    assert markers == ["[gpr] phase=run", "[gpr] phase=collect"]  # no deps phase with --no-install
    run_at, collect_at = lines.index("[gpr] phase=run"), lines.index("[gpr] phase=collect")
    assert run_at < lines.index("hello from the job") < collect_at
    assert run_at < lines.index("to stderr") < collect_at

    assert (job.out / "outputs" / "metrics.json").read_text() == '{"loss": 0.1}'
    assert (job.out / "outputs" / "nested" / "model.bin").read_bytes() == b"abc"
    assert result["run_id"] == "run-test"
    assert result["kind"] == "script"
    assert result["phase"] == "done"
    assert result["timed_out"] is False
    assert result["error"] is None
    assert result["python"] == version
    assert result["outputs"] == ["outputs/metrics.json", "outputs/nested/model.bin"]
    assert result["started_at"].endswith("Z") and result["ended_at"] >= result["started_at"]
    assert isinstance(result["duration_s"], float) and result["duration_s"] > 0
    assert isinstance(result["gpus"], list)
    for gpu in result["gpus"]:
        assert isinstance(gpu["name"], str) and isinstance(gpu["memory_mb"], int)
    if not result["gpus"]:
        assert lines[1] == "[gpr] gpu=none"


def test_script_exit_code_is_kept(tmp_path: Path) -> None:
    job = Job(tmp_path, """
        import os, sys
        os.makedirs("outputs")
        open("outputs/partial.txt", "w").write("half")
        sys.exit(3)
    """)
    done = job.run()
    result = job.check_exit(done, done.stdout, 3)
    assert result["phase"] == "run"
    assert result["error"] == "job exited with code 3"
    assert result["outputs"] == ["outputs/partial.txt"]  # outputs of a failed job are still collected
    assert "[gpr] phase=collect" in done.stdout


def test_script_exception_gives_exit_1_and_the_traceback(tmp_path: Path) -> None:
    job = Job(tmp_path, """
        print("before the crash")
        raise RuntimeError("CUDA out of memory (fake)")
    """)
    done = job.run()
    result = job.check_exit(done, done.stdout, 1)
    assert "before the crash" in done.stdout
    assert "Traceback (most recent call last)" in done.stdout
    assert "RuntimeError: CUDA out of memory (fake)" in done.stdout
    assert result["phase"] == "run"
    assert result["outputs"] == []


def test_args_env_and_cwd_reach_the_script(tmp_path: Path) -> None:
    job = Job(tmp_path, """
        import json, os, sys
        print(json.dumps({
            "argv": sys.argv, "cwd": os.getcwd(), "files": sorted(os.listdir(".")),
            "env": {k: os.environ.get(k) for k in
                    ("MY_FLAG", "PYTHONUNBUFFERED", "GPU_RICH_RUN_ID", "GPU_RICH_OUTPUT_DIR", "FROM_PARENT")},
        }))
    """, args=["--epochs", "3", "a b"], env={"MY_FLAG": "on"})
    done = job.run(FROM_PARENT="yes")
    job.check_exit(done, done.stdout, 0)
    seen = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("{")))
    assert seen["argv"] == ["main.py", "--epochs", "3", "a b"]
    assert os.path.realpath(seen["cwd"]) == os.path.realpath(job.dir / "job")
    assert seen["files"] == ["main.py"]
    assert seen["env"] == {
        "MY_FLAG": "on", "PYTHONUNBUFFERED": "1", "GPU_RICH_RUN_ID": "run-test",
        "GPU_RICH_OUTPUT_DIR": str(job.out / "outputs"), "FROM_PARENT": "yes",
    }


def test_missing_outputs_folder_is_fine(tmp_path: Path) -> None:
    job = Job(tmp_path, "print('no files')\n", outputs=["outputs", "models/best.pt"])
    done = job.run()
    result = job.check_exit(done, done.stdout, 0)
    assert result["phase"] == "done"
    assert result["outputs"] == []
    assert sorted(p.name for p in job.out.iterdir()) == ["_gpr"]


def test_output_file_and_direct_writes_to_out_dir(tmp_path: Path) -> None:
    job = Job(tmp_path, """
        import os
        os.makedirs("models")
        open("models/best.pt", "w").write("weights")
        open("models/other.pt", "w").write("not declared")
        direct = os.environ["GPU_RICH_OUTPUT_DIR"]
        os.makedirs(direct, exist_ok=True)
        open(os.path.join(direct, "direct.txt"), "w").write("written in place")
    """, outputs=["outputs", "models/best.pt"])
    done = job.run()
    result = job.check_exit(done, done.stdout, 0)
    assert result["outputs"] == ["models/best.pt", "outputs/direct.txt"]
    assert not (job.out / "models" / "other.pt").exists()


def test_collect_refuses_paths_outside_the_job_folder(tmp_path: Path) -> None:
    (tmp_path / "private.txt").write_text("do not copy")
    job = Job(tmp_path, "import os; os.makedirs('outputs'); open('outputs/a.txt', 'w').write('a')\n")
    job.edit_manifest(outputs=["../../private.txt", str(tmp_path / "private.txt"), ".", "outputs"])
    done = job.run()
    result = job.check_exit(done, done.stdout, 0)
    assert result["outputs"] == ["outputs/a.txt"]
    assert done.stdout.count("[gpr] warn output") == 3
    assert not list(job.out.rglob("private.txt"))


def test_collect_when_out_dir_is_the_job_folder(tmp_path: Path) -> None:
    job = Job(tmp_path, "import os; os.makedirs('outputs'); open('outputs/a.txt', 'w').write('a')\n")
    job.out = job.dir / "job"  # the same real path for source and target: nothing to copy
    done = job.run()
    result = job.check_exit(done, done.stdout, 0)
    assert "outputs/a.txt" in result["outputs"]
    assert (job.out / "outputs" / "a.txt").read_text() == "a"


def test_timeout_gives_124(tmp_path: Path) -> None:
    job = Job(tmp_path, """
        import os, time
        os.makedirs("outputs")
        open("outputs/partial.txt", "w").write("half")
        print("sleeping")
        time.sleep(60)
        print("never printed")
    """)
    job.edit_manifest(max_seconds=3)  # long enough for the script to start on a busy machine
    started = time.monotonic()
    done = job.run()
    elapsed = time.monotonic() - started
    result = job.check_exit(done, done.stdout, 124)
    assert result["timed_out"] is True
    assert result["phase"] == "run"
    assert "timed out" in result["error"]
    assert result["outputs"] == ["outputs/partial.txt"]
    assert "sleeping" in done.stdout and "never printed" not in done.stdout
    assert 3 <= elapsed < 40  # far below the 60 s sleep


@posix_only
def test_a_job_that_ignores_the_stop_signal_is_killed(tmp_path: Path, capfd) -> None:
    """A child that ignores SIGTERM gets SIGKILL after the grace time (same path for timeout and cancel)."""
    spec = importlib.util.spec_from_file_location("gpr_runner_under_test", RUNNER_SOURCE)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.KILL_GRACE_S = 0.5
    ready = tmp_path / "ready"
    child = (
        "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('alive'); open(sys.argv[1], 'w').close(); time.sleep(60)"
    )

    def cancel_when_ready() -> None:
        while not ready.exists():
            time.sleep(0.05)
        runner._STOP["signal"] = int(signal.SIGTERM)

    threading.Thread(target=cancel_when_ready, daemon=True).start()
    started = time.monotonic()
    code, timed_out = runner.stream([sys.executable, "-u", "-c", child, str(ready)], str(tmp_path), dict(os.environ), [])
    assert (code, timed_out) == (-signal.SIGKILL, False)
    assert time.monotonic() - started < 30
    assert runner.exit_status(code) == 137
    assert runner.exit_status(0) == 0 and runner.exit_status(3) == 3 and runner.exit_status(256) == 1
    out = capfd.readouterr().out
    assert "alive" in out and "[gpr] signal 15 received" in out


def test_secrets_are_loaded_deleted_and_masked(tmp_path: Path) -> None:
    secret, short = "s3cr3t-value-123", "abc"
    job = Job(tmp_path, """
        import os, sys
        token = os.environ["MY_TOKEN"]
        print("token is " + token + " twice " + token)
        print("leak on stderr: " + token, file=sys.stderr)
        print("short one: " + os.environ["PIN"])
        print("length", len(token))
        raise SystemExit("failed with " + token)
    """, secrets=["MY_TOKEN", "PIN", "ABSENT"])
    secrets_file = tmp_path / "secrets.json"
    secrets_file.write_text(json.dumps({"MY_TOKEN": secret, "PIN": short}))
    done = job.run("--secrets-file", str(secrets_file))
    job.check_exit(done, done.stdout, 1)

    assert not secrets_file.exists()
    assert secret not in done.stdout
    assert "token is *** twice ***" in done.stdout
    assert "leak on stderr: ***" in done.stdout
    assert "failed with ***" in done.stdout
    assert "short one: abc" in done.stdout  # values shorter than 6 characters are not masked
    assert "length 16" in done.stdout
    assert "[gpr] warn secret ABSENT was not provided" in done.stdout
    for path in list(job.out.rglob("*")) + list(job.dir.rglob("*")):
        if path.is_file():
            assert secret.encode() not in path.read_bytes(), path


def test_output_is_streamed_live(tmp_path: Path) -> None:
    job = Job(tmp_path, """
        import time
        print("first line")
        time.sleep(2.5)
        print("last line")
    """)
    proc = job.popen()
    seen: dict[str, float] = {}
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        seen.setdefault(lines[-1], time.monotonic())
    proc.wait(timeout=30)
    job.check_exit(proc, "\n".join(lines), 0)
    assert seen["last line"] - seen["first line"] > 1.5  # the first line did not wait for the end


def test_carriage_returns_split_lines(tmp_path: Path) -> None:
    job = Job(tmp_path, r"""
        import sys
        sys.stdout.write("step 1\rstep 2\rstep 3\r\nwindows\r\n\nafter blank\nno newline at end")
    """)
    done = job.run()
    job.check_exit(done, done.stdout, 0)
    lines = done.stdout.splitlines()
    start = lines.index("[gpr] phase=run") + 1
    assert lines[start:lines.index("[gpr] phase=collect")] == [
        "step 1", "step 2", "step 3", "windows", "", "after blank", "no newline at end",
    ]


@posix_only
@pytest.mark.parametrize(("signum", "code"), [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_signal_to_the_runner_keeps_partial_outputs(tmp_path: Path, signum: int, code: int) -> None:
    job = Job(tmp_path, """
        import os, time
        os.makedirs("outputs")
        open("outputs/partial.txt", "w").write("epoch 1")
        print("ready")
        time.sleep(60)
        open("outputs/never.txt", "w").write("x")
    """)
    proc = job.popen()
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        if lines[-1] == "ready":
            proc.send_signal(signum)
    proc.wait(timeout=30)
    result = job.check_exit(proc, "\n".join(lines), code)
    assert result["outputs"] == ["outputs/partial.txt"]
    assert result["phase"] == "run"
    assert result["timed_out"] is False
    assert f"signal {int(signum)}" in result["error"]
    assert "[gpr] phase=collect" in lines


def test_runner_error_still_writes_a_result(tmp_path: Path) -> None:
    job = Job(tmp_path, "print('never runs')\n")
    (job.dir / "manifest.json").write_text("{ this is not json")
    done = job.run()
    result = job.check_exit(done, done.stdout, 98)
    assert result["error"].startswith("runner error:")
    assert result["run_id"] is None
    assert "never runs" not in done.stdout

    job.out = tmp_path / "out2"
    (job.dir / "manifest.json").unlink()
    done = job.run()
    job.check_exit(done, done.stdout, 98)

    job.out = tmp_path / "out3"
    (job.dir / "manifest.json").write_text(json.dumps({"run_id": "x", "kind": "script", "entry": "gone.py"}))
    done = job.run()
    result = job.check_exit(done, done.stdout, 98)
    assert "gone.py" in result["error"]


def test_runs_with_no_home_and_another_cwd(tmp_path: Path) -> None:
    job = Job(tmp_path, "import os; print('home=' + os.environ.get('HOME', 'unset'))\n")
    env = {k: v for k, v in job.env().items() if k != "HOME"}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cmd = [sys.executable, os.path.relpath(job.dir / "runner.py", elsewhere),
           "--bundle-dir", os.path.relpath(job.dir, elsewhere), "--out-dir", "rel-out", "--no-install",
           "--python", sys.executable]
    done = subprocess.run(cmd, env=env, cwd=elsewhere, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          timeout=60)
    job.out = elsewhere / "rel-out"
    job.check_exit(done, done.stdout, 0)
    if os.name != "nt":
        assert "home=unset" not in done.stdout


def test_dependency_install_failure_gives_97(tmp_path: Path) -> None:
    """Offline-safe: a local path that does not exist fails in uv and in pip without any network."""
    job = Job(tmp_path, "print('job ran')\n", dependencies=["./gpr-no-such-package-dir"])
    started = time.monotonic()
    done = job.run(no_install=False, timeout=60)
    if time.monotonic() - started > 20:
        pytest.skip("the installer was too slow here")
    result = job.check_exit(done, done.stdout, 97)
    assert result["phase"] == "deps"
    assert result["error"] == "dependency install failed"
    assert "[gpr] phase=deps" in done.stdout
    assert "[gpr] phase=run" not in done.stdout and "job ran" not in done.stdout

    job.out = tmp_path / "out2"  # the same bundle runs with --no-install, without a deps phase
    done = job.run()
    job.check_exit(done, done.stdout, 0)
    assert "[gpr] phase=deps" not in done.stdout and "job ran" in done.stdout


# ---------------------------------------------------------------- notebooks


def write_notebook(path: Path, cells: list[str], kernelspec: bool = True) -> None:
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(textwrap.dedent(cell).strip()) for cell in cells]
    if kernelspec:
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.write(nb, str(path))


def notebook_job(tmp_path: Path, cells: list[str], kernelspec: bool = True, **spec) -> Job:
    pytest.importorskip("papermill")
    pytest.importorskip("ipykernel")
    (tmp_path / "src").mkdir()
    write_notebook(tmp_path / "src" / "demo.ipynb", cells, kernelspec)
    code = (tmp_path / "src" / "demo.ipynb").read_text()
    return Job(tmp_path, code, name="demo.ipynb", kind="notebook", **spec)


def read_executed(job: Job) -> dict:
    import nbformat

    return nbformat.read(str(job.out / "_gpr" / "executed.ipynb"), as_version=4)


def cell_text(cell: dict) -> str:
    return "".join(out.get("text", "") for out in cell["outputs"] if out["output_type"] == "stream")


@pytest.mark.parametrize("kernelspec", [True, False], ids=["with-kernelspec", "without-kernelspec"])
def test_notebook_success(tmp_path: Path, kernelspec: bool) -> None:
    job = notebook_job(tmp_path, [
        "print('hello from the notebook')",
        """
        import os
        os.makedirs('outputs', exist_ok=True)
        open('outputs/from_nb.txt', 'w').write(os.environ['GPU_RICH_RUN_ID'])
        print('cwd is', os.path.basename(os.getcwd()))
        """,
        "1 + 1",
    ], kernelspec=kernelspec)
    done = job.run(timeout=180)
    result = job.check_exit(done, done.stdout, 0)
    assert result["kind"] == "notebook"
    assert result["phase"] == "done"
    assert result["outputs"] == ["outputs/from_nb.txt"]
    assert (job.out / "outputs" / "from_nb.txt").read_text() == "run-test"
    assert "hello from the notebook" in done.stdout  # cell output reaches the live log
    assert "[gpr] phase=deps" not in done.stdout

    executed = read_executed(job)
    cells = executed["cells"]
    assert "hello from the notebook" in cell_text(cells[0])
    assert "cwd is job" in cell_text(cells[1])
    assert cells[2]["outputs"][0]["data"]["text/plain"] == "2"
    assert all(cell["execution_count"] for cell in cells)


def test_notebook_failing_cell_stops_and_keeps_the_executed_notebook(tmp_path: Path) -> None:
    job = notebook_job(tmp_path, [
        "print('cell one ran')",
        "raise ValueError('boom in cell two')",
        "open('after.txt', 'w').write('x'); print('cell three ran')",
    ], outputs=["after.txt"])
    done = job.run(timeout=180)
    assert done.returncode != 0
    result = job.check_exit(done, done.stdout, done.returncode)
    assert result["phase"] == "run"
    assert result["error"]
    assert result["outputs"] == []
    assert "cell one ran" in done.stdout
    assert "boom in cell two" in done.stdout
    assert "cell three ran" not in done.stdout
    assert not (job.dir / "job" / "after.txt").exists()

    executed = read_executed(job)
    # papermill adds markdown cells that point at the error; the code cells keep their order
    one, two, three = [cell for cell in executed["cells"] if cell["cell_type"] == "code"]
    assert "cell one ran" in cell_text(one)
    assert any(out["output_type"] == "error" and out["ename"] == "ValueError" for out in two["outputs"])
    assert three["outputs"] == [] and three["execution_count"] is None


def test_install_in_a_container_may_write_to_a_managed_python(monkeypatch) -> None:
    import importlib

    mod = importlib.import_module("gpu_rich.bootstrap.runner")
    seen = {}
    monkeypatch.setattr(mod, "stream", lambda cmd, cwd, env, hidden: (seen.update(env=env), (0, False))[1])
    monkeypatch.setattr(mod, "in_container", lambda: True)
    assert mod.install("python3", ["peft"], ".", {"A": "1"}, []) == 0
    assert seen["env"]["PIP_BREAK_SYSTEM_PACKAGES"] == "1" and seen["env"]["UV_BREAK_SYSTEM_PACKAGES"] == "true"
    monkeypatch.setattr(mod, "in_container", lambda: False)
    mod.install("python3", ["peft"], ".", {"A": "1"}, [])
    assert seen["env"] == {"A": "1"}, "a real machine keeps its protection"
