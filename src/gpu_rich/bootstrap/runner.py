#!/usr/bin/env python3
"""gpu-rich bootstrap runner: runs one extracted job bundle on the remote machine.

One self-contained file. Standard library only, Python 3.8+, no imports from gpu_rich.

    python runner.py --bundle-dir DIR --out-dir OUT [--no-install] [--secrets-file PATH] [--python PATH]

DIR holds manifest.json and job/. The runner installs the dependencies, runs the job with live
output, copies the declared outputs to OUT, writes OUT/_gpr/result.json and OUT/_gpr/exit_code,
and exits with the job's exit code. Special exit codes: 97 dependencies failed, 98 runner error,
124 timed out, 130 / 143 stopped by SIGINT / SIGTERM.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

SCHEMA = 1
EXIT_DEPS, EXIT_INTERNAL, EXIT_TIMEOUT = 97, 98, 124
KILL_GRACE_S = 10  # seconds between the polite stop signal and SIGKILL
NOTEBOOK_PROBE = (
    "import json, papermill, ipykernel\n"
    "from jupyter_client.kernelspec import KernelSpecManager\n"
    "print(json.dumps(sorted(KernelSpecManager().find_kernel_specs())))\n"
)
_LINE_END = re.compile(br"\r\n|\n|\r(?=[\s\S])")  # a trailing \r waits: it can be half of \r\n
_OUT_LOCK = threading.Lock()
_STOP = {"signal": 0}  # set by the signal handler; the wait loop forwards it to the child


def emit(text):
    """Write one line to stdout and flush. Never raises: a dead stdout must not stop the run."""
    with _OUT_LOCK:
        try:
            raw = getattr(sys.stdout, "buffer", None)
            if raw is not None:  # bytes: the locale of the remote machine must not matter
                raw.write((text + "\n").encode("utf-8", "replace"))
            else:
                sys.stdout.write(text + "\n")
            sys.stdout.flush()
        except Exception:
            pass


def say(text):
    emit("[gpr] " + text)


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mask(text, hidden):
    for value in hidden:
        text = text.replace(value, "***")
    return text


def atomic_write(path, text):
    handle, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
    with os.fdopen(handle, "w", encoding="utf-8") as stream_:
        stream_.write(text)
    os.replace(tmp, path)


def fail(res, code, error):
    res["exit_code"], res["error"] = code, error


def exit_status(code):
    """Map a Popen return code to 0-255 (a child killed by signal N gives 128 + N)."""
    if code < 0:
        code = 128 - code
    return code if 0 <= code <= 255 else (code % 256 or 1)


def capture(cmd, env=None, timeout=60):
    """Run a short helper command. Returns its stdout text, or None when it fails."""
    try:
        done = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=timeout)
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None
    except Exception:
        return None


def detect_gpus():
    text = capture(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus = []
    for line in (text or "").splitlines():
        name, _, memory = line.rpartition(",")
        try:
            memory_mb = int(float(memory))
        except ValueError:
            memory_mb = 0
        if name.strip():
            gpus.append({"name": name.strip(), "memory_mb": memory_mb})
    return gpus


def python_version(python):
    own = "%d.%d.%d" % sys.version_info[:3]
    if python == sys.executable:
        return own
    return (capture([python, "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"]) or own).strip()


def stream(cmd, cwd, env, hidden, max_seconds=0):
    """Run cmd and pass its stdout + stderr through line by line, live. Returns (returncode, timed_out)."""
    posix = hasattr(os, "killpg")
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=posix)

    def pump():
        fd, pending = proc.stdout.fileno(), b""
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            lines = _LINE_END.split(pending + chunk)
            pending = lines.pop()
            if len(pending) > 1 << 20:  # a very long line without an end: do not hold it in memory
                lines.append(pending)
                pending = b""
            for line in lines:
                emit(mask(line.decode("utf-8", "replace"), hidden))
        if pending.rstrip(b"\r"):
            emit(mask(pending.rstrip(b"\r").decode("utf-8", "replace"), hidden))

    def stop(signum):
        try:
            if posix:
                os.killpg(proc.pid, signum)  # the child leads its own process group
            else:
                proc.kill()
        except OSError:
            pass

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    deadline = time.monotonic() + max_seconds if max_seconds > 0 else None
    timed_out, kill_at = False, None
    while True:
        try:
            proc.wait(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if kill_at is None and _STOP["signal"]:  # forward a cancel to the job
            say("signal %d received, stopping the job" % _STOP["signal"])
            stop(_STOP["signal"])
            kill_at = now + KILL_GRACE_S
        elif kill_at is None and deadline is not None and now >= deadline:
            timed_out = True
            say("time limit of %d s reached, stopping the job" % max_seconds)
            stop(signal.SIGTERM)
            kill_at = now + KILL_GRACE_S
        elif kill_at is not None and now >= kill_at:  # the job ignored the polite signal
            stop(getattr(signal, "SIGKILL", signal.SIGTERM))
            kill_at = now + 3600
    if posix:
        stop(signal.SIGKILL)  # processes the job left behind would hold the pipe and the GPU
    reader.join(5)
    return proc.returncode, timed_out


def in_container():
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def install(python, packages, cwd, env, hidden, quiet=False):
    """Install into the environment of `python`. Returns the installer's return code."""
    if in_container():
        # A Debian or Ubuntu image marks its Python "externally managed" and refuses every install.
        # The container exists for this one job, so the job's packages may go into it.
        env = dict(env, PIP_BREAK_SYSTEM_PACKAGES="1", UV_BREAK_SYSTEM_PACKAGES="true")
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--system", "--python", python] + (["-q"] if quiet else []) + packages
    else:
        cmd = [python, "-m", "pip", "install", "-q"] + packages
    return stream(cmd, cwd, env, hidden)[0]


def probe_kernels(python, env):
    """Return the Jupyter kernel names `python` can start, or None when papermill is missing."""
    try:
        return list(json.loads((capture([python, "-c", NOTEBOOK_PROBE], env, 120) or "").splitlines()[-1]))
    except Exception:
        return None


def notebook_kernel(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)["metadata"]["kernelspec"]["name"]
    except Exception:
        return None


def load_secrets(path):
    """Read {name: value} from the secrets file, then delete the file."""
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if not isinstance(data, dict):
        raise ValueError("the secrets file must hold one JSON object")
    return dict((str(name), str(value)) for name, value in data.items())


def collect(job, out, outputs):
    """Copy each declared output from job/ to OUT. Returns a list of problems (strings)."""
    problems = []
    job_real = os.path.realpath(job)
    for rel in outputs:
        norm = os.path.normpath(str(rel))
        src = os.path.realpath(os.path.join(job, norm))
        if os.path.isabs(norm) or not src.startswith(job_real + os.sep):
            say("warn output %r is outside the job folder, skipped" % (rel,))
            continue
        dst = os.path.join(out, norm)
        if not os.path.exists(src) or src == os.path.realpath(dst):
            continue
        try:
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True, ignore_dangling_symlinks=True)
            else:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
        except (OSError, shutil.Error) as exc:
            problems.append("cannot copy output %s: %s" % (rel, str(exc)[:200]))
    return problems


def list_outputs(out):
    found = []
    for folder, dirs, files in os.walk(out):
        if folder == out:
            dirs[:] = [name for name in dirs if name != "_gpr"]
        for name in files:
            found.append(os.path.relpath(os.path.join(folder, name), out).replace(os.sep, "/"))
    return sorted(found)


def run_job(args, res, out, hidden):
    """Steps 1 to 4: start, deps, run, collect. Fills `res`; raises on a runner error."""
    secrets = load_secrets(args.secrets_file)  # first, so the file goes away even for a broken bundle
    hidden.extend(sorted((v for v in secrets.values() if len(v) >= 6), key=len, reverse=True))
    bundle = os.path.abspath(args.bundle_dir)
    job = os.path.join(bundle, "job")
    with open(os.path.join(bundle, "manifest.json"), "r", encoding="utf-8") as handle:
        man = json.load(handle)
    kind, entry = man.get("kind"), str(man.get("entry") or "")
    res["run_id"], res["kind"] = man.get("run_id"), kind
    python = args.python or sys.executable or "python3"
    res["python"] = python_version(python)
    say("start run_id=%s kind=%s python=%s" % (res["run_id"], kind, res["python"]))
    res["gpus"] = detect_gpus()
    for gpu in res["gpus"]:
        say("gpu=%s %d MiB" % (gpu["name"], gpu["memory_mb"]))
    if not res["gpus"]:
        say("gpu=none")
    entry_path = os.path.join(job, entry)
    if kind not in ("script", "notebook"):
        raise ValueError("manifest kind must be script or notebook, got %r" % (kind,))
    if os.path.basename(entry) != entry or not os.path.isfile(entry_path):
        raise ValueError("entry file %r not found in job/" % (entry,))

    base_env = dict(os.environ)
    if os.name != "nt" and not base_env.get("HOME"):
        base_env["HOME"] = tempfile.gettempdir()  # pip and Jupyter need a home folder
    env = dict(base_env)
    env.update((str(k), str(v)) for k, v in (man.get("env") or {}).items())
    env.update(secrets)
    env.update({"PYTHONUNBUFFERED": "1", "GPU_RICH_RUN_ID": str(res["run_id"]),
                "GPU_RICH_OUTPUT_DIR": os.path.join(out, "outputs")})
    for name in man.get("secret_names") or []:
        if name not in secrets:
            say("warn secret %s was not provided" % name)

    # Step 2: dependencies.
    job_args = [str(a) for a in man.get("args") or []]
    deps = [str(d) for d in man.get("dependencies") or []]
    command = [python, "-u", entry] + job_args
    code = 0
    if deps and not args.no_install:
        say("phase=deps")
        code = install(python, deps, job, base_env, hidden)
    if code == 0 and kind == "notebook":
        kernels = probe_kernels(python, base_env)
        if kernels is None and not args.no_install:
            if not deps:
                say("phase=deps")
            code = install(python, ["papermill", "ipykernel"], job, base_env, hidden, quiet=True)
            kernels = probe_kernels(python, base_env) if code == 0 else None
        if kernels is None:
            code = code or 1
        else:
            command = [python, "-m", "papermill", entry_path, os.path.join(out, "_gpr", "executed.ipynb"),
                       "--log-output", "--no-progress-bar", "--cwd", job]
            if notebook_kernel(entry_path) not in kernels:
                command += ["-k", "python3"]
            command += job_args  # e.g. -p name value
    if _STOP["signal"]:
        return fail(res, 128 + _STOP["signal"], "stopped by signal %d" % _STOP["signal"])
    if code != 0:
        return fail(res, EXIT_DEPS, "dependency install failed" if not args.no_install
                    else "papermill and ipykernel are missing and --no-install is set")

    # Step 3: run.
    res["phase"] = "run"
    say("phase=run")
    max_seconds = int(man.get("max_seconds") or 0)
    code, res["timed_out"] = stream(command, job, env, hidden, max_seconds)
    if res["timed_out"]:
        fail(res, EXIT_TIMEOUT, "timed out after %d s" % max_seconds)
    elif _STOP["signal"]:
        fail(res, 128 + _STOP["signal"], "stopped by signal %d" % _STOP["signal"])
    elif code != 0:
        fail(res, exit_status(code), "job exited with code %d" % code if code > 0
             else "job was killed by signal %d" % -code)

    # Step 4: collect, also after a failure, so partial outputs survive.
    say("phase=collect")
    problems = collect(job, out, man.get("outputs") or [])
    if problems and res["exit_code"] == 0:
        res["phase"] = "collect"
        fail(res, EXIT_INTERNAL, "; ".join(problems))
    elif problems:
        res["error"] = "; ".join([res["error"]] + problems)
    elif res["exit_code"] == 0:
        res["phase"] = "done"


def main(argv=None):
    parser = argparse.ArgumentParser(description="gpu-rich bootstrap runner")
    parser.add_argument("--bundle-dir", required=True, help="folder with manifest.json and job/")
    parser.add_argument("--out-dir", required=True, help="folder for the outputs and _gpr/result.json")
    parser.add_argument("--no-install", action="store_true", help="do not install dependencies")
    parser.add_argument("--secrets-file", help="JSON object name -> value; deleted after loading")
    parser.add_argument("--python", help="interpreter for the job (default: this one)")
    args = parser.parse_args(argv)

    started = time.monotonic()
    out = os.path.abspath(args.out_dir)
    res = {"schema": SCHEMA, "run_id": None, "kind": None, "exit_code": 0, "phase": "deps",
           "timed_out": False, "started_at": now_iso(), "ended_at": None, "duration_s": 0.0,
           "outputs": [], "python": "%d.%d.%d" % sys.version_info[:3], "gpus": [], "error": None}
    hidden = []  # secret values to mask in every printed line
    _STOP["signal"] = 0
    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(signum, lambda num, _frame: _STOP.update(signal=num))
        except (ValueError, OSError):  # not in the main thread
            pass
    try:
        os.makedirs(os.path.join(out, "_gpr"), exist_ok=True)
        run_job(args, res, out, hidden)
    except Exception as exc:  # the runner must always leave a result
        fail(res, EXIT_INTERNAL, "runner error: %s: %s" % (type(exc).__name__, exc))

    # Steps 5 and 6: result files, then the final markers.
    try:
        if res["error"]:
            res["error"] = mask(str(res["error"]), hidden)[:500]
            say("error: " + res["error"])
        res["outputs"] = list_outputs(out)
        res["ended_at"] = now_iso()
        res["duration_s"] = round(time.monotonic() - started, 3)
        atomic_write(os.path.join(out, "_gpr", "result.json"), json.dumps(res, indent=2) + "\n")
        atomic_write(os.path.join(out, "_gpr", "exit_code"), "%d\n" % res["exit_code"])
    except Exception as exc:
        say("warn cannot write the result files: %s" % exc)
        res["exit_code"] = res["exit_code"] or EXIT_INTERNAL
    say("exit_code=%d" % res["exit_code"])
    say("done")
    return res["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
