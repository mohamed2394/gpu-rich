"""The `hf` backend: Hugging Face Jobs (paid, per-minute billing).

NOT YET VERIFIED BY A REAL RUN. Built from the installed huggingface_hub 2.5.0 source
(hf_api.py: run_job, inspect_job, fetch_job_logs, cancel_job, list_jobs_hardware,
create_bucket, bucket_info, batch_bucket_files, list_bucket_tree, download_bucket_files;
_jobs_api.py: JobStage, _create_job_spec; _space_api.py: Volume) and tested with fakes.

How a run works:
  * Storage is one private bucket per namespace, `<namespace>/gpu-rich-runs`. A run owns
    the folder `runs/<run_id>/` in it: `bundle.tar.gz` goes up before the job starts, and
    the job writes its outputs to `runs/<run_id>/out/`.
  * The job mounts that folder read-write at /gpr-store (a bucket Volume with `path=`),
    so the job needs no HF token: only the user's own secrets go into `secrets=`.
  * The job command is `python -c LAUNCHER`. The launcher is stdlib only (Python 3.8+):
    it extracts the bundle safely to /tmp/gpr, writes the user's secrets to a 0600 file
    for the runner, runs the runner with live output, tees it to _gpr/log.txt, copies
    /tmp/gpr-out to the mounted folder, and exits with the runner's exit code.
  * Image: pytorch/pytorch (CUDA + cuDNN runtime, Python, pip, torch already installed),
    the image the SDK docstring uses for GPU jobs. Most jobs need torch; a preinstalled
    torch saves several minutes and gigabytes of download per run.
"""
from __future__ import annotations

import contextlib
import io
import re
import tempfile
import warnings
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator, Mapping

from ..models import (
    AuthState,
    Bundle,
    JobSpec,
    Offer,
    Quota,
    RemoteRef,
    RunState,
    RunStatus,
)
from .base import MARK_DONE, BackendError, parse_exit_code, state_from_exit_code

IMAGE = "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime"
BUCKET_NAME = "gpu-rich-runs"
MOUNT_PATH = "/gpr-store"
SETUP_MARGIN_S = 15 * 60  # image pull, dependency install and output upload, on top of the job's own limit
LAUNCH_MARK = "[gpr-launch]"
UNVERIFIED = "not yet verified by a real run"

INSTALL_FIX = "uv tool install 'gpu-rich[hf]'"
LOGIN_FIX = "hf auth login"
BILLING_FIX = "Add a payment method or credit at huggingface.co/settings/billing"

# Fallback when the live hardware listing fails. Read from `list_jobs_hardware()` on this date.
PRICES_DATE = "2026-11-29"
# flavor: (gpu model, gpu count, total VRAM GB, USD per hour)
FALLBACK_FLAVORS: dict[str, tuple[str, int, float, float]] = {
    "t4-small": ("T4", 1, 16, 0.40),
    "t4-medium": ("T4", 1, 16, 0.60),
    "l4x1": ("L4", 1, 24, 0.80),
    "l4x4": ("L4", 4, 96, 3.80),
    "a10g-small": ("A10G", 1, 24, 1.00),
    "a10g-large": ("A10G", 1, 24, 1.50),
    "a10g-largex2": ("A10G", 2, 48, 3.00),
    "a10g-largex4": ("A10G", 4, 96, 5.00),
    "l40sx1": ("L40S", 1, 48, 1.80),
    "l40sx4": ("L40S", 4, 192, 8.30),
    "l40sx8": ("L40S", 8, 384, 23.50),
    "a100-large": ("A100", 1, 80, 2.50),
    "a100x4": ("A100", 4, 320, 10.00),
    "a100x8": ("A100", 8, 640, 20.00),
    "rtx-pro-6000": ("RTX PRO 6000", 1, 96, 2.75),
    "rtx-pro-6000x2": ("RTX PRO 6000", 2, 192, 5.50),
    "rtx-pro-6000x4": ("RTX PRO 6000", 4, 384, 11.00),
    "rtx-pro-6000x8": ("RTX PRO 6000", 8, 768, 22.00),
    "h200": ("H200", 1, 141, 5.00),
    "h200x2": ("H200", 2, 282, 10.00),
    "h200x4": ("H200", 4, 564, 20.00),
    "h200x8": ("H200", 8, 1128, 40.00),
}

_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_UNIT_HOURS = {"second": 1 / 3600, "minute": 1 / 60, "hour": 1.0}

# The job's command: `python -c LAUNCHER`. Stdlib only, Python 3.8 syntax.
LAUNCHER = r'''
import json, os, shutil, signal, subprocess, sys, tarfile

STORE = os.environ.get("GPR_STORE", "/gpr-store")
WORK = os.environ.get("GPR_WORK", "/tmp")
BDIR = os.path.join(WORK, "gpr")
ODIR = os.path.join(WORK, "gpr-out")
LOG = os.path.join(WORK, "gpr-log.txt")


def say(msg):
    sys.stdout.write("[gpr-launch] " + msg + "\n")
    sys.stdout.flush()


def safe_extract(archive, dest):
    root = os.path.realpath(dest)
    with tarfile.open(archive, "r:gz") as tar:
        members = []
        for m in tar.getmembers():
            name = m.name
            if name.startswith("/") or "\\" in name or ".." in name.split("/"):
                raise ValueError("unsafe path in bundle: %r" % name)
            if not (m.isfile() or m.isdir()):
                raise ValueError("unsupported entry in bundle: %r" % name)
            target = os.path.realpath(os.path.join(root, name))
            if target != root and not target.startswith(root + os.sep):
                raise ValueError("unsafe path in bundle: %r" % name)
            m.mode = (m.mode | 0o600) & 0o755
            members.append(m)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(root, members=members, filter="data")
        else:
            tar.extractall(root, members=members)


def upload(code):
    gdir = os.path.join(ODIR, "_gpr")
    if not os.path.isdir(gdir):
        os.makedirs(gdir)
    if not os.path.exists(os.path.join(gdir, "exit_code")):
        with open(os.path.join(gdir, "exit_code"), "w") as f:
            f.write(str(code))
    if os.path.exists(LOG):
        shutil.copyfile(LOG, os.path.join(gdir, "log.txt"))
    shutil.copytree(ODIR, os.path.join(STORE, "out"), dirs_exist_ok=True)


def main():
    code = 98
    proc = None

    def forward(signum, frame):
        if proc is not None and proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    log = open(LOG, "ab")
    try:
        for d in (BDIR, ODIR):
            if not os.path.isdir(d):
                os.makedirs(d)
        safe_extract(os.path.join(STORE, "bundle.tar.gz"), BDIR)
        names = [n for n in os.environ.pop("GPR_SECRET_NAMES", "").split(",") if n]
        secrets = dict((n, os.environ.pop(n)) for n in names if n in os.environ)
        cmd = [sys.executable, "-u", os.path.join(BDIR, "runner.py"), "--bundle-dir", BDIR, "--out-dir", ODIR]
        if secrets:
            sfile = os.path.join(WORK, "gpr-secrets.json")
            fd = os.open(sfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(secrets, f)
            cmd += ["--secrets-file", sfile]
        secrets = None
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=BDIR, env=dict(os.environ))
        for line in iter(proc.stdout.readline, b""):
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        code = proc.wait()
        if code < 0:
            code = 128 - code
    except Exception as e:
        msg = "launcher error: %s: %s" % (type(e).__name__, e)
        say(msg)
        log.write((msg + "\n").encode("utf-8", "replace"))
        code = 98
    finally:
        log.close()
    try:
        upload(code)
        say("uploaded outputs")
    except Exception as e:
        say("upload failed: %s: %s" % (type(e).__name__, e))
        if code == 0:
            code = 98
    sys.exit(code)


main()
'''


class _NotFound(BackendError):
    """The platform does not know this job or file."""


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _gb(text: Any) -> float | None:
    m = re.search(r"[\d.]+", str(text or ""))
    return float(m.group()) if m else None


def _label(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "-", text)[:100]


class HFJobsBackend:
    name = "hf"

    def __init__(self) -> None:
        self._api_obj: Any = None
        self._who: dict[str, Any] | None = None
        self._offers: list[Offer] | None = None

    # ------------------------------------------------------------------ errors

    def _scrub(self, text: str, extra: Iterable[str] = ()) -> str:
        text = _TOKEN_RE.sub("***", text)
        for value in extra:
            if value and len(value) >= 4:
                text = text.replace(value, "***")
        return text

    def _convert(self, exc: BaseException, what: str, extra: Iterable[str] = ()) -> BackendError:
        if isinstance(exc, BackendError):
            return exc
        status = getattr(getattr(exc, "response", None), "status_code", None)
        text = self._scrub(" ".join(str(exc).split()), extra)[:300]
        low = text.lower()
        if status == 402 or any(w in low for w in ("payment required", "credit", "billing", "insufficient balance")):
            return BackendError(f"Hugging Face needs credit to run Jobs (could not {what}).", kind="quota",
                                fix=BILLING_FIX)
        if status in (401, 403):
            return BackendError(f"Hugging Face refused the token (could not {what}). {text}".strip(), kind="auth",
                                fix=LOGIN_FIX)
        if status == 404:
            return _NotFound(f"Hugging Face could not {what}: not found.", kind="platform")
        if status == 429:
            return BackendError(f"Hugging Face rate limit reached (could not {what}). Wait a minute.", kind="quota")
        if status is not None:
            return BackendError(f"Hugging Face answered HTTP {status} (could not {what}): {text}", kind="platform")
        if isinstance(exc, OSError):
            return BackendError(f"Cannot reach Hugging Face (could not {what}): network error.", kind="platform")
        return BackendError(f"Hugging Face could not {what}: {text or type(exc).__name__}", kind="platform")

    def _quiet(self, fn: Callable[..., Any], *args: Any, what: str, extra: Iterable[str] = (), **kwargs: Any) -> Any:
        """Call the SDK with its prints, progress bars and warnings swallowed, and its errors converted."""
        sink = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn(*args, **kwargs)
        except BackendError:
            raise
        except Exception as exc:
            raise self._convert(exc, what, extra) from None

    # ------------------------------------------------------------------ SDK access (tests replace these)

    def _api(self) -> Any:
        if self._api_obj is None:
            try:
                from huggingface_hub import HfApi
            except ImportError:
                raise BackendError("The huggingface_hub SDK is not installed.", kind="auth", fix=INSTALL_FIX) from None
            self._api_obj = HfApi()
        return self._api_obj

    def _whoami(self) -> dict[str, Any]:
        return self._quiet(self._api().whoami, what="check the token")

    def _list_hardware(self) -> list[Any]:
        return list(self._quiet(self._api().list_jobs_hardware, what="list the Jobs hardware"))

    def _ensure_bucket(self, bucket_id: str) -> None:
        api = self._api()
        self._quiet(api.create_bucket, bucket_id, private=True, exist_ok=True, what="create the storage bucket")
        info = self._quiet(api.bucket_info, bucket_id, what="read the storage bucket")
        if not getattr(info, "private", True):
            raise BackendError(f"The bucket {bucket_id} is public; gpu-rich only stores runs in a private bucket.",
                               kind="usage", fix=f"Make it private at huggingface.co/buckets/{bucket_id}")

    def _upload(self, bucket_id: str, local: Path, remote: str) -> None:
        self._quiet(self._api().batch_bucket_files, bucket_id, add=[(str(local), remote)], what="upload the bundle")

    def _run_job(self, *, volume: dict[str, Any], **kwargs: Any) -> Any:
        from huggingface_hub import Volume

        secret_values = list((kwargs.get("secrets") or {}).values())
        return self._quiet(self._api().run_job, volumes=[Volume(**volume)], what="start the job",
                           extra=secret_values, **kwargs)

    def _inspect_job(self, job_id: str, namespace: str) -> Any:
        return self._quiet(self._api().inspect_job, job_id=job_id, namespace=namespace, what="read the job")

    def _job_logs(self, job_id: str, namespace: str, follow: bool) -> Iterator[str]:
        stream = iter(self._quiet(self._api().fetch_job_logs, job_id=job_id, namespace=namespace, follow=follow,
                                  what="read the job logs"))
        while True:
            line = self._quiet(next, stream, None, what="read the job logs")
            if line is None:
                return
            yield line

    def _cancel_job(self, job_id: str, namespace: str) -> None:
        self._quiet(self._api().cancel_job, job_id=job_id, namespace=namespace, what="cancel the job")

    def _list_files(self, bucket_id: str, prefix: str) -> list[Any]:
        """Files (objects with `.path`, relative to the bucket root) under `prefix`."""
        items = self._quiet(lambda: list(self._api().list_bucket_tree(bucket_id, prefix=prefix, recursive=True)),
                            what="list the run files")
        return [i for i in items if getattr(i, "type", "file") == "file"]

    def _download(self, bucket_id: str, files: list[tuple[Any, Path]]) -> None:
        self._quiet(self._api().download_bucket_files, bucket_id, [(f, str(p)) for f, p in files],
                    what="download the run files")

    def _delete_files(self, bucket_id: str, paths: list[str]) -> None:
        self._quiet(self._api().batch_bucket_files, bucket_id, delete=paths, what="delete the run files")

    # ------------------------------------------------------------------ helpers

    def _account(self) -> dict[str, Any]:
        if self._who is None:
            who = self._whoami()
            if not isinstance(who, dict) or not who.get("name"):
                raise BackendError("Hugging Face did not report a user name for this token.", kind="auth",
                                   fix=LOGIN_FIX)
            self._who = who
        return self._who

    def _namespace(self) -> str:
        return str(self._account()["name"])

    def _flavors(self) -> list[Offer]:
        """GPU offers, from the live listing when it works, else from the dated table."""
        if self._offers is not None:
            return self._offers
        offers: list[Offer] = []
        try:
            for hw in self._list_hardware():
                acc = getattr(hw, "accelerator", None)
                if acc is None:
                    continue
                count = int(_gb(getattr(acc, "quantity", 1)) or 1)
                total = _gb(getattr(acc, "vram", None))
                per_unit = float(getattr(hw, "unit_cost_usd", 0) or 0)
                hours = _UNIT_HOURS.get(str(getattr(hw, "unit_label", "minute")).lower().rstrip("s"))
                if hours is None or per_unit <= 0:
                    continue
                offers.append(Offer(
                    backend="hf", gpu=str(acc.model), gpu_count=count,
                    vram_gb=round(total / count, 1) if total else None,
                    usd_per_hour=round(per_unit / hours, 2), free=False, accelerator_id=str(hw.name),
                    note=f"HF Jobs flavor {hw.name}; billed per minute; {UNVERIFIED}",
                ))
        except BackendError:
            offers = []
        if not offers:
            offers = [
                Offer(backend="hf", gpu=gpu, gpu_count=n, vram_gb=round(vram / n, 1), usd_per_hour=usd, free=False,
                      accelerator_id=flavor, note=f"HF Jobs flavor {flavor}; price table from {PRICES_DATE}; {UNVERIFIED}")
                for flavor, (gpu, n, vram, usd) in FALLBACK_FLAVORS.items()
            ]
        self._offers = sorted(offers, key=lambda o: (o.usd_per_hour, o.gpu_count))
        return self._offers

    def _pick_flavor(self, spec: JobSpec) -> Offer:
        offers = self._flavors()
        fits = offers
        if spec.gpu:
            want = _norm(spec.gpu)
            fits = [o for o in offers if o.accelerator_id and _norm(o.accelerator_id) == want]
            if not fits:
                fits = [o for o in offers if _norm(o.gpu) == want]
            if not fits:
                known = ", ".join(sorted({o.gpu for o in offers}))
                raise BackendError(f"Hugging Face Jobs has no '{spec.gpu}' GPU. Known GPUs: {known}.", kind="usage",
                                   fix="Pass --gpu with one of the known GPUs, or a flavor name like a10g-large.")
        if spec.min_vram_gb:
            fits = [o for o in fits if o.vram_gb is None or o.vram_gb >= spec.min_vram_gb]
            if not fits:
                raise BackendError(f"No Hugging Face Jobs GPU{' ' + spec.gpu if spec.gpu else ''} has "
                                   f"{spec.min_vram_gb:g} GB VRAM.", kind="usage")
        return min(fits, key=lambda o: (o.usd_per_hour, o.gpu_count))

    def _ns(self, ref: RemoteRef) -> str:
        return str(ref.extra.get("namespace") or self._namespace())

    def _bucket(self, ref: RemoteRef) -> str:
        return str(ref.extra.get("bucket") or f"{self._ns(ref)}/{BUCKET_NAME}")

    def _run_dir(self, ref: RemoteRef) -> str:
        return str(ref.extra.get("run_dir") or f"runs/{ref.extra.get('run_id', ref.id)}")

    def _remote_exit_code(self, ref: RemoteRef) -> int | None:
        """The runner's exit code from storage, else from the job logs."""
        bucket, path = self._bucket(ref), f"{self._run_dir(ref)}/out/_gpr/exit_code"
        try:
            files = [f for f in self._list_files(bucket, f"{self._run_dir(ref)}/out/_gpr") if f.path == path]
            if files:
                with tempfile.TemporaryDirectory() as tmp:
                    local = Path(tmp) / "exit_code"
                    self._download(bucket, [(files[0], local)])
                    if local.exists():
                        return int(local.read_text().strip())
        except (BackendError, ValueError):
            pass
        try:
            for line in self._job_logs(ref.id, self._ns(ref), False):
                code = parse_exit_code(line)
                if code is not None:
                    return code
        except BackendError:
            pass
        return None

    # ------------------------------------------------------------------ account

    def doctor(self) -> AuthState:
        try:
            who = self._account()
        except BackendError as exc:
            return AuthState(ok=False, detail=str(exc), fix=exc.fix or (LOGIN_FIX if exc.kind == "auth" else None))
        user = str(who["name"])
        if who.get("canPay") is False:
            return AuthState(ok=False, account=user, detail="signed in, but this account cannot pay for Jobs",
                             fix=BILLING_FIX)
        detail = f"Signed in to Hugging Face as {user}. Jobs are paid per minute. The hf backend is {UNVERIFIED}."
        return AuthState(ok=True, account=user, detail=detail)

    def offers(self) -> list[Offer]:
        return list(self._flavors())

    def quota(self) -> Quota | None:
        return None  # the SDK exposes no credit balance

    # ------------------------------------------------------------------ run

    def submit(self, bundle: Bundle, spec: JobSpec, run_id: str, secrets: Mapping[str, str] | None = None) -> RemoteRef:
        secrets = dict(secrets or {})
        for key in secrets:
            if not _ENV_NAME.match(key) or key.startswith("GPR_"):
                raise BackendError(f"Secret name {key!r} cannot be an environment variable here.", kind="usage")
        offer = self._pick_flavor(spec)
        flavor = str(offer.accelerator_id)
        ns = self._namespace()
        bucket = f"{ns}/{BUCKET_NAME}"
        run_dir = f"runs/{run_id}"
        self._ensure_bucket(bucket)  # the only place that creates anything
        self._upload(bucket, Path(bundle.path), f"{run_dir}/bundle.tar.gz")
        env = {
            "GPR_RUN_ID": run_id,
            "GPR_STORE": MOUNT_PATH,
            "GPR_SECRET_NAMES": ",".join(sorted(secrets)),
            "PYTHONUNBUFFERED": "1",
        }
        timeout_s = round(spec.max_hours * 3600) + SETUP_MARGIN_S
        try:
            job = self._run_job(
                image=IMAGE,
                command=["python", "-c", LAUNCHER],
                env=env,
                secrets=secrets or None,
                flavor=flavor,
                timeout=timeout_s,
                namespace=ns,
                name=_label(f"gpr-{run_id}"),
                labels={"gpu-rich": "1", "gpr-run": _label(run_id)},
                volume={"type": "bucket", "source": bucket, "mount_path": MOUNT_PATH, "path": run_dir,
                        "read_only": False},
            )
        except BackendError as exc:
            with contextlib.suppress(BackendError):
                self._delete_files(bucket, [f"{run_dir}/bundle.tar.gz"])
            exc.args = (self._scrub(str(exc), secrets.values()),)
            raise
        return RemoteRef(
            backend="hf", id=str(job.id), url=getattr(job, "url", None),
            extra={"namespace": ns, "bucket": bucket, "run_dir": run_dir, "flavor": flavor, "image": IMAGE,
                   "run_id": run_id, "timeout_s": timeout_s},
        )

    def status(self, ref: RemoteRef) -> RunStatus:
        try:
            job = self._inspect_job(ref.id, self._ns(ref))
        except _NotFound:
            return RunStatus(state=RunState.unknown, message="Hugging Face does not know this job")
        st = getattr(job, "status", None)
        stage = str(getattr(st, "stage", "") or "").upper()
        stage = stage.split(".")[-1]  # tolerate "JobStage.RUNNING"
        message = getattr(st, "message", None)
        if stage in ("SCHEDULING", "QUEUED", "PENDING"):
            return RunStatus(state=RunState.queued, message=message)
        if stage == "RUNNING":
            return RunStatus(state=RunState.running, message=message)
        if stage in ("CANCELED", "CANCELLED", "DELETED"):
            return RunStatus(state=RunState.cancelled, message=message)
        if stage in ("TIMEOUT", "TIMED_OUT"):
            return RunStatus(state=RunState.timed_out, exit_code=124, message=message)
        if stage == "COMPLETED":
            code = self._remote_exit_code(ref)
            if code is None:  # the container exited 0, and the launcher exits with the runner's code
                return RunStatus(state=RunState.succeeded, exit_code=0, message=message)
            return RunStatus(state=state_from_exit_code(code), exit_code=code, message=message)
        if stage == "ERROR":
            code = self._remote_exit_code(ref)
            if code is not None and code != 0:
                return RunStatus(state=state_from_exit_code(code), exit_code=code, message=message)
            low = (message or "").lower()
            if "timeout" in low or "timed out" in low or "deadline" in low:
                return RunStatus(state=RunState.timed_out, exit_code=code, message=message)
            return RunStatus(state=RunState.failed, exit_code=code, message=message or "the job ended with an error")
        return RunStatus(state=RunState.unknown, message=f"unknown job stage {stage or '(none)'}")

    def logs(self, ref: RemoteRef, follow: bool = False) -> Iterator[str]:
        try:
            for raw in self._job_logs(ref.id, self._ns(ref), follow):
                for line in str(raw).replace("\r\n", "\n").split("\n"):
                    line = line.rstrip("\r")
                    if line.startswith((LAUNCH_MARK, "===== Job started")):
                        continue
                    yield line
                    if line.startswith(MARK_DONE):
                        return
        except _NotFound:
            return

    def pull(self, ref: RemoteRef, dest: Path) -> list[Path]:
        bucket, run_dir = self._bucket(ref), self._run_dir(ref)
        out_prefix = f"{run_dir}/out/"
        files = [f for f in self._list_files(bucket, out_prefix.rstrip("/")) if str(f.path).startswith(out_prefix)]
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        root = dest.resolve()
        plan: list[tuple[Any, Path]] = []
        for f in files:
            rel = PurePosixPath(str(f.path)[len(out_prefix):])
            if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                continue
            local = dest.joinpath(*rel.parts)
            if not str(local.resolve()).startswith(str(root)):
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            plan.append((f, local))
        if plan:
            self._download(bucket, plan)
        log = dest / "_gpr" / "log.txt"
        if not log.exists():
            with contextlib.suppress(BackendError):
                lines = list(self.logs(ref, follow=False))
                if lines:
                    log.parent.mkdir(parents=True, exist_ok=True)
                    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if not plan and not log.exists():
            raise BackendError("This Hugging Face run has no outputs in storage.", kind="platform")
        if self.status(ref).state.finished:
            leftovers = [str(f.path) for f in self._list_files(bucket, run_dir) if
                         str(f.path).startswith(run_dir + "/")]
            if leftovers:
                self._delete_files(bucket, leftovers)
        return sorted(p for p in dest.rglob("*") if p.is_file())

    def cancel(self, ref: RemoteRef) -> None:
        ns = self._ns(ref)
        try:
            self._cancel_job(ref.id, ns)
        except _NotFound:
            return
        except BackendError:
            st = self.status(ref).state  # an error here is raised as is
            if st.finished or st == RunState.unknown:
                return
            raise
