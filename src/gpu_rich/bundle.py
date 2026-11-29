"""Pack a JobSpec into the one .tar.gz that every adapter ships, and unpack it safely.

Archive layout:
    manifest.json   what to run and how (schema below)
    runner.py       byte copy of gpu_rich/bootstrap/runner.py
    job/            the entry file plus every `include` path, at the same relative path

manifest.json (schema = models.MANIFEST_SCHEMA):
    {"schema": 1, "run_id": str, "kind": "script"|"notebook", "entry": "<file name inside job/>",
     "args": [str], "dependencies": [str], "requires_python": str|null, "outputs": [str],
     "env": {str: str}, "secret_names": [str], "max_seconds": int, "created_at": "<UTC ISO 8601>"}

Secret values never go into a bundle; only their names do.
"""
from __future__ import annotations

import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path, PurePath, PurePosixPath

from .models import MANIFEST_SCHEMA, Bundle, JobSpec

MAX_BUNDLE_BYTES = 20 * 1024 * 1024
SKIP_NAMES = frozenset(
    {".git", "__pycache__", ".venv", "venv", "node_modules", ".ipynb_checkpoints", ".DS_Store"}
)
SKIP_PATTERNS = ("*.pyc",)

_EXTENSIONS = {"script": ".py", "notebook": ".ipynb"}
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class BundleError(ValueError):
    """The job cannot be packed, or an archive cannot be unpacked safely."""


def build_bundle(spec: JobSpec, run_id: str, dest_dir: Path, now: datetime | None = None) -> Bundle:
    """Write `dest_dir/<run_id>.tar.gz` and return its description.

    The archive is deterministic: the same files, spec, run_id and `now` give the same sha256.
    `now` sets `created_at` in the manifest (default: the current UTC time).
    """
    if not _RUN_ID.match(run_id):
        raise BundleError(f"Run id {run_id!r} is not a safe file name (letters, digits, '.', '_', '-').")
    source = Path(spec.source).expanduser().absolute()
    if not source.is_file():
        raise BundleError(f"Source file not found: {source}")
    expected = _EXTENSIONS[spec.kind]
    if source.suffix.lower() != expected:
        raise BundleError(f"A {spec.kind} job needs a {expected} file, got '{source.name}'.")
    root = source.parent.resolve()
    outputs = [_relative(text, "output") for text in spec.outputs]
    for text, rel in zip(spec.outputs, outputs):
        if not rel.parts:
            raise BundleError(f"Output path '{text}' must name a file or folder below the source folder.")

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "run_id": run_id,
        "kind": spec.kind,
        "entry": source.name,
        "args": list(spec.args),
        "dependencies": list(spec.dependencies),
        "requires_python": spec.requires_python,
        "outputs": list(spec.outputs),
        "env": dict(spec.env),
        "secret_names": list(spec.secrets),
        "max_seconds": int(spec.max_hours * 3600),
        "created_at": _iso(now or datetime.now(timezone.utc)),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    runner_bytes = resources.files("gpu_rich.bootstrap").joinpath("runner.py").read_bytes()

    files, dirs = _collect_job(root, source, spec.include, outputs)
    total = len(manifest_bytes) + len(runner_bytes) + sum(path.stat().st_size for path in files.values())
    if total > MAX_BUNDLE_BYTES:
        raise BundleError(
            f"The bundle is too big: {total / 1e6:.1f} MB, the limit is {MAX_BUNDLE_BYTES / 1e6:.1f} MB. "
            "Ship less with `include`, or download large data inside the job."
        )

    entries: dict[str, tuple[bytes | None, int]] = {  # archive name -> (content or None for a folder, mode)
        "manifest.json": (manifest_bytes, 0o644),
        "runner.py": (runner_bytes, 0o644),
        "job": (None, 0o755),
    }
    for rel in dirs:
        entries[f"job/{rel}"] = (None, 0o755)
    for rel, path in files.items():
        mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
        entries[f"job/{rel}"] = (path.read_bytes(), mode)

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{run_id}.tar.gz"
    tmp = dest_dir / f".{run_id}.tar.gz.tmp"
    try:
        _write_archive(tmp, entries)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return Bundle(
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size_bytes=path.stat().st_size,
        manifest=manifest,
    )


def extract_bundle(path: Path, dest: Path) -> Path:
    """Unpack a bundle into `dest` (created if missing) and return `dest`.

    Refuses any archive with an absolute path, a `..` part, a link or a special file.
    Nothing is written when the archive is refused.
    """
    path, dest = Path(path), Path(dest)
    try:
        with tarfile.open(path, "r:gz") as tar:
            members = tar.getmembers()
            total = 0
            for member in members:
                name = member.name
                parts = PurePosixPath(name).parts
                if name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name) or "\\" in name:
                    raise BundleError(f"Unsafe bundle {path.name}: absolute or non-portable path '{name}'.")
                if ".." in parts:
                    raise BundleError(f"Unsafe bundle {path.name}: path '{name}' leaves the target folder.")
                if not (member.isfile() or member.isdir()):
                    raise BundleError(f"Unsafe bundle {path.name}: '{name}' is a link or a special file.")
                total += member.size
            if total > MAX_BUNDLE_BYTES:
                raise BundleError(f"Unsafe bundle {path.name}: it unpacks to {total / 1e6:.1f} MB.")
            dest.mkdir(parents=True, exist_ok=True)
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, members=members, filter="data")
            else:  # Python 3.11.0 to 3.11.3; the checks above already cover the same cases
                tar.extractall(dest, members=members)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise BundleError(f"Cannot unpack bundle {path}: {exc}") from exc
    return dest


def _iso(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _relative(text: str, what: str) -> PurePosixPath:
    """Check a user path that must stay below the source folder; return it in normal form."""
    pure = PurePath(text)
    if pure.is_absolute() or text.startswith(("/", "\\", "~")) or pure.drive:
        raise BundleError(f"The {what} path '{text}' must be relative to the source folder.")
    if ".." in pure.parts:
        raise BundleError(f"The {what} path '{text}' escapes the source folder ('..' is not allowed).")
    return PurePosixPath(*pure.parts)


def _skipped(rel: PurePosixPath, outputs: list[PurePosixPath]) -> bool:
    for part in rel.parts:
        if part in SKIP_NAMES or any(fnmatch.fnmatch(part, pattern) for pattern in SKIP_PATTERNS):
            return True
    return any(rel == out or out in rel.parents for out in outputs)


def _collect_job(
    root: Path, source: Path, include: list[str], outputs: list[PurePosixPath]
) -> tuple[dict[str, Path], set[str]]:
    """Return ({path below job/: real file}, {folder paths below job/}) for the entry and the includes."""
    files: dict[str, Path] = {source.name: source.resolve()}
    dirs: set[str] = set()

    def add(path: Path, rel: PurePosixPath, trail: tuple[Path, ...]) -> None:
        if _skipped(rel, outputs):
            return
        real = path.resolve()
        if real != root and root not in real.parents:
            raise BundleError(f"'{rel}' points outside the source folder (to {real}); it cannot be bundled.")
        if real.is_dir():
            if real in trail:  # a symlink loop
                return
            dirs.update(parent.as_posix() for parent in [rel, *rel.parents] if parent.parts)
            for name in sorted(os.listdir(real)):
                add(path / name, rel / name, trail + (real,))
        elif real.is_file():
            dirs.update(parent.as_posix() for parent in rel.parents if parent.parts)
            files[rel.as_posix()] = real
        elif path.is_symlink():
            raise BundleError(f"'{rel}' is a broken symlink; it cannot be bundled.")
        # sockets, fifos and devices are left out

    for text in include:
        rel = _relative(text, "include")
        path = root.joinpath(*rel.parts)
        if not path.exists() and not path.is_symlink():
            raise BundleError(f"Include path not found: '{text}' (looked in {root}).")
        add(path, rel, ())
    return files, dirs


def _write_archive(path: Path, entries: dict[str, tuple[bytes | None, int]]) -> None:
    """Write a tar.gz with sorted entries and fixed metadata, so equal input gives equal bytes."""
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for name in sorted(entries):
                    content, mode = entries[name]
                    info = tarfile.TarInfo(name)
                    info.mtime = 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mode = mode
                    if content is None:
                        info.type = tarfile.DIRTYPE
                        tar.addfile(info)
                    else:
                        info.size = len(content)
                        tar.addfile(info, io.BytesIO(content))
