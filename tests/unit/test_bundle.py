"""Tests for gpu_rich.bundle: layout, manifest, skip rules, determinism, refusals, safe extraction."""
from __future__ import annotations

import io
import json
import os
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from gpu_rich import bundle as bundle_mod
from gpu_rich.bundle import BundleError, build_bundle, extract_bundle
from gpu_rich.models import MANIFEST_SCHEMA, Bundle, JobSpec

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
needs_symlink = pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A small job folder: train.py, a config, a package folder, and things that must be skipped."""
    root = tmp_path / "project"
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "train.py").write_text("print('hi')\n")
    (root / "config.yaml").write_text("lr: 0.1\n")
    (root / "notes.txt").write_text("not included\n")
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "model.py").write_text("X = 1\n")
    (root / "pkg" / "sub" / "data.csv").write_text("a,b\n1,2\n")
    return root


def spec_for(root: Path, **kwargs) -> JobSpec:
    kwargs.setdefault("source", root / "train.py")
    kwargs.setdefault("kind", "script")
    return JobSpec(**kwargs)


def names(path: Path) -> list[str]:
    with tarfile.open(path, "r:gz") as tar:
        return tar.getnames()


def read_member(path: Path, name: str) -> bytes:
    with tarfile.open(path, "r:gz") as tar:
        return tar.extractfile(name).read()


def make_tar(path: Path, members: list[tarfile.TarInfo], data: bytes = b"x") -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for info in members:
            if info.isfile():
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                tar.addfile(info)
    return path


# ---------------------------------------------------------------- layout and manifest


def test_layout_and_manifest(project: Path, tmp_path: Path) -> None:
    spec = spec_for(
        project,
        args=["--epochs", "3"],
        dependencies=["torch>=2", "numpy"],
        requires_python=">=3.10",
        max_hours=1.5,
        outputs=["outputs", "models/best.pt"],
        include=["config.yaml"],
        env={"WANDB_MODE": "offline"},
        secrets=["HF_TOKEN"],
    )
    built = build_bundle(spec, "run-001", tmp_path / "dest", now=NOW)

    assert isinstance(built, Bundle)
    assert built.path == tmp_path / "dest" / "run-001.tar.gz"
    assert built.size_bytes == built.path.stat().st_size
    assert names(built.path) == ["job", "job/config.yaml", "job/train.py", "manifest.json", "runner.py"]

    manifest = json.loads(read_member(built.path, "manifest.json"))
    assert manifest == built.manifest
    assert manifest == {
        "schema": MANIFEST_SCHEMA,
        "run_id": "run-001",
        "kind": "script",
        "entry": "train.py",
        "args": ["--epochs", "3"],
        "dependencies": ["torch>=2", "numpy"],
        "requires_python": ">=3.10",
        "outputs": ["outputs", "models/best.pt"],
        "env": {"WANDB_MODE": "offline"},
        "secret_names": ["HF_TOKEN"],
        "max_seconds": 5400,
        "created_at": "2026-01-02T03:04:05Z",
    }
    assert read_member(built.path, "job/train.py") == b"print('hi')\n"


def test_runner_is_a_byte_copy(project: Path, tmp_path: Path) -> None:
    built = build_bundle(spec_for(project), "r1", tmp_path / "dest")
    runner = Path(bundle_mod.__file__).parent / "bootstrap" / "runner.py"
    assert read_member(built.path, "runner.py") == runner.read_bytes()


def test_created_at_defaults_to_now_utc(project: Path, tmp_path: Path) -> None:
    built = build_bundle(spec_for(project), "r1", tmp_path / "dest")
    created = datetime.fromisoformat(built.manifest["created_at"].replace("Z", "+00:00"))
    assert abs((datetime.now(timezone.utc) - created).total_seconds()) < 60


def test_notebook_kind(tmp_path: Path) -> None:
    root = tmp_path / "nb"
    root.mkdir()
    (root / "demo.ipynb").write_text("{}")
    built = build_bundle(JobSpec(source=root / "demo.ipynb", kind="notebook"), "r1", tmp_path / "dest")
    assert built.manifest["kind"] == "notebook"
    assert built.manifest["entry"] == "demo.ipynb"
    assert "job/demo.ipynb" in names(built.path)


def test_include_folder_keeps_relative_paths(project: Path, tmp_path: Path) -> None:
    built = build_bundle(spec_for(project, include=["pkg", "config.yaml"]), "r1", tmp_path / "dest")
    assert names(built.path) == [
        "job",
        "job/config.yaml",
        "job/pkg",
        "job/pkg/__init__.py",
        "job/pkg/model.py",
        "job/pkg/sub",
        "job/pkg/sub/data.csv",
        "job/train.py",
        "manifest.json",
        "runner.py",
    ]
    assert "job/notes.txt" not in names(built.path)


def test_include_nested_file_and_dot(project: Path, tmp_path: Path) -> None:
    nested = build_bundle(spec_for(project, include=["pkg/sub/data.csv"]), "r1", tmp_path / "dest")
    assert names(nested.path) == [
        "job", "job/pkg", "job/pkg/sub", "job/pkg/sub/data.csv", "job/train.py", "manifest.json", "runner.py",
    ]
    whole = build_bundle(spec_for(project, include=["."]), "r2", tmp_path / "dest")
    assert {"job/notes.txt", "job/pkg/model.py", "job/train.py"} <= set(names(whole.path))


def test_secret_values_never_enter_the_bundle(project: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_very_secret_value")
    built = build_bundle(spec_for(project, secrets=["HF_TOKEN"], include=["."]), "r1", tmp_path / "dest")
    with tarfile.open(built.path, "r:gz") as tar:
        blob = b"".join(tar.extractfile(m).read() for m in tar.getmembers() if m.isfile())
    assert b"hf_very_secret_value" not in blob
    assert built.manifest["secret_names"] == ["HF_TOKEN"]


# ---------------------------------------------------------------- skip rules


def test_skip_rules(project: Path, tmp_path: Path) -> None:
    for folder in (".git", "__pycache__", ".venv", "venv", "node_modules", ".ipynb_checkpoints"):
        (project / folder).mkdir()
        (project / folder / "junk.txt").write_text("junk")
    (project / "pkg" / "__pycache__").mkdir()
    (project / "pkg" / "__pycache__" / "model.cpython-312.pyc").write_bytes(b"\x00")
    (project / "pkg" / "stale.pyc").write_bytes(b"\x00")
    (project / "pkg" / ".DS_Store").write_bytes(b"\x00")
    (project / ".DS_Store").write_bytes(b"\x00")
    (project / "outputs").mkdir()
    (project / "outputs" / "old.txt").write_text("old run")
    (project / "models").mkdir()
    (project / "models" / "best.pt").write_bytes(b"weights")
    (project / "models" / "labels.json").write_text("{}")

    spec = spec_for(project, include=["."], outputs=["outputs", "./models/best.pt"])
    got = set(names(build_bundle(spec, "r1", tmp_path / "dest").path))

    assert got == {
        "job", "job/train.py", "job/config.yaml", "job/notes.txt", "job/models", "job/models/labels.json",
        "job/pkg", "job/pkg/__init__.py", "job/pkg/model.py", "job/pkg/sub", "job/pkg/sub/data.csv",
        "manifest.json", "runner.py",
    }


def test_explicit_include_of_a_skipped_path_is_still_skipped(project: Path, tmp_path: Path) -> None:
    (project / "outputs").mkdir()
    (project / "outputs" / "old.txt").write_text("old")
    (project / ".venv").mkdir()
    (project / ".venv" / "pyvenv.cfg").write_text("x")
    built = build_bundle(spec_for(project, include=["outputs", ".venv"]), "r1", tmp_path / "dest")
    assert names(built.path) == ["job", "job/train.py", "manifest.json", "runner.py"]


# ---------------------------------------------------------------- determinism


def test_same_input_gives_same_sha256(project: Path, tmp_path: Path) -> None:
    spec = spec_for(project, include=["pkg", "config.yaml"], env={"B": "2", "A": "1"})
    first = build_bundle(spec, "r1", tmp_path / "a", now=NOW)
    os.utime(project / "pkg" / "model.py", (1, 1))  # a new mtime must not change the archive
    os.utime(project / "train.py", (2_000_000_000, 2_000_000_000))
    second = build_bundle(spec, "r1", tmp_path / "b", now=NOW)
    assert first.sha256 == second.sha256
    assert first.path.read_bytes() == second.path.read_bytes()

    (project / "pkg" / "model.py").write_text("X = 2\n")
    third = build_bundle(spec, "r1", tmp_path / "c", now=NOW)
    assert third.sha256 != first.sha256


def test_archive_metadata_is_normalised(project: Path, tmp_path: Path) -> None:
    (project / "run.sh").write_text("#!/bin/sh\n")
    (project / "run.sh").chmod(0o755)
    built = build_bundle(spec_for(project, include=["pkg", "run.sh"]), "r1", tmp_path / "dest", now=NOW)
    with tarfile.open(built.path, "r:gz") as tar:
        members = tar.getmembers()
    assert [m.name for m in members] == sorted(m.name for m in members)
    for member in members:
        assert (member.mtime, member.uid, member.gid, member.uname, member.gname) == (0, 0, 0, "", "")
        assert member.mode == (0o755 if member.isdir() or member.name == "job/run.sh" and os.name != "nt" else 0o644)


# ---------------------------------------------------------------- refusals


def test_refuses_missing_source(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="not found"):
        build_bundle(JobSpec(source=tmp_path / "nope.py", kind="script"), "r1", tmp_path / "dest")
    assert issubclass(BundleError, ValueError)


@pytest.mark.parametrize(("name", "kind"), [("train.py", "notebook"), ("demo.ipynb", "script"), ("job.txt", "script")])
def test_refuses_kind_extension_mismatch(tmp_path: Path, name: str, kind: str) -> None:
    (tmp_path / name).write_text("{}")
    with pytest.raises(BundleError, match="needs a"):
        build_bundle(JobSpec(source=tmp_path / name, kind=kind), "r1", tmp_path / "dest")


def test_refuses_include_that_escapes(project: Path, tmp_path: Path) -> None:
    (tmp_path / "outside.txt").write_text("secret")
    for bad in ("../outside.txt", "pkg/../../outside.txt", str(tmp_path / "outside.txt")):
        with pytest.raises(BundleError, match="escapes|relative"):
            build_bundle(spec_for(project, include=[bad]), "r1", tmp_path / "dest")
    assert not (tmp_path / "dest" / "r1.tar.gz").exists()


def test_refuses_missing_include(project: Path, tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="Include path not found"):
        build_bundle(spec_for(project, include=["nope.txt"]), "r1", tmp_path / "dest")


def test_refuses_output_that_escapes(project: Path, tmp_path: Path) -> None:
    for bad in ("../results", "/abs/results", "."):
        with pytest.raises(BundleError, match="[Oo]utput"):
            build_bundle(spec_for(project, outputs=[bad]), "r1", tmp_path / "dest")


def test_refuses_unsafe_run_id(project: Path, tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="Run id"):
        build_bundle(spec_for(project), "../evil", tmp_path / "dest")


def test_refuses_bundle_above_the_size_limit(project: Path, tmp_path: Path, monkeypatch) -> None:
    (project / "big.bin").write_bytes(b"\0" * 300_000)
    spec = spec_for(project, include=["big.bin"])
    build_bundle(spec, "ok", tmp_path / "dest")  # fine under the real limit
    monkeypatch.setattr(bundle_mod, "MAX_BUNDLE_BYTES", 200_000)
    with pytest.raises(BundleError, match="too big"):
        build_bundle(spec, "r1", tmp_path / "dest")
    assert not (tmp_path / "dest" / "r1.tar.gz").exists()
    assert bundle_mod.MAX_BUNDLE_BYTES == 200_000


def test_size_limit_constant() -> None:
    assert bundle_mod.MAX_BUNDLE_BYTES == 20 * 1024 * 1024


@needs_symlink
def test_symlink_inside_the_tree_stores_the_content(project: Path, tmp_path: Path) -> None:
    (project / "pkg" / "alias.py").symlink_to(project / "pkg" / "model.py")
    (project / "linked").symlink_to(project / "pkg" / "sub", target_is_directory=True)
    built = build_bundle(spec_for(project, include=["pkg", "linked"]), "r1", tmp_path / "dest")
    with tarfile.open(built.path, "r:gz") as tar:
        assert all(m.isfile() or m.isdir() for m in tar.getmembers())
        assert tar.extractfile("job/pkg/alias.py").read() == b"X = 1\n"
        assert tar.extractfile("job/linked/data.csv").read() == b"a,b\n1,2\n"


@needs_symlink
def test_refuses_symlink_that_points_outside(project: Path, tmp_path: Path) -> None:
    (tmp_path / "outside.txt").write_text("secret")
    (tmp_path / "outside_dir").mkdir()
    (project / "pkg" / "leak.txt").symlink_to(tmp_path / "outside.txt")
    with pytest.raises(BundleError, match="outside the source folder"):
        build_bundle(spec_for(project, include=["pkg"]), "r1", tmp_path / "dest")
    (project / "pkg" / "leak.txt").unlink()

    (project / "leakdir").symlink_to(tmp_path / "outside_dir", target_is_directory=True)
    with pytest.raises(BundleError, match="outside the source folder"):
        build_bundle(spec_for(project, include=["leakdir"]), "r1", tmp_path / "dest")
    with pytest.raises(BundleError, match="outside the source folder"):
        build_bundle(spec_for(project, include=["."]), "r1", tmp_path / "dest")


@needs_symlink
def test_symlink_loop_and_broken_symlink(project: Path, tmp_path: Path) -> None:
    (project / "pkg" / "loop").symlink_to(project / "pkg", target_is_directory=True)
    built = build_bundle(spec_for(project, include=["pkg"]), "r1", tmp_path / "dest")
    assert "job/pkg/model.py" in names(built.path)
    assert not any(name.startswith("job/pkg/loop/") for name in names(built.path))

    (project / "pkg" / "broken").symlink_to(project / "pkg" / "gone.txt")
    with pytest.raises(BundleError, match="broken symlink"):
        build_bundle(spec_for(project, include=["pkg"]), "r2", tmp_path / "dest")


# ---------------------------------------------------------------- extract_bundle


def test_extract_round_trip(project: Path, tmp_path: Path) -> None:
    built = build_bundle(spec_for(project, include=["pkg", "config.yaml"]), "r1", tmp_path / "dest", now=NOW)
    target = tmp_path / "unpacked" / "deep"
    assert extract_bundle(built.path, target) == target
    assert json.loads((target / "manifest.json").read_text()) == built.manifest
    assert (target / "runner.py").read_bytes() == read_member(built.path, "runner.py")
    assert (target / "job" / "train.py").read_text() == "print('hi')\n"
    assert (target / "job" / "pkg" / "sub" / "data.csv").read_text() == "a,b\n1,2\n"
    extracted = sorted(p.relative_to(target).as_posix() for p in target.rglob("*"))
    assert extracted == sorted(names(built.path))


def _file(name: str) -> tarfile.TarInfo:
    return tarfile.TarInfo(name)


def _link(name: str, target: str, kind: bytes) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = target
    return info


@pytest.mark.parametrize(
    "members",
    [
        [_file("/abs/evil.txt")],
        [_file("../evil.txt")],
        [_file("job/../../evil.txt")],
        [_file("job\\..\\evil.txt")],
        [_file("C:/evil.txt")],
        [_link("job/link", "/etc/passwd", tarfile.SYMTYPE)],
        [_link("job/link", "../../outside", tarfile.SYMTYPE)],
        [_file("job/ok.txt"), _link("job/hard", "job/ok.txt", tarfile.LNKTYPE)],
        [_link("job/fifo", "", tarfile.FIFOTYPE)],
    ],
    ids=["absolute", "dotdot", "nested-dotdot", "backslash", "drive", "symlink-abs", "symlink-rel", "hardlink", "fifo"],
)
def test_extract_refuses_a_malicious_tar(tmp_path: Path, members: list[tarfile.TarInfo]) -> None:
    evil = make_tar(tmp_path / "evil.tar.gz", [_file("job/first.txt"), *members])
    target = tmp_path / "target"
    with pytest.raises(BundleError, match="Unsafe bundle"):
        extract_bundle(evil, target)
    assert not target.exists() or not any(target.iterdir())  # nothing was written
    assert not (tmp_path / "evil.txt").exists()


def test_extract_refuses_garbage_and_missing_files(tmp_path: Path) -> None:
    (tmp_path / "garbage.tar.gz").write_bytes(b"this is not a tar file")
    with pytest.raises(BundleError, match="Cannot unpack"):
        extract_bundle(tmp_path / "garbage.tar.gz", tmp_path / "t1")
    with pytest.raises(BundleError, match="Cannot unpack"):
        extract_bundle(tmp_path / "missing.tar.gz", tmp_path / "t2")


def test_extract_refuses_an_oversized_archive(tmp_path: Path, monkeypatch) -> None:
    big = make_tar(tmp_path / "big.tar.gz", [_file("job/big.bin")], data=b"\0" * 5000)
    monkeypatch.setattr(bundle_mod, "MAX_BUNDLE_BYTES", 1000)
    with pytest.raises(BundleError, match="Unsafe bundle"):
        extract_bundle(big, tmp_path / "target")
