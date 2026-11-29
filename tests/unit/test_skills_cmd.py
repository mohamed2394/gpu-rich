"""`gpu-rich skills ...`: locating the packaged skill and installing it. Never touches the real home or repo."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gpu_rich import skills_cmd
from gpu_rich.cli import app
from gpu_rich.skills_cmd import AGENTS, AgentDirs

REPO_SKILL = Path(__file__).resolve().parents[2] / "skills" / "gpu-rich"


def _fake_skill(root: Path, text: str = "fake") -> Path:
    folder = root / "gpu-rich"
    (folder / "references").mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\nname: gpu-rich\ndescription: {text}\n---\nbody\n")
    (folder / "references" / "a.md").write_text("ref\n")
    (folder / ".keep").write_text("")
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "x.pyc").write_bytes(b"\0")
    return folder


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A tmp project folder as cwd, a tmp HOME, and a tmp checkout skill. No package skill."""
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path / "gpr"))
    monkeypatch.chdir(project)
    source = _fake_skill(tmp_path / "checkout")
    monkeypatch.setattr(skills_cmd, "PACKAGE_DIR", tmp_path / "no-package" / "gpu-rich")
    monkeypatch.setattr(skills_cmd, "CHECKOUT_DIR", source)
    return {"home": home, "project": project, "source": source, "tmp": tmp_path}


def _run(*args: str):
    result = CliRunner().invoke(app, ["--json", *args])
    data = json.loads(result.stdout) if result.stdout.strip() else None
    return result.exit_code, data


def _files(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): p.read_text() for p in sorted(folder.rglob("*")) if p.is_file()}


# ---------- locating the skill -------------------------------------------------

def test_locate_prefers_the_package_folder(tmp_path, monkeypatch):
    pkg = _fake_skill(tmp_path / "pkg" / "_skills")
    src = _fake_skill(tmp_path / "src")
    monkeypatch.setattr(skills_cmd, "PACKAGE_DIR", pkg)
    monkeypatch.setattr(skills_cmd, "CHECKOUT_DIR", src)
    assert skills_cmd.locate() == (pkg, "package")


def test_locate_falls_back_to_the_checkout(tmp_path, monkeypatch):
    src = _fake_skill(tmp_path / "src")
    monkeypatch.setattr(skills_cmd, "PACKAGE_DIR", tmp_path / "missing" / "gpu-rich")
    monkeypatch.setattr(skills_cmd, "CHECKOUT_DIR", src)
    assert skills_cmd.locate() == (src, "checkout")


def test_locate_fails_clearly_when_nothing_is_there(tmp_path, monkeypatch):
    monkeypatch.setattr(skills_cmd, "PACKAGE_DIR", tmp_path / "a" / "gpu-rich")
    monkeypatch.setattr(skills_cmd, "CHECKOUT_DIR", tmp_path / "b" / "gpu-rich")
    with pytest.raises(skills_cmd.SkillNotFound):
        skills_cmd.locate()
    code, data = _run("skills", "path")
    assert code == 2 and "missing" in data["error"]["message"]


def test_default_folders_point_at_package_data_and_repo():
    assert skills_cmd.PACKAGE_DIR.parts[-3:] == ("gpu_rich", "_skills", "gpu-rich")
    assert skills_cmd.CHECKOUT_DIR == REPO_SKILL
    assert (REPO_SKILL / "SKILL.md").is_file()


# ---------- path and show ----------------------------------------------------------

def test_path_and_show(env):
    code, data = _run("skills", "path")
    assert code == 0 and data == {"skill": "gpu-rich", "path": str(env["source"]), "origin": "checkout"}
    code, data = _run("skills", "show")
    assert code == 0
    assert data["content"].startswith("---\nname: gpu-rich")
    assert data["files"] == ["SKILL.md", "references/a.md"]
    human = CliRunner().invoke(app, ["skills", "show"])
    assert human.exit_code == 0 and "name: gpu-rich" in human.stdout


# ---------- install ------------------------------------------------------------------

def test_default_install_writes_shared_and_claude_folders(env):
    code, data = _run("skills", "install")
    assert code == 0
    project = env["project"]
    shared = project / ".agents" / "skills" / "gpu-rich"
    claude = project / ".claude" / "skills" / "gpu-rich"
    assert [r["path"] for r in data["installed"]] == [str(shared), str(claude)]
    assert {r["action"] for r in data["installed"]} == {"written"}
    assert set(data["installed"][0]["agents"]) == {"codex", "gemini", "qwen", "cursor"}
    assert data["installed"][1]["agents"] == ["claude"]
    assert data["scope"] == "project" and data["origin"] == "checkout"
    want = {"SKILL.md": (env["source"] / "SKILL.md").read_text(), "references/a.md": "ref\n"}
    assert _files(shared) == want and _files(claude) == want  # no .keep, no __pycache__
    assert not any(env["home"].iterdir()), "a project install must not write into HOME"


def test_install_twice_is_unchanged(env):
    _run("skills", "install")
    code, data = _run("skills", "install")
    assert code == 0 and {r["action"] for r in data["installed"]} == {"unchanged"}


def test_different_skill_is_not_overwritten_without_force(env):
    other = env["project"] / ".claude" / "skills" / "gpu-rich"
    other.mkdir(parents=True)
    (other / "SKILL.md").write_text("someone else's skill\n")
    code, data = _run("skills", "install")
    assert code == 2 and str(other) in data["error"]["message"] and "--force" in data["error"]["fix"]
    assert (other / "SKILL.md").read_text() == "someone else's skill\n"
    assert not (env["project"] / ".agents").exists(), "nothing is written when one target is blocked"

    code, data = _run("skills", "install", "--force")
    assert code == 0
    actions = {Path(r["path"]).parts[-3]: r["action"] for r in data["installed"]}
    assert actions == {".agents": "written", ".claude": "replaced"}
    assert (other / "SKILL.md").read_text() == (env["source"] / "SKILL.md").read_text()
    assert (other / "references" / "a.md").is_file()


def test_a_file_in_the_way_needs_force(env):
    target = env["project"] / ".agents" / "skills" / "gpu-rich"
    target.parent.mkdir(parents=True)
    target.write_text("not a folder")
    assert _run("skills", "install", "--agent", "codex")[0] == 2
    code, data = _run("skills", "install", "--agent", "codex", "--force")
    assert code == 0 and (target / "SKILL.md").is_file()


def test_global_install_goes_to_home(env):
    code, data = _run("skills", "install", "--global")
    assert code == 0 and data["scope"] == "global"
    home = env["home"]
    assert (home / ".agents" / "skills" / "gpu-rich" / "SKILL.md").is_file()
    assert (home / ".claude" / "skills" / "gpu-rich" / "SKILL.md").is_file()
    assert not any(env["project"].iterdir())


@pytest.mark.parametrize("agent,folder", [
    ("claude", ".claude/skills"),
    ("codex", ".agents/skills"),
    ("gemini", ".gemini/skills"),
    ("qwen", ".qwen/skills"),
    ("cursor", ".cursor/skills"),
])
def test_one_agent(env, agent, folder):
    code, data = _run("skills", "install", "--agent", agent)
    assert code == 0
    assert [r["path"] for r in data["installed"]] == [str(env["project"] / folder / "gpu-rich")]
    assert data["installed"][0]["fallback"] is False
    assert (env["project"] / folder / "gpu-rich" / "SKILL.md").is_file()


def test_agent_without_a_known_folder_falls_back_to_agents_skills(env, monkeypatch):
    monkeypatch.setitem(AGENTS, "qwen", AgentDirs("Qwen Code", None, False))
    code, data = _run("skills", "install", "--agent", "qwen")
    assert code == 0
    row = data["installed"][0]
    assert row["path"] == str(env["project"] / ".agents" / "skills" / "gpu-rich") and row["fallback"] is True
    assert any("fallback" in n for n in data["notes"])
    human = CliRunner().invoke(app, ["skills", "install", "--agent", "qwen"])
    assert "[fallback folder]" in human.stdout


def test_all_warns_about_an_older_copy_in_an_agent_folder(env):
    stale = env["project"] / ".qwen" / "skills" / "gpu-rich"
    stale.mkdir(parents=True)
    (stale / "SKILL.md").write_text("old\n")
    code, data = _run("skills", "install")
    assert code == 0
    assert any(str(stale) in n and "--agent qwen" in n for n in data["notes"])
    assert (stale / "SKILL.md").read_text() == "old\n"


def test_install_from_the_real_checkout_into_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(skills_cmd, "PACKAGE_DIR", tmp_path / "no-package" / "gpu-rich")
    code, data = _run("skills", "install", "--agent", "claude")
    assert code == 0 and data["source"] == str(REPO_SKILL)
    dest = tmp_path / ".claude" / "skills" / "gpu-rich"
    assert (dest / "SKILL.md").read_text() == (REPO_SKILL / "SKILL.md").read_text()
    assert (dest / "references" / "json-contract.md").is_file()
    assert not (dest / ".keep").exists()
