"""`gpu-rich skills ...`: put the agent skill pack where a coding agent finds it.

The skill pack is one folder in the open Agent Skills format (https://agentskills.io/specification):
`gpu-rich/SKILL.md` plus `gpu-rich/references/*.md`. An agent loads it by name and description.

Skill folders, read from each agent's own documentation on 2026-11-29:

  Claude Code  .claude/skills/<name>/ and ~/.claude/skills/<name>/
               https://code.claude.com/docs/en/skills
  Codex CLI    .agents/skills/<name>/ (repo) and ~/.agents/skills/<name>/ (user). No ~/.codex/skills in the docs.
               https://developers.openai.com/codex/skills (redirects to https://learn.chatgpt.com/docs/build-skills)
  Gemini CLI   .gemini/skills/ or the alias .agents/skills/ (workspace); ~/.gemini/skills/ or ~/.agents/skills/ (user).
               When both hold the same skill, .agents/skills/ wins.
               https://geminicli.com/docs/cli/skills/
  Qwen Code    .qwen/skills/ or .agents/skills/ (project); ~/.qwen/skills/ or ~/.agents/skills/ (personal).
               When both hold the same skill, .qwen/skills/ wins.
               https://qwenlm.github.io/qwen-code-docs/en/users/features/skills/
  Cursor       .cursor/skills/ or .agents/skills/ (project); ~/.cursor/skills/ or ~/.agents/skills/ (user).
               https://cursor.com/docs/context/skills

So `.agents/skills/` is the one folder that Codex, Gemini CLI, Qwen Code and Cursor all read, and Claude Code
needs its own `.claude/skills/`. `--agent all` writes exactly these two folders. An agent whose entry below has
no folder of its own (`native=None`) falls back to `.agents/skills/`, and the output says so.
"""
from __future__ import annotations

import hashlib
import shutil
from enum import Enum
from pathlib import Path
from typing import Annotated, NamedTuple

import typer

from .output import emit, fail

SKILL_NAME = "gpu-rich"
SHARED_DIR = ".agents/skills"  # the cross-agent convention
_SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", ".keep")

# How the wheel ships the skill (hatch force-include: skills/ -> gpu_rich/_skills/), then a source checkout.
PACKAGE_DIR = Path(__file__).resolve().parent / "_skills" / SKILL_NAME
CHECKOUT_DIR = Path(__file__).resolve().parents[2] / "skills" / SKILL_NAME


class AgentDirs(NamedTuple):
    label: str
    native: str | None  # the agent's own skills folder, relative to the project root or to the home folder
    reads_shared: bool  # True when the agent's docs say it reads .agents/skills/


AGENTS: dict[str, AgentDirs] = {
    "claude": AgentDirs("Claude Code", ".claude/skills", False),
    "codex": AgentDirs("Codex CLI", SHARED_DIR, True),
    "gemini": AgentDirs("Gemini CLI", ".gemini/skills", True),
    "qwen": AgentDirs("Qwen Code", ".qwen/skills", True),
    "cursor": AgentDirs("Cursor", ".cursor/skills", True),
}


class Agent(str, Enum):
    claude = "claude"
    codex = "codex"
    gemini = "gemini"
    qwen = "qwen"
    cursor = "cursor"
    all = "all"


class SkillNotFound(LookupError):
    pass


def locate() -> tuple[Path, str]:
    """Return (folder of the packaged skill, "package" or "checkout")."""
    for folder, origin in ((PACKAGE_DIR, "package"), (CHECKOUT_DIR, "checkout")):
        if (folder / "SKILL.md").is_file():
            return folder, origin
    raise SkillNotFound(
        f"The skill pack is missing. Looked in {PACKAGE_DIR} and {CHECKOUT_DIR}."
    )


def _locate_or_fail() -> tuple[Path, str]:
    try:
        return locate()
    except SkillNotFound as e:
        fail(str(e), kind="usage", fix="Install gpu-rich again, or run it from a clone of the repository.")


def targets(agent: str, base: Path) -> tuple[list[dict], list[str]]:
    """Return ([{path, agents, fallback}], notes) for one agent name or for "all"."""
    notes: list[str] = []
    if agent == "all":
        shared = [k for k, a in AGENTS.items() if a.reads_shared or a.native is None]
        own = [k for k, a in AGENTS.items() if k not in shared]
        plan = [{"path": base / SHARED_DIR / SKILL_NAME, "agents": shared, "fallback": False}]
        plan += [{"path": base / AGENTS[k].native / SKILL_NAME, "agents": [k], "fallback": False} for k in own]
        for k in shared:  # an older copy in an agent's own folder can hide the new one
            native = AGENTS[k].native
            if native and native != SHARED_DIR and (base / native / SKILL_NAME).exists():
                notes.append(f"{AGENTS[k].label} also has a copy in {base / native / SKILL_NAME}. "
                             f"Update it with `gpu-rich skills install --agent {k}` or delete it.")
        return plan, notes
    info = AGENTS[agent]
    if info.native is None:
        notes.append(f"{info.label} has no confirmed skills folder. The skill goes to {SHARED_DIR}/ (fallback).")
        return [{"path": base / SHARED_DIR / SKILL_NAME, "agents": [agent], "fallback": True}], notes
    return [{"path": base / info.native / SKILL_NAME, "agents": [agent], "fallback": False}], notes


def _digest(folder: Path) -> dict[str, str]:
    """Map each file below `folder` to its sha256, without the files a copy leaves out."""
    out: dict[str, str] = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not _SKIP(str(p.parent), [p.name]) and "__pycache__" not in p.parts:
            out[p.relative_to(folder).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)


def install_skill(source: Path, agent: str, base: Path, force: bool = False) -> tuple[list[dict], list[str]]:
    """Copy the skill to every target folder. Nothing is written when one target needs `force`.

    Returns ([{path, agents, fallback, action}], notes); action is written, replaced or unchanged.
    Raises FileExistsError with the blocked paths when a target holds something else and `force` is False.
    """
    plan, notes = targets(agent, base)
    want = _digest(source)
    for item in plan:
        dest: Path = item["path"]
        if not (dest.exists() or dest.is_symlink()):
            item["action"] = "written"
        elif dest.is_dir() and not dest.is_symlink() and _digest(dest) == want:
            item["action"] = "unchanged"
        else:
            item["action"] = "replaced"
    blocked = [str(i["path"]) for i in plan if i["action"] == "replaced"]
    if blocked and not force:
        raise FileExistsError(", ".join(blocked))
    for item in plan:
        dest = item["path"]
        if item["action"] == "unchanged":
            continue
        if item["action"] == "replaced":
            _remove(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, dest, ignore=_SKIP)
    return plan, notes


skills_app = typer.Typer(no_args_is_help=True, help="Install the agent skill pack that teaches a coding agent to use gpu-rich.")


@skills_app.command("install")
def install(
    agent: Annotated[Agent, typer.Option("--agent", "-a", help="Which coding agent. `all` writes .agents/skills/ and .claude/skills/.")] = Agent.all,
    global_: Annotated[bool, typer.Option("--global/--project", help="Your home folder (all projects), or the current folder.")] = False,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing skill folder that differs.")] = False,
):
    """Copy the skill pack into the skills folder of your coding agent."""
    source, origin = _locate_or_fail()
    base = Path.home() if global_ else Path.cwd()
    try:
        plan, notes = install_skill(source, agent.value, base, force=force)
    except FileExistsError as e:
        fail(f"A different skill already exists at: {e}. Nothing was written.", kind="usage",
             fix="Run the command again with --force to replace it.")
    rows = [{"path": str(i["path"]), "agents": i["agents"], "action": i["action"], "fallback": i["fallback"]} for i in plan]
    human = [f"{r['action']:<10} {r['path']}  ({', '.join(AGENTS[a].label for a in r['agents'])})"
             + ("  [fallback folder]" if r["fallback"] else "") for r in rows]
    human += [f"note: {n}" for n in notes]
    human.append("Start a new agent session so it finds the skill.")
    emit({"skill": SKILL_NAME, "source": str(source), "origin": origin, "scope": "global" if global_ else "project",
          "installed": rows, "notes": notes}, "\n".join(human))


@skills_app.command("path")
def path():
    """Print the folder of the packaged skill."""
    source, origin = _locate_or_fail()
    emit({"skill": SKILL_NAME, "path": str(source), "origin": origin}, str(source))


@skills_app.command("show")
def show():
    """Print SKILL.md."""
    source, origin = _locate_or_fail()
    text = (source / "SKILL.md").read_text(encoding="utf-8")
    files = sorted(_digest(source))
    emit({"skill": SKILL_NAME, "path": str(source / "SKILL.md"), "origin": origin, "files": files, "content": text},
         text.rstrip("\n"))


def register(app: typer.Typer) -> None:
    app.add_typer(skills_app, name="skills")
