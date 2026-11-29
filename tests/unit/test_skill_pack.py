"""Checks on the agent skill pack in skills/gpu-rich/.

The skill is the contract an agent learns the CLI from, so every command and flag it names must exist.
Spec: https://agentskills.io/specification
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
import typer.main
import yaml

from gpu_rich.cli import app

SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "gpu-rich"
SKILL_MD = SKILL_DIR / "SKILL.md"
DOCS = [SKILL_MD, *sorted((SKILL_DIR / "references").glob("*.md"))]

# Catalog commands agreed in the plan. They are allowed even before their module is registered.
CATALOG_CONTRACT: dict[tuple[str, ...], set[str]] = {
    ("search",): {"--task", "--framework", "--max-vram", "--source", "--kind", "--all", "--limit", "--full"},
    ("show",): set(),
    ("fetch",): {"-o", "--out", "--variant"},
    ("report",): set(),
    ("catalog", "info"): set(),
    ("catalog", "update"): set(),
}
GLOBAL_FLAGS = {"--json", "--quiet", "-q", "--version", "--help"}
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _frontmatter(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    head, body = text[4:].split("\n---\n", 1)
    data = yaml.safe_load(head)
    assert isinstance(data, dict)
    return data, body


def _code_snippets(text: str) -> list[str]:
    """Every line of a fenced code block and every inline code span."""
    out: list[str] = []
    fenced = re.compile(r"^```[^\n]*\n(.*?)^```", re.M | re.S)
    for block in fenced.findall(text):
        out += [line.split(" #", 1)[0] for line in block.splitlines()]
    rest = fenced.sub("", text)
    out += re.findall(r"`([^`\n]+)`", rest)
    return out


def _invocations(text: str) -> list[list[str]]:
    """Token lists that follow each `gpu-rich` in the code of a document."""
    found = []
    for snippet in _code_snippets(text):
        for m in re.finditer(r"(?<![\w/.-])gpu-rich(?![\w/.-])(.*)", snippet):
            tail = m.group(1).replace("[", " ").replace("]", " ").replace("|", " ")
            try:
                tokens = shlex.split(tail)
            except ValueError:
                tokens = tail.split()
            found.append(tokens)
    return found


# Typer may ship its own copy of click, so commands are checked by shape, not by class.
def _is_group(cmd) -> bool:
    return isinstance(getattr(cmd, "commands", None), dict)


def _cli():
    cmd = typer.main.get_command(app)
    assert _is_group(cmd)
    return cmd


def _options(cmd) -> set[str]:
    opts: set[str] = {"--help"}
    for p in cmd.params:
        names = list(getattr(p, "opts", [])) + list(getattr(p, "secondary_opts", []))
        opts.update(n for n in names if n.startswith("-"))
    return opts


def _resolve(tokens: list[str]) -> tuple[tuple[str, ...], set[str], list[str]] | None:
    """Return (command path, allowed flags, flags used), or None for a bare `gpu-rich`."""
    i = 0
    while i < len(tokens) and tokens[i] in GLOBAL_FLAGS:
        i += 1
    rest = tokens[i:]
    if not rest or rest[0].startswith(("-", "<")) or not re.match(r"^[a-z]", rest[0]):
        return None
    group = _cli()
    path: list[str] = []
    cmd = group
    def word(tok: str) -> bool:
        return bool(re.match(r"^[a-z][a-z-]*$", tok))

    while rest and _is_group(cmd) and word(rest[0]):
        path.append(rest[0])
        cmd = cmd.commands.get(rest.pop(0))
    if cmd is None and path == ["catalog"] and rest and word(rest[0]):
        path.append(rest.pop(0))  # the `catalog` group is not registered yet
    used = []
    for tok in rest:
        if tok == "--":
            break  # everything after `--` goes to the job
        if tok.startswith("-") and len(tok) > 1:
            used.append(tok.split("=", 1)[0])
    if cmd is not None and not _is_group(cmd):
        return tuple(path), _options(cmd), used
    key = tuple(path)
    assert key in CATALOG_CONTRACT, f"`gpu-rich {' '.join(path)}` is not a command of the CLI"
    return key, CATALOG_CONTRACT[key] | {"--help"}, used


# ---------- frontmatter ------------------------------------------------------

def test_frontmatter_follows_the_spec():
    data, body = _frontmatter(SKILL_MD)
    assert set(data) <= {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
    name = data["name"]
    assert name == SKILL_DIR.name == "gpu-rich"
    assert 1 <= len(name) <= 64 and NAME_RE.match(name) and "--" not in name
    desc = data["description"]
    assert isinstance(desc, str) and 1 <= len(desc) <= 1024
    for word in ("train", "notebook", "GPU", "Kaggle", "Colab", "Modal", "recipe"):
        assert word.lower() in desc.lower(), f"description should mention {word}"
    if "compatibility" in data:
        assert 1 <= len(data["compatibility"]) <= 500
    if "metadata" in data:
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in data["metadata"].items())
    assert body.strip()


def test_skill_md_stays_short():
    lines = SKILL_MD.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 160, "keep SKILL.md short; move depth into references/"


def test_references_exist():
    names = {p.name for p in (SKILL_DIR / "references").glob("*.md")}
    assert {"backends.md", "job-format.md", "troubleshooting.md", "recipes.md", "json-contract.md"} <= names


# ---------- links ------------------------------------------------------------

@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_resolve(doc: Path):
    text = doc.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    for link in links:
        if re.match(r"^[a-z]+:", link) or link.startswith("#"):
            continue
        target = (doc.parent / link.split("#", 1)[0]).resolve()
        assert target.exists(), f"{doc.name}: broken link {link}"
        assert SKILL_DIR in target.parents or target == SKILL_DIR, f"{doc.name}: link leaves the skill: {link}"


def test_skill_md_links_every_reference():
    text = SKILL_MD.read_text(encoding="utf-8")
    for ref in (SKILL_DIR / "references").glob("*.md"):
        assert f"references/{ref.name}" in text, f"SKILL.md does not point to {ref.name}"


# ---------- commands and flags -----------------------------------------------

def test_invocation_parser_sees_commands():
    found = _invocations(SKILL_MD.read_text(encoding="utf-8"))
    names = {_resolve(t)[0] for t in found if _resolve(t)}
    assert {("doctor",), ("plan",), ("run",), ("wait",), ("pull",), ("cancel",), ("search",)} <= names


def test_parser_rejects_unknown_things():
    with pytest.raises(AssertionError):
        _resolve(["--json", "teleport", "x"])
    key, allowed, used = _resolve(["--json", "run", "x.py", "--detach", "--", "--epochs", "3"])
    assert key == ("run",) and used == ["--detach"] and "--detach" in allowed
    assert "--frobnicate" not in _resolve(["wait", "--frobnicate"])[1]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_command_and_flag_exists(doc: Path):
    problems = []
    for tokens in _invocations(doc.read_text(encoding="utf-8")):
        resolved = _resolve(tokens)
        if resolved is None:
            continue
        path, allowed, used = resolved
        problems += [f"gpu-rich {' '.join(path)} {flag}" for flag in used if flag not in allowed]
    assert not problems, f"{doc.name} names flags the CLI does not have: {problems}"


# ---------- money safety ------------------------------------------------------

@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_no_example_uses_paid_flags(doc: Path):
    for tokens in _invocations(doc.read_text(encoding="utf-8")):
        before_job_args = tokens[: tokens.index("--")] if "--" in tokens else tokens
        assert "--allow-paid" not in before_job_args, f"{doc.name}: example passes --allow-paid: {tokens}"
        assert "--budget" not in before_job_args, f"{doc.name}: example passes --budget: {tokens}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_allow_paid_only_appears_as_a_restriction(doc: Path):
    text = re.sub(r"^```.*?^```", "", doc.read_text(encoding="utf-8"), flags=re.M | re.S)
    guard = re.compile(r"\b(never|unless|only|not|without|needs?|refuses?)\b", re.I)
    for line in text.splitlines():
        if "--allow-paid" in line:
            assert guard.search(line), f"{doc.name}: line mentions --allow-paid without a restriction: {line}"


def test_money_rules_are_in_skill_md():
    text = SKILL_MD.read_text(encoding="utf-8")
    assert "Never pass `--allow-paid` or `--budget` unless the user said" in text
    assert "--detach" in text and "cancel" in text
