"""Build a JobSpec from a file plus command-line flags.

Scripts carry their needs in a PEP 723 header (the block `uv run` reads):

    # /// script
    # requires-python = ">=3.11"
    # dependencies = ["transformers", "datasets"]
    #
    # [tool.gpu-rich]
    # gpu = "T4"
    # max_hours = 2
    # outputs = ["outputs"]
    # ///

Notebooks can carry the same keys in notebook metadata under "gpu-rich".
Precedence: flags, then file metadata, then defaults.
"""
from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

from .models import JobSpec

_PEP723 = re.compile(r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$")
_TOOL_KEYS = {"gpu", "min_vram_gb", "max_hours", "outputs", "include", "secrets", "env"}


class JobSpecError(ValueError):
    pass


def read_script_metadata(text: str) -> dict[str, Any]:
    """Return the parsed `script` block of a PEP 723 header, or {}."""
    blocks = [m for m in _PEP723.finditer(text) if m.group("type") == "script"]
    if not blocks:
        return {}
    if len(blocks) > 1:
        raise JobSpecError("The file has more than one `# /// script` block.")
    content = "".join(
        line[2:] if line.startswith("# ") else line[1:] for line in blocks[0].group("content").splitlines(keepends=True)
    )
    try:
        return tomllib.loads(content)
    except tomllib.TOMLDecodeError as e:
        raise JobSpecError(f"The `# /// script` block is not valid TOML: {e}") from e


def _file_metadata(source: Path) -> tuple[str, dict[str, Any]]:
    suffix = source.suffix.lower()
    if suffix == ".py":
        return "script", read_script_metadata(source.read_text(encoding="utf-8", errors="replace"))
    if suffix == ".ipynb":
        try:
            nb = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise JobSpecError(f"{source.name} is not a valid notebook: {e}") from e
        own = (nb.get("metadata") or {}).get("gpu-rich") or {}
        meta: dict[str, Any] = {"tool": {"gpu-rich": {k: v for k, v in own.items() if k in _TOOL_KEYS}}}
        if "dependencies" in own:
            meta["dependencies"] = own["dependencies"]
        return "notebook", meta
    raise JobSpecError(f"Unsupported file type '{source.suffix}'. Give a .py script or a .ipynb notebook.")


def build_spec(
    source: Path,
    *,
    args: list[str] | None = None,
    gpu: str | None = None,
    hours: float | None = None,
    outputs: list[str] | None = None,
    include: list[str] | None = None,
    env: dict[str, str] | None = None,
    secrets: list[str] | None = None,
    dependencies: list[str] | None = None,
) -> JobSpec:
    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise JobSpecError(f"File not found: {source}")
    kind, meta = _file_metadata(source)
    tool = (meta.get("tool") or {}).get("gpu-rich") or {}
    unknown = set(tool) - _TOOL_KEYS
    if unknown:
        raise JobSpecError(f"Unknown keys in [tool.gpu-rich]: {', '.join(sorted(unknown))}")

    def pick(flag, key, default):
        return flag if flag not in (None, [], {}) else tool.get(key, default)

    max_hours = float(pick(hours, "max_hours", 1.0))
    if max_hours <= 0:
        raise JobSpecError("max_hours must be greater than 0.")
    merged_env = {**{str(k): str(v) for k, v in (tool.get("env") or {}).items()}, **(env or {})}
    return JobSpec(
        source=source,
        kind=kind,
        args=list(args or []),
        dependencies=list(dependencies or meta.get("dependencies") or []),
        requires_python=meta.get("requires-python"),
        gpu=pick(gpu, "gpu", None),
        min_vram_gb=tool.get("min_vram_gb"),
        max_hours=max_hours,
        outputs=list(pick(outputs, "outputs", ["outputs"])),
        include=list(pick(include, "include", [])),
        env=merged_env,
        secrets=list(pick(secrets, "secrets", [])),
    )
