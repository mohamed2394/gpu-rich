"""One place for output rules, so every command behaves the same for people and for agents.

  * With --json, stdout carries exactly one JSON document. Progress goes to stderr.
  * Without --json, stdout carries the human view.
  * Exit codes: 0 ok · 1 run failed · 2 wrong usage · 3 sign-in problem · 4 quota empty · 5 platform error.
"""
from __future__ import annotations

import json
import sys
from typing import Any, NoReturn

import typer

EXIT_OK, EXIT_RUN_FAILED, EXIT_USAGE, EXIT_AUTH, EXIT_QUOTA, EXIT_PLATFORM = 0, 1, 2, 3, 4, 5
_KIND_TO_EXIT = {"usage": EXIT_USAGE, "auth": EXIT_AUTH, "quota": EXIT_QUOTA, "platform": EXIT_PLATFORM}


class _State:
    json: bool = False
    quiet: bool = False


state = _State()


def info(message: str) -> None:
    """Progress for a person. Goes to stderr so it never mixes with JSON."""
    if not state.quiet:
        print(message, file=sys.stderr, flush=True)


def line(message: str = "") -> None:
    """One line of the human view. Silent with --json."""
    if not state.json:
        print(message, flush=True)


def emit(data: Any, human: str | None = None) -> None:
    """Print the result of a command: JSON with --json, else the human text."""
    if state.json:
        print(json.dumps(data, indent=2, default=str), flush=True)
    elif human is not None:
        print(human, flush=True)


def fail(message: str, *, kind: str = "usage", fix: str | None = None, code: int | None = None) -> NoReturn:
    exit_code = code if code is not None else _KIND_TO_EXIT.get(kind, EXIT_PLATFORM)
    if state.json:
        # `error_class` and `hint` mirror the shape of a run's `error`, so one reader handles both.
        print(json.dumps({"error": {"error_class": kind, "hint": fix or message, "kind": kind, "message": message,
                                    "fix": fix}}, indent=2), flush=True)
    else:
        print(f"Error: {message}" + (f"\nFix: {fix}" if fix else ""), file=sys.stderr, flush=True)
    raise typer.Exit(exit_code)
