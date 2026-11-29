"""Turn a failed run into a class and a hint an agent can act on."""
from __future__ import annotations

import re

from .models import ErrorInfo, RunState

_RULES: list[tuple[str, str, str]] = [
    (
        r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|out of memory",
        "out_of_memory",
        "The GPU ran out of memory. Lower the batch size, shorten the sequence length, load the model in 4-bit, "
        "or use gradient accumulation.",
    ),
    (
        r"ModuleNotFoundError: No module named ['\"]([\w.]+)['\"]",
        "missing_dependency",
        "A Python package is missing: {0}. Add it to `dependencies` in the script header, or to a `%pip install` cell.",
    ),
    (
        r"Found an incompatible version of ([\w.-]+)\. Found version ([\w.]+), but only versions above ([\w.]+) "
        r"are supported",
        "missing_dependency",
        "The platform image has {0} {1}, which is too old. Add `{0}>={2}` to `dependencies` in the script header.",
    ),
    (
        r"OSError: ([\w.+-]+\.so[\w.]*): cannot open shared object file",
        "missing_dependency",
        "A native library is missing on the platform image: {0}. The packages the job installs do not match the "
        "image. Pin the package that needs it to the version already on the image, or install the pip package "
        "that ships this library.",
    ),
    (
        r"ImportError: cannot import name|No matching distribution found|ResolutionImpossible|"
        r"Could not find a version that satisfies",
        "missing_dependency",
        "A dependency could not be installed or imported. Check package names and pin versions that work together.",
    ),
    (
        r"401 Client Error|GatedRepoError|Access to model .* is restricted|Invalid user token|"
        r"huggingface-cli login|notebook_login",
        "missing_secret",
        "The job needs a token (for example HF_TOKEN) or access to a gated model. Use a public model, or pass the "
        "secret when the backend supports it.",
    ),
    (
        r"No space left on device",
        "disk_full",
        "The remote disk is full. Write fewer checkpoints or clean the cache during the run.",
    ),
    (
        r"FileNotFoundError: \[Errno 2\] No such file or directory: ['\"]([^'\"]+)['\"]",
        "missing_file",
        "The job could not find {0}. Ship local files with `--include`, or download the data inside the job.",
    ),
]


def classify(lines: list[str], state: RunState, exit_code: int | None = None) -> ErrorInfo | None:
    """Return an ErrorInfo for a run that did not succeed, else None."""
    if state == RunState.succeeded or not state.finished:
        return None
    if state == RunState.cancelled:
        return ErrorInfo(error_class="cancelled", hint="The run was cancelled.")
    text = "\n".join(lines[-200:])
    for pattern, cls, hint in _RULES:
        m = re.search(pattern, text)
        if m:
            return ErrorInfo(error_class=cls, hint=hint.format(*m.groups()) if m.groups() else hint)
    if state == RunState.timed_out or exit_code == 124:
        return ErrorInfo(
            error_class="timeout",
            hint="The job reached its time limit. Raise `--hours`, or train for fewer steps.",
        )
    if exit_code == 97:
        return ErrorInfo(
            error_class="missing_dependency",
            hint="Installing the dependencies failed. Read the last log lines for the package that failed.",
        )
    if exit_code in (98, None):
        return ErrorInfo(
            error_class="platform",
            hint="The platform or the bootstrap failed before the job finished. Read the log, then run it again.",
        )
    return ErrorInfo(
        error_class="job_failed",
        hint=f"The job exited with code {exit_code}. Read the last log lines for the traceback.",
    )
