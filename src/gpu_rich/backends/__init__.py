"""Backend registry. Adapters are imported lazily so a missing SDK breaks only its own backend.

Names: kaggle, colab, modal, hf, brev, vast, local, and ssh:<host> for a host from the config file.
"""
from __future__ import annotations

from .base import Backend, BackendError

# Default preference order for the router: free and reliable first.
_NAMES = ("kaggle", "colab", "modal", "hf", "brev", "vast", "local")

_CLASSES = {
    "kaggle": ("kaggle", "KaggleBackend"),
    "colab": ("colab", "ColabBackend"),
    "modal": ("modal", "ModalBackend"),
    "hf": ("hf_jobs", "HFJobsBackend"),
    "brev": ("brev", "BrevBackend"),
    "vast": ("vast", "VastBackend"),
    "local": ("local", "LocalBackend"),
}


def names() -> tuple[str, ...]:
    """Built-in backends plus one `ssh:<host>` per configured SSH host."""
    from .. import config

    return _NAMES + tuple(f"ssh:{h}" for h in config.ssh_hosts())


def get(name: str) -> Backend:
    import importlib

    if name.startswith("ssh:"):
        from .ssh import SSHBackend

        return SSHBackend(name.split(":", 1)[1])
    if name not in _CLASSES:
        raise BackendError(f"Unknown backend '{name}'. Known backends: {', '.join(names())}.", kind="usage")
    module, cls = _CLASSES[name]
    try:
        return getattr(importlib.import_module(f"{__name__}.{module}"), cls)()
    except ModuleNotFoundError as e:
        if e.name and e.name.startswith(__name__):
            raise BackendError(f"The '{name}' backend is not available in this version.", kind="usage") from e
        raise
