"""User configuration: $GPU_RICH_HOME/config.toml. Every key is optional.

    [defaults]
    backends = ["kaggle", "colab", "modal"]   # router preference order
    budget_usd = 0.0                           # most a single run may cost; 0 = free backends only
    queue_timeout_s = 300

    [ssh.hosts.lab]                            # used as backend "ssh:lab"
    host = "gpu.lab.example.edu"               # anything `ssh` accepts, also an alias from ~/.ssh/config
    user = "me"                                # optional
    port = 22                                  # optional
    python = "python3"                         # optional, remote interpreter
    workdir = "~/.gpu-rich"                    # optional, remote folder for runs
    gpu = "RTX 3090"                           # optional, shown in offers
    vram_gb = 24                               # optional
"""
from __future__ import annotations

import tomllib
from typing import Any

from . import store


def load() -> dict[str, Any]:
    path = store.home() / "config.toml"
    if not path.is_file():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def defaults() -> dict[str, Any]:
    return dict(load().get("defaults") or {})


def ssh_hosts() -> dict[str, dict[str, Any]]:
    return dict((load().get("ssh") or {}).get("hosts") or {})
