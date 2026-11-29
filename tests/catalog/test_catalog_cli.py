"""The catalog commands through the real CLI, in human and --json modes. No network."""
from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from _catalog_helpers import build_fixture
from gpu_rich import store
from gpu_rich.catalog import api
from gpu_rich.cli import app
from gpu_rich.models import Run, RunState

runner = CliRunner()


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return build_fixture(tmp_path_factory.mktemp("cli"))


@pytest.fixture(autouse=True)
def env(fx, tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_RICH_CATALOG", str(fx["db"]))
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def cli(*args, code=0, json_mode=True):
    res = runner.invoke(app, (["--json", "--quiet"] if json_mode else []) + list(args))
    assert res.exit_code == code, f"exit {res.exit_code}, wanted {code}\n{res.output}"
    if json_mode:
        return json.loads(res.stdout) if res.stdout.strip() else None
    return res.stdout


def test_search_json_and_human():
    d = cli("search", "fine-tune", "whisper")
    assert d["query"] == "fine-tune whisper" and d["count"] >= 1
    top = d["results"][0]
    assert top["id"] == "demo/en/whisper-finetune" and top["min_vram_gb"] == 10.0 and "score" in top
    assert d["filters"]["trains_first"] is True and d["catalog_built_at"]
    from gpu_rich.catalog.commands import COMPACT_FIELDS
    assert set(top) == set(COMPACT_FIELDS) and len(top["summary"]) <= 200 and len(top["models"]) <= 3
    full = cli("search", "fine-tune", "whisper", "--full")["results"][0]
    assert {"dependencies", "variants", "also_in_family", "vram_basis"} <= set(full) and full["id"] == top["id"]
    human = cli("search", "fine-tune", "whisper", json_mode=False)
    assert "1. demo/en/whisper-finetune" in human and "VRAM 10 GB (observed)" in human and "gpu-rich show ID" in human


def test_search_filters_and_no_match():
    d = cli("search", "text", "classification", "--max-vram", "8", "--task", "text-classification")
    assert {r["id"] for r in d["results"]} == {"demo/en/bert-train", "demo/en/bert-inference"}
    assert all(r["vram_fit"] == "unknown" for r in d["results"])
    assert cli("search", "zzqxv")["count"] == 0
    assert "No match for 'zzqxv'" in cli("search", "zzqxv", json_mode=False)
    cli("search", "x", "--kind", "colab", code=2)


def test_show_json_and_human():
    d = cli("show", "whisper-finetune")
    assert d["id"] == "demo/en/whisper-finetune" and d["run_command"] == "gpu-rich run demo/en/whisper-finetune"
    assert "score" not in d and d["needs_secrets"] == ["HF_TOKEN"]
    human = cli("show", "demo/en/whisper-finetune", json_mode=False)
    assert "Fine-tune Whisper for speech recognition" in human and "--secret HF_TOKEN" in human and "variants" in human


def test_show_unknown_id_suggests():
    res = runner.invoke(app, ["--json", "show", "demo/en/whisper-finetun3"])
    assert res.exit_code == 2
    err = json.loads(res.stdout)["error"]
    assert err["kind"] == "usage" and "demo/en/whisper-finetune" in err["message"]


def test_fetch_uses_upstream_url(monkeypatch):
    urls = []
    monkeypatch.setattr(api, "download", lambda url, **kw: urls.append(url) or b'{"cells": []}')
    d = cli("fetch", "demo/en/bert-train", "-o", "recipes")
    assert urls == [fx_raw("en/bert-train.ipynb")]
    assert d["path"].endswith("recipes/demo-en-bert-train/bert-train.ipynb")
    assert json.loads(open(d["source_json"]).read())["id"] == "demo/en/bert-train"


def fx_raw(path: str) -> str:
    return "https://raw.githubusercontent.com/example/demo-notebooks/" + "0" * 40 + "/" + path


def test_report_for_a_catalog_run(tmp_path):
    store.save(Run(run_id="run-1", target="demo/en/bert-train", backend="kaggle", gpu="T4", state=RunState.succeeded,
                   exit_code=0, created_at="2026-11-01T10:00:00+00:00", updated_at="2026-11-01T10:10:00+00:00",
                   started_at="2026-11-01T10:00:00+00:00", ended_at="2026-11-01T10:10:00+00:00"))
    d = cli("report", "run-1")
    assert d["report"]["entry_id"] == "demo/en/bert-train" and d["report"]["state"] == "succeeded"
    assert d["report"]["duration_s"] == 600.0
    assert json.loads((tmp_path / "gpu-rich-reports" / "run-1.json").read_text()) == d["report"]
    store.save(Run(run_id="run-2", target="train.py", backend="local", created_at="2026-11-01T10:00:00+00:00",
                   updated_at="2026-11-01T10:00:00+00:00"))
    cli("report", "run-2", code=2)


def test_catalog_info():
    d = cli("catalog", "info")
    assert d["entries"] == 3 and d["packaged"] is False and d["schema_version"] == "1"
    assert d["sources"][0]["key"] == "demo" and d["sources"][0]["entries"] == 3
    assert "3 in 3 families" in cli("catalog", "info", json_mode=False)


def test_catalog_update(fx, tmp_path, monkeypatch):
    cli("catalog", "update", code=2)  # no URL configured
    monkeypatch.setattr(api, "download", lambda url, **kw: b"not a database")
    cli("catalog", "update", "--url", "https://example.com/c.sqlite", code=5)
    monkeypatch.setattr(api, "download", lambda url, **kw: fx["db"].read_bytes())
    d = cli("catalog", "update", "--url", "https://example.com/c.sqlite")
    home_file = tmp_path / "home" / "catalog" / "catalog.sqlite"
    assert d["entries"] == 3 and d["path"] == str(home_file) and home_file.is_file()
    monkeypatch.delenv("GPU_RICH_CATALOG")
    assert cli("catalog", "info")["path"] == str(home_file)  # newer than the packaged file


def test_catalog_error_is_clear(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_RICH_CATALOG", str(tmp_path / "missing.sqlite"))
    res = runner.invoke(app, ["--json", "search", "x"])
    assert res.exit_code == 5 and "Catalog file not found" in json.loads(res.stdout)["error"]["message"]
