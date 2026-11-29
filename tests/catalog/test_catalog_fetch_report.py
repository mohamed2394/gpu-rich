"""fetch with a fake downloader, and the test report of a catalog run."""
from __future__ import annotations

import json

import pytest

from _catalog_helpers import build_entries, make_entry
from gpu_rich.backends.base import BackendError
from gpu_rich.catalog import api
from gpu_rich.catalog import report as rep
from gpu_rich.models import ErrorInfo, Run, RunState

NB = json.dumps({"nbformat": 4, "cells": []}).encode()
RAW = "https://raw.githubusercontent.com/example/demo-notebooks/abc/"


@pytest.fixture()
def db(tmp_path):
    variants = [
        {"label": "language", "name": "fr", "path": "fr/whisper.ipynb", "url": "https://github.com/x/fr", "raw_url": RAW + "fr/whisper.ipynb"},
        {"label": "kaggle", "name": "Kaggle", "path": "Kaggle-whisper.ipynb", "url": "https://github.com/x/k",
         "raw_url": RAW + "Kaggle-whisper.ipynb"},
    ]
    return build_entries([
        make_entry("demo/whisper", "Whisper fine-tune", variants=variants),
        make_entry("demo/plain", "Plain notebook"),
        make_entry("demo/evil", "Bad host", raw_url="https://evil.example.com/x.ipynb"),
    ], tmp_path / "c.sqlite")


class Fake:
    def __init__(self, data: bytes = NB):
        self.data, self.urls = data, []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        return self.data


def test_default_variant_is_kaggle_and_source_json_is_written(db, tmp_path):
    fake = Fake()
    path = api.fetch("demo/whisper", tmp_path / "out", downloader=fake, catalog_path=db)
    assert fake.urls == [RAW + "Kaggle-whisper.ipynb"]
    assert path == tmp_path / "out" / "demo-whisper" / "Kaggle-whisper.ipynb" and path.read_bytes() == NB
    src = json.loads((path.parent / "SOURCE.json").read_text())
    assert src["id"] == "demo/whisper" and src["variant"] == "kaggle:Kaggle" and src["licence"] == "Apache-2.0"
    assert src["raw_url"] == RAW + "Kaggle-whisper.ipynb" and len(src["sha256"]) == 64 and src["link_only"] is False


@pytest.mark.parametrize("variant,want", [("main", "whisper.ipynb"), ("fr", "fr/whisper.ipynb"), ("language", "fr/whisper.ipynb")])
def test_variant_choice(db, tmp_path, variant, want):
    fake = Fake()
    api.fetch("demo/whisper", tmp_path, variant, downloader=fake, catalog_path=db)
    assert fake.urls == [RAW + want]


def test_no_kaggle_variant_means_main(db, tmp_path):
    fake = Fake()
    api.fetch("demo/plain", tmp_path, downloader=fake, catalog_path=db)
    assert fake.urls == [RAW + "plain.ipynb"]


def test_unknown_id_or_variant_is_a_lookup_error(db, tmp_path):
    with pytest.raises(LookupError, match="Did you mean"):
        api.fetch("demo/whispr", tmp_path, downloader=Fake(), catalog_path=db)
    with pytest.raises(LookupError, match="no variant 'colab'"):
        api.fetch("demo/whisper", tmp_path, "colab", downloader=Fake(), catalog_path=db)


def test_host_allow_list(db, tmp_path):
    fake = Fake()
    with pytest.raises(BackendError, match="not one of"):
        api.fetch("demo/evil", tmp_path, downloader=fake, catalog_path=db)
    assert fake.urls == []
    with pytest.raises(BackendError, match="only https"):
        api.check_url("http://raw.githubusercontent.com/x")
    api.check_url("https://github.com/x/y")


def test_size_cap_and_non_json_notebook(db, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    with pytest.raises(BackendError, match="larger than"):
        api.fetch("demo/plain", tmp_path, downloader=Fake(b"x" * 11), catalog_path=db)
    monkeypatch.setattr(api, "MAX_BYTES", 1000)
    with pytest.raises(BackendError, match="did not return a notebook"):
        api.fetch("demo/plain", tmp_path, downloader=Fake(b"<html>404</html>"), catalog_path=db)


def test_download_refuses_bad_urls_without_network():
    with pytest.raises(BackendError):
        api.download("https://example.com/x")
    with pytest.raises(BackendError):
        api.download("http://example.com/x", allowed_hosts=None)


def _run(**over) -> Run:
    base = dict(run_id="r-123", target="/Users/someone/secret-project/demo/whisper", backend="ssh:alice-lab", gpu="T4",
                state=RunState.failed, exit_code=1, created_at="2026-11-01T10:00:00+00:00",
                updated_at="2026-11-01T10:05:00+00:00", started_at="2026-11-01T10:00:30+00:00",
                ended_at="2026-11-01T10:05:00+00:00", outputs_dir="/Users/someone/out",
                error=ErrorInfo(error_class="oom", hint="see /Users/someone/log.txt"),
                last_lines=["HF_TOKEN=hf_secret", "/home/someone/x"])
    base.update(over)
    return Run(**base)


def test_report_has_only_public_fields(tmp_path):
    r = rep.build_report(_run(), "demo/whisper", "2026-11-29T00:00:00Z")
    assert list(r) == rep.FIELDS
    assert r["backend"] == "ssh" and r["error_class"] == "oom" and r["duration_s"] == 270.0 and r["date"] == "2026-11-01"
    blob = json.dumps(r)
    for private in ("someone", "alice", "secret", "hf_", "/Users", "/home", "log.txt", "r-123"):
        assert private not in blob
    path = rep.write_report(r, "r-123", tmp_path)
    assert path == tmp_path / "r-123.json" and json.loads(path.read_text()) == r


def test_report_of_unfinished_run():
    r = rep.build_report(_run(state=RunState.running, ended_at=None, exit_code=None, error=None), "demo/whisper")
    assert r["state"] == "running" and r["duration_s"] is None and r["date"] == "2026-11-01"
