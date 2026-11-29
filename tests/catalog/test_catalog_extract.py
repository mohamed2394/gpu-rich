"""catalog-build: copy rules (crawl.py) and field extraction (extract.py) on hand-written notebooks."""
from __future__ import annotations

import pytest

from _catalog_helpers import build_fixture, load_script

crawl = load_script("crawl")
extract = load_script("extract")


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return build_fixture(tmp_path_factory.mktemp("fx"))


def test_copy_rules_keep_one_entry_per_recipe(fx):
    c = fx["crawl"]["counts"]
    assert c["found"] == 7 and c["kept"] == 3
    assert c["R3_translation"] == 1 and c["R4_vendor_copy"] == 1 and c["R9_exact_dup"] == 1 and c["R6_too_small"] == 1
    assert set(fx["entries"]) == {"demo/en/whisper-finetune", "demo/en/bert-train", "demo/en/bert-inference"}


def test_copies_become_variants_of_the_kept_entry(fx):
    w = fx["entries"]["demo/en/whisper-finetune"]
    by_label = {v["label"]: v for v in w["variants"]}
    assert by_label["language"]["name"] == "fr" and by_label["language"]["path"] == "fr/whisper-finetune.ipynb"
    assert by_label["kaggle"]["path"] == "en/Kaggle-whisper-finetune.ipynb"
    assert by_label["duplicate"]["path"] == "en/copy/whisper-finetune-again.ipynb"
    assert all(v["raw_url"].startswith("https://raw.githubusercontent.com/example/demo-notebooks/") for v in w["variants"])
    assert w["kaggle_url"].endswith("/blob/main/en/Kaggle-whisper-finetune.ipynb")


def test_pip_cells_give_dependencies_and_pins(fx):
    w = fx["entries"]["demo/en/whisper-finetune"]
    assert w["dependencies"][:4] == ["transformers", "datasets", "peft", "accelerate"]
    assert w["dependency_pins"] == ["transformers==4.46.0"]


def test_hub_ids(fx):
    w = fx["entries"]["demo/en/whisper-finetune"]
    assert w["models"] == ["openai/whisper-small"]
    assert w["datasets"] == ["mozilla-foundation/common_voice_11_0"]
    inf = fx["entries"]["demo/en/bert-inference"]
    assert inf["models"] == ["distilbert/distilbert-base-uncased-finetuned-sst-2-english"]


def test_notebook_login_is_a_blocker_and_a_secret(fx):
    w = fx["entries"]["demo/en/whisper-finetune"]
    assert "notebook_login" in w["blockers"] and "HF_TOKEN" in w["needs_secrets"]
    assert w["portability"] < 1.0
    assert fx["entries"]["demo/en/bert-train"]["blockers"] == []


def test_peak_vram_in_output_is_observed(fx):
    w = fx["entries"]["demo/en/whisper-finetune"]
    assert (w["min_vram_gb"], w["vram_source"]) == (10.0, "observed")  # 9.4 GB rounded up
    assert fx["entries"]["demo/en/bert-train"]["vram_source"] == "unknown"


def test_trains_and_tasks(fx):
    e = fx["entries"]
    assert e["demo/en/whisper-finetune"]["trains"] and "speech-recognition" in e["demo/en/whisper-finetune"]["tasks"]
    assert e["demo/en/bert-train"]["trains"] and "text-classification" in e["demo/en/bert-train"]["tasks"]
    assert not e["demo/en/bert-inference"]["trains"] and "inference" in e["demo/en/bert-inference"]["tasks"]


def test_urls_are_pinned_and_ids_follow_paths(fx):
    w = fx["entries"]["demo/en/whisper-finetune"]
    assert w["url"] == "https://github.com/example/demo-notebooks/blob/main/en/whisper-finetune.ipynb"
    assert w["raw_url"] == "https://raw.githubusercontent.com/example/demo-notebooks/" + "0" * 40 + "/en/whisper-finetune.ipynb"
    assert extract.make_id("demo", "Some Dir/My_Notebook.ipynb") == "demo/some-dir/my-notebook"


@pytest.mark.parametrize("code,frameworks,want", [
    ("from sklearn.linear_model import LogisticRegression\nclf.fit(X, y)", [], False),
    ("import keras\nmodel.fit(x, y, epochs=3)", ["keras"], True),
    ("trainer.train()", ["transformers"], True),
    ("model = YOLO('yolo11n.pt')\nmodel.train(data='coco8.yaml', epochs=3)", ["ultralytics"], True),
    ("!yolo predict model=yolo11n.pt source=data/train/images", ["ultralytics"], False),
])
def test_trains_from_code(code, frameworks, want):
    assert extract.trains_from_code(code, frameworks) is want


def test_dependencies_skip_flags_and_mark_requirements_files():
    names, pins = extract.extract_dependencies("!pip install -q -U 'trl>=0.12' -r requirements.txt --no-deps bitsandbytes")
    assert names == ["trl", "requirements-file", "bitsandbytes"] and pins == ["trl>=0.12"]


def test_glob_to_re():
    r = crawl.glob_to_re("examples/**/*.ipynb")
    assert r.match("examples/a/b/c.ipynb") and r.match("examples/c.ipynb") and not r.match("other/c.ipynb")
