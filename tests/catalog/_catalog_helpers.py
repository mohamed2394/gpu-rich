"""Shared helpers for the catalog tests: load the build scripts by path and make a tiny fixture catalog
from hand-written notebooks, through the real crawl -> extract -> build steps (no network, no git)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "catalog-build"


def load_script(name: str):
    """Import catalog-build/<name>.py as a module (the scripts are not a package)."""
    mod_name = f"catalog_build_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    if str(BUILD_DIR) not in sys.path:  # enrich.py imports its sibling export_for_enrichment
        sys.path.insert(0, str(BUILD_DIR))
    spec = importlib.util.spec_from_file_location(mod_name, BUILD_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in catalog-build/
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str, out: str | None = None) -> dict:
    outputs = [{"output_type": "stream", "name": "stdout", "text": out}] if out else []
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": outputs, "source": text}


def notebook(*cells: dict, gpu: str | None = None) -> str:
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"] = {"gpuType": gpu}
    return json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": list(cells)})


WHISPER = notebook(
    md("# Fine-tune Whisper for speech recognition\n\nThis notebook fine-tunes Whisper small on Common Voice Hindi "
       "so that it transcribes your language better."),
    code("!pip install -q transformers==4.46.0 datasets peft accelerate"),
    code("from huggingface_hub import notebook_login\nnotebook_login()"),
    code("from datasets import load_dataset\nds = load_dataset('mozilla-foundation/common_voice_11_0', 'hi')"),
    code("from transformers import WhisperForConditionalGeneration, Seq2SeqTrainer\n"
         "model = WhisperForConditionalGeneration.from_pretrained('openai/whisper-small')"),
    code("trainer = Seq2SeqTrainer(model=model, train_dataset=ds['train'])\ntrainer.train()",
         out="Peak reserved memory = 9.4 GB.\n"),
)
WHISPER_FR = WHISPER.replace("This notebook fine-tunes", "Ce notebook affine")
WHISPER_KAGGLE = WHISPER.replace("Fine-tune Whisper", "Kaggle: Fine-tune Whisper")
BERT_TRAIN = notebook(
    md("# Text classification with BERT\n\nFine-tune BERT on IMDB reviews for sentiment classification."),
    code("!pip install transformers datasets evaluate"),
    code("from datasets import load_dataset\nimdb = load_dataset('stanfordnlp/imdb')"),
    code("from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments\n"
         "model = AutoModelForSequenceClassification.from_pretrained('google-bert/bert-base-uncased', num_labels=2)\n"
         "args = TrainingArguments(output_dir='out', fp16=True)"),
    code("trainer = Trainer(model=model, args=args, train_dataset=imdb['train'])\ntrainer.train()"),
)
BERT_INFER = notebook(
    md("# Text classification inference with a BERT pipeline\n\nClassify review sentiment with a ready model."),
    code("!pip install transformers"),
    code("from transformers import pipeline\nclf = pipeline('text-classification', "
         "model='distilbert/distilbert-base-uncased-finetuned-sst-2-english')"),
    code("print(clf(['great film', 'boring film']))"),
)
TINY = notebook(md("# Tiny"), code("print(1)"))

SOURCE_CFG = {
    "repo": "example/demo-notebooks", "id_prefix": "demo", "licence": "Apache-2.0", "include": ["**/*.ipynb"],
    "exclude": [], "sparse": [], "link_only": False, "api_only": "keep",
    "copies": {"translations": True, "vendor_prefixes": True},
}


def write_repo(root: Path) -> Path:
    """root/demo/... : a fixture source repo."""
    repo = root / "demo"
    files = {
        "en/whisper-finetune.ipynb": WHISPER,
        "fr/whisper-finetune.ipynb": WHISPER_FR,            # R3 translation -> variant "language"
        "en/Kaggle-whisper-finetune.ipynb": WHISPER_KAGGLE,  # R4 vendor copy -> variant "kaggle"
        "en/copy/whisper-finetune-again.ipynb": WHISPER,     # R9 exact duplicate of the first file
        "en/bert-train.ipynb": BERT_TRAIN,
        "en/bert-inference.ipynb": BERT_INFER,
        "en/tiny.ipynb": TINY,                               # R6 too small
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return repo


def build_fixture(tmp: Path) -> dict:
    """Run crawl_repo, extract_one, assign_families and build on the fixture repo. Returns paths and stats."""
    crawl, extract, build = load_script("crawl"), load_script("extract"), load_script("build")
    src = tmp / "src"
    repo = write_repo(src)
    recs, stats = crawl.crawl_repo(repo, SOURCE_CFG)
    entries, texts, shingles = [], {}, {}
    for r in recs:
        r.update({"source": "demo", "repo": SOURCE_CFG["repo"], "id_prefix": "demo", "licence": "Apache-2.0",
                  "link_only": False, "branch": "main", "commit": "0" * 40, "repo_head_date": "2026-11-01"})
        entry, prose, sh, _export = extract.extract_one(r, src, SOURCE_CFG)
        entry["last_commit"], entry["last_commit_source"] = "2026-11-01", "repo_head"
        entries.append(entry)
        texts[entry["id"]] = prose
        shingles[entry["id"]] = sh
    extract.assign_families(entries, shingles)
    crawl_stats = {"demo": {**stats, "repo": SOURCE_CFG["repo"], "licence": "Apache-2.0", "link_only": False,
                            "branch": "main", "head_commit": "0" * 40, "head_date": "2026-11-01", "note": None}}
    db = tmp / "catalog.sqlite"
    bstats = build.build(entries, texts, db, crawl_stats=crawl_stats)
    return {"db": db, "entries": {e["id"]: e for e in entries}, "crawl": stats, "build": bstats, "src": src}


def make_entry(eid: str, title: str, **over) -> dict:
    """A complete extract.py-style entry dict with neutral defaults."""
    path = eid.split("/", 1)[1] + ".ipynb"
    e = {
        "id": eid, "title": title, "title_source": "h1", "summary": over.pop("summary", title),
        "source": "demo", "source_repo": "example/demo-notebooks", "path": path,
        "url": f"https://github.com/example/demo-notebooks/blob/main/{path}",
        "raw_url": f"https://raw.githubusercontent.com/example/demo-notebooks/abc/{path}",
        "colab_url": None, "kaggle_url": None, "colab_badge": False, "licence": "Apache-2.0", "link_only": False,
        "kind": "notebook", "tasks": [], "frameworks": ["transformers"], "models": [], "datasets": [], "dependencies": [],
        "dependency_pins": [], "requires_python": None, "trains": False, "needs_gpu": True, "min_vram_gb": None,
        "vram_source": "unknown", "vram_basis": "", "gpu_hints": [], "portability": 1.0, "blockers": [],
        "portability_reasons": [], "needs_secrets": [], "headless_ok": True, "api_only": False, "last_commit": "2026-11-01",
        "last_commit_source": "repo_head", "repo_head_date": "2026-11-01", "n_code_cells": 5, "size_bytes": 1000,
        "code_sha1": "sha-" + eid, "headings": [], "family": eid, "family_size": 1, "variants": [], "tested": [],
    }
    e.update(over)
    return e


def build_entries(entries: list[dict], db: Path, *, texts: dict | None = None, enrichment: dict | None = None,
                  aliases: list | None = None) -> Path:
    load_script("build").build(entries, texts or {}, db, crawl_stats={"demo": {
        "repo": "example/demo-notebooks", "licence": "Apache-2.0", "link_only": False, "counts": {"found": len(entries)},
        "branch": "main", "head_commit": "abc", "head_date": "2026-11-01", "note": None}},
        enrichment=enrichment, aliases=aliases)
    return db
