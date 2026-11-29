# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Catalog build, step 3: catalog.jsonl -> catalog.sqlite (metadata table + one FTS5 index).

Run from the project root:

    uv run --no-project --python 3.12 python -I catalog-build/build.py --out WORK/out \
        [--db src/gpu_rich/catalog/data/catalog.sqlite] [--enrichment catalog-build/enrichment.jsonl] \
        [--previous OLD.sqlite]

Reads  OUT/catalog.jsonl, OUT/fts_text.jsonl (extract.py), OUT/crawl_stats.json (crawl.py),
       catalog-build/enrichment.jsonl when present (enrich.py; one row per family, it wins over heuristics),
       OLD.sqlite with --previous (ids of renamed files stay valid as aliases).
Writes the SQLite file. The runtime reads it with gpu_rich.catalog.index.

Index decisions (from the phase 0 spike)
- Tokenizer `porter unicode61 remove_diacritics 2`: porter folds tune/tuning/tuned, unicode61 splits
  `unsloth/gemma-3-4b-it-bnb-4bit` into useful tokens.
- The FTS table is contentless (content=''): prose is searchable but not stored, so the file holds
  links and metadata only and stays small. There is no text sidecar.
- Columns: title, name (file and folder words), tasks, models, frameworks, datasets, headings, summary,
  body, aliases (split model names and task synonyms, see alias_tokens). Weights live in the runtime.
- `entries.data` is the entry as zlib-compressed JSON: it keeps the file under the 8 MB commit budget.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA_VERSION = "1"
FTS_COLUMNS = ["title", "name", "tasks", "models", "frameworks", "datasets", "headings", "summary", "body", "aliases"]
# Fields kept in the stored JSON of an entry. Others (headings, title_source, ...) feed the index only.
STORED = [
    "id", "title", "summary", "source", "source_repo", "path", "url", "raw_url", "colab_url", "kaggle_url", "licence",
    "link_only", "kind", "tasks", "frameworks", "models", "datasets", "dependencies", "dependency_pins", "requires_python",
    "trains", "needs_gpu", "min_vram_gb", "vram_source", "vram_basis", "gpu_hints", "portability", "blockers",
    "needs_secrets", "headless_ok", "last_commit", "n_code_cells", "family", "family_size", "variants", "tested",
    "recipe_type", "primary_task", "primary_model", "enriched",
]

SCHEMA = """
CREATE TABLE entries (
    rowid INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL, kind TEXT NOT NULL, trains INTEGER NOT NULL,
    min_vram_gb REAL, vram_source TEXT, portability REAL NOT NULL,
    family TEXT NOT NULL, family_size INTEGER NOT NULL, code_sha1 TEXT,
    data BLOB NOT NULL  -- zlib-compressed JSON of the STORED fields
);
CREATE INDEX entries_family ON entries(family);
CREATE TABLE entry_tasks (entry_rowid INTEGER NOT NULL, task TEXT NOT NULL);
CREATE INDEX entry_tasks_task ON entry_tasks(task);
CREATE TABLE entry_frameworks (entry_rowid INTEGER NOT NULL, framework TEXT NOT NULL);
CREATE INDEX entry_frameworks_fw ON entry_frameworks(framework);
CREATE TABLE id_aliases (alias TEXT PRIMARY KEY, id TEXT NOT NULL);
CREATE TABLE sources (key TEXT PRIMARY KEY, repo TEXT, licence TEXT, link_only INTEGER, entries INTEGER,
                      files_found INTEGER, branch TEXT, commit_sha TEXT, head_date TEXT, note TEXT);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def check_fts5() -> None:
    try:
        sqlite3.connect(":memory:").execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    except sqlite3.OperationalError as exc:
        sys.exit(f"This Python's sqlite3 ({sqlite3.sqlite_version}) has no FTS5: {exc}")


def name_words(path: str) -> str:
    stem = re.sub(r"\.(ipynb|py)$", "", path)
    return re.sub(r"[/_\-().]+", " ", stem)


SPLIT_ALNUM_RE = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# task tag -> extra words a student may type
TASK_ALIASES = {
    "fine-tuning": "finetune finetuning fine tune train training",
    "lora": "qlora peft adapter parameter efficient",
    "text-to-speech": "tts voice speech synthesis",
    "speech-recognition": "asr speech to text transcription stt",
    "vision-language": "vlm vision language model multimodal image text",
    "embeddings": "sentence embeddings sentence transformers similarity retrieval",
    "text-to-image": "diffusion image generation",
    "object-detection": "detector bounding boxes detection",
    "document-question-answering": "docvqa document qa",
    "document-ai": "document understanding",
    "tokenizer-training": "train tokenizer from scratch bpe wordpiece",
    "text-generation": "llm language model chat",
    "text-classification": "sentiment sequence classification",
    "quantization": "4bit 8bit quantized",
    "language-modeling": "pretraining from scratch",
}
HINT_ALIASES = {"load_in_4bit": "4bit 4 bit qlora quantized", "load_in_8bit": "8bit 8 bit quantized", "bitsandbytes": "bnb quantized"}


def alias_tokens(e: dict) -> str:
    """Extra index-time tokens.
    1. Split glued model names: `Llama3.1` -> `llama 3 1`, `LayoutLMv3` -> `layout lm v 3` plus `layoutlm`.
    2. Task and GPU-hint synonyms, so `tts` finds text-to-speech and `4bit` finds load_in_4bit."""
    out: list[str] = []
    raw = " ".join([e["title"], name_words(e["path"])] + [m.split("/")[-1] for m in e["models"]])
    for word in re.findall(r"[A-Za-z0-9]+", raw):
        if re.search(r"[A-Za-z]", word) and re.search(r"\d", word):
            out.append(SPLIT_ALNUM_RE.sub(" ", word))
            head = re.match(r"[A-Za-z]{3,}", word)
            if head:
                out.append(re.sub(r"v$", "", head.group(0)) if len(head.group(0)) > 4 else head.group(0))
        if CAMEL_RE.search(word):
            out.append(CAMEL_RE.sub(" ", word))
    for t in e["tasks"]:
        if t in TASK_ALIASES:
            out.append(TASK_ALIASES[t])
    for h in e["gpu_hints"]:
        if h in HINT_ALIASES:
            out.append(HINT_ALIASES[h])
    if e.get("trains") and (e["datasets"] or "local_data_files" in e.get("portability_reasons", [])):
        out.append("custom dataset own data")
    for k in ("recipe_type", "primary_task"):
        if e.get(k):
            out.append(str(e[k]).replace("-", " ").replace("_", " "))
    return " ".join(dict.fromkeys(" ".join(out).lower().split()))


def load_enrichment(path: Path | None) -> dict[str, dict]:
    """family id -> enrichment row. Later rows win. Bad lines are skipped with a warning."""
    rows: dict[str, dict] = {}
    if not path or not path.is_file():
        return rows
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            rows[str(d["family"])] = d
        except (ValueError, KeyError, TypeError):
            print(f"enrichment line {n} skipped", file=sys.stderr)
    return rows


def apply_enrichment(e: dict, row: dict | None) -> dict:
    """Enrichment wins over heuristics for the fields it has."""
    e.setdefault("recipe_type", None)
    e.setdefault("primary_task", None)
    e.setdefault("primary_model", None)
    e["enriched"] = bool(row)
    if not row:
        return e
    if row.get("primary_task"):
        e["primary_task"] = row["primary_task"]
        e["tasks"] = [row["primary_task"]] + [t for t in e["tasks"] if t != row["primary_task"]]
    if row.get("recipe_type"):
        e["recipe_type"] = row["recipe_type"]
    if row.get("primary_model"):
        e["primary_model"] = row["primary_model"]
        e["models"] = [row["primary_model"]] + [m for m in e["models"] if m != row["primary_model"]]
    if isinstance(row.get("trains"), bool):
        e["trains"] = row["trains"]
        if e["trains"] and "fine-tuning" not in e["tasks"]:
            e["tasks"].append("fine-tuning")
    if row.get("summary"):
        e["summary"] = str(row["summary"])[:300]
    return e


def previous_aliases(prev: Path | None, entries: list[dict]) -> list[tuple[str, str]]:
    """Old id -> new id for files that moved: same code hash, id no longer present."""
    if not prev or not prev.is_file():
        return []
    db = sqlite3.connect(f"file:{prev}?mode=ro", uri=True)
    try:
        old = db.execute("SELECT id, code_sha1 FROM entries").fetchall()
        old_alias = db.execute("SELECT alias, id FROM id_aliases").fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        db.close()
    new_ids = {e["id"] for e in entries}
    by_hash = {e.get("code_sha1"): e["id"] for e in entries if e.get("code_sha1")}
    out: dict[str, str] = {}
    for oid, h in old:
        if oid not in new_ids and h in by_hash:
            out[oid] = by_hash[h]
    old_to_new = dict(out)
    for alias, oid in old_alias:  # keep older aliases alive when their target still exists or moved
        target = oid if oid in new_ids else old_to_new.get(oid)
        if target and alias not in new_ids:
            out.setdefault(alias, target)
    return sorted(out.items())


def build(entries: list[dict], texts: dict[str, str], db_path: Path, *, crawl_stats: dict | None = None,
          enrichment: dict[str, dict] | None = None, aliases: list[tuple[str, str]] | None = None) -> dict:
    check_fts5()
    enrichment = enrichment or {}
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)
    db.execute(f"CREATE VIRTUAL TABLE fts USING fts5({', '.join(FTS_COLUMNS)}, content='', "
               "tokenize='porter unicode61 remove_diacritics 2')")
    j = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))  # noqa: E731
    n_enriched = 0
    for rowid, e in enumerate(entries, start=1):
        apply_enrichment(e, enrichment.get(e["family"]))
        n_enriched += e["enriched"]
        data = {k: e.get(k) for k in STORED}
        db.execute("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   (rowid, e["id"], e["source"], e["kind"], int(e["trains"]), e["min_vram_gb"], e["vram_source"],
                    e["portability"], e["family"], e["family_size"], e.get("code_sha1"), zlib.compress(j(data).encode(), 9)))
        db.executemany("INSERT INTO entry_tasks VALUES (?,?)", [(rowid, t) for t in dict.fromkeys(e["tasks"])])
        db.executemany("INSERT INTO entry_frameworks VALUES (?,?)", [(rowid, f) for f in dict.fromkeys(e["frameworks"])])
        db.execute(
            f"INSERT INTO fts(rowid, {', '.join(FTS_COLUMNS)}) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (rowid, e["title"], name_words(e["path"]), " ".join(e["tasks"]), " ".join(e["models"]),
             " ".join(e["frameworks"]), " ".join(e["datasets"]), " . ".join(e.get("headings", [])), e["summary"],
             texts.get(e["id"], ""), alias_tokens(e)),
        )
    db.executemany("INSERT OR IGNORE INTO id_aliases VALUES (?,?)", aliases or [])
    per_source: dict[str, int] = {}
    for e in entries:
        per_source[e["source"]] = per_source.get(e["source"], 0) + 1
    for key, st in (crawl_stats or {}).items():
        if key.startswith("_"):
            continue
        db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (key, st.get("repo"), st.get("licence"), int(bool(st.get("link_only"))), per_source.get(key, 0),
                    st.get("counts", {}).get("found"), st.get("branch"), st.get("head_commit"), st.get("head_date"),
                    st.get("note")))
    built_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    db.executemany("INSERT INTO meta VALUES (?,?)", [
        ("schema_version", SCHEMA_VERSION), ("entries", str(len(entries))), ("built_at", built_at),
        ("families", str(len({e["family"] for e in entries}))), ("enriched_entries", str(n_enriched)),
        ("fts_columns", ",".join(FTS_COLUMNS)),
    ])
    db.commit()
    db.execute("INSERT INTO fts(fts) VALUES ('optimize')")
    db.commit()
    db.execute("VACUUM")
    db.close()
    tmp.replace(db_path)
    return {"entries": len(entries), "enriched": n_enriched, "aliases": len(aliases or []), "built_at": built_at,
            "sqlite_bytes": db_path.stat().st_size, "sqlite_version": sqlite3.sqlite_version}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "_work" / "out", help="work folder of crawl.py and extract.py")
    ap.add_argument("--db", type=Path, default=None, help="default: OUT/catalog.sqlite")
    ap.add_argument("--enrichment", type=Path, default=HERE / "enrichment.jsonl")
    ap.add_argument("--previous", type=Path, default=None, help="last published catalog.sqlite, for id aliases")
    args = ap.parse_args()

    t0 = time.perf_counter()
    entries = [json.loads(l) for l in open(args.out / "catalog.jsonl", encoding="utf-8")]
    texts = {}
    for l in open(args.out / "fts_text.jsonl", encoding="utf-8"):
        d = json.loads(l)
        texts[d["id"]] = d["text"]
    crawl_stats_path = args.out / "crawl_stats.json"
    crawl_stats = json.loads(crawl_stats_path.read_text()) if crawl_stats_path.is_file() else {}
    db_path = args.db or args.out / "catalog.sqlite"
    stats = build(entries, texts, db_path, crawl_stats=crawl_stats, enrichment=load_enrichment(args.enrichment),
                  aliases=previous_aliases(args.previous, entries))
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    stats["db"] = str(db_path)
    (args.out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
