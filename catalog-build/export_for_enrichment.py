# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Catalog build, optional: export one compact JSON file per batch of families, for enrichment by other means.

    uv run --no-project --python 3.12 python -I catalog-build/export_for_enrichment.py --out WORK --dest DIR [--batch 40]

Reads WORK/catalog.jsonl and WORK/export.jsonl (written by extract.py). One record per family (its first
member): id, title, the first 1,500 characters of markdown and of code, and the heuristic tags.
Writes DIR/batch-001.json, batch-002.json, ... and DIR/index.json. The answer format for each family is
the enrichment.jsonl row that build.py reads: {family, primary_task, recipe_type, primary_model, trains, summary}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TEXT_CHARS = 1500
ANSWER_FORMAT = {
    "family": "the record id, unchanged",
    "primary_task": "one task tag, e.g. speech-recognition, object-detection, text-classification, rl",
    "recipe_type": "one of: fine-tune, train-from-scratch, rl-training, inference, evaluation, data-prep, deployment, tutorial",
    "primary_model": "the main Hugging Face model id or model name, or null",
    "trains": "true when running the file trains or fine-tunes a model",
    "summary": "one plain sentence, at most 200 characters, on what running the file does",
}


def tags(e: dict) -> dict:
    return {"source": e["source"], "kind": e["kind"], "trains": e["trains"], "tasks": e["tasks"][:6],
            "frameworks": e["frameworks"][:6], "models": e["models"][:3], "datasets": e["datasets"][:3],
            "family_size": e["family_size"]}


def family_records(work: Path) -> list[dict]:
    """One record per family, in catalog order."""
    entries = [json.loads(l) for l in open(work / "catalog.jsonl", encoding="utf-8") if l.strip()]
    texts: dict[str, dict] = {}
    for line in open(work / "export.jsonl", encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            texts[d["id"]] = d
    seen: set[str] = set()
    out = []
    for e in entries:
        fam = e["family"]
        if fam in seen:
            continue
        seen.add(fam)
        rep = e if e["id"] == fam else next((x for x in entries if x["id"] == fam), e)
        t = texts.get(rep["id"], {})
        out.append({"id": fam, "title": rep["title"], "markdown": (t.get("markdown") or "")[:TEXT_CHARS],
                    "code": (t.get("code") or "")[:TEXT_CHARS], "tags": tags(rep)})
    return out


def write_batches(records: list[dict], dest: Path, size: int = 40) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("batch-*.json"):
        old.unlink()
    paths = []
    for i in range(0, len(records), size):
        p = dest / f"batch-{i // size + 1:03d}.json"
        p.write_text(json.dumps({"answer_format": ANSWER_FORMAT, "families": records[i:i + size]},
                                ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        paths.append(p)
    (dest / "index.json").write_text(json.dumps({"families": len(records), "batch_size": size,
                                                 "batches": [p.name for p in paths]}, indent=1) + "\n")
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="work dir of extract.py")
    ap.add_argument("--dest", type=Path, required=True, help="folder for the batch files")
    ap.add_argument("--batch", type=int, default=40)
    args = ap.parse_args()
    paths = write_batches(family_records(args.out), args.dest, max(1, args.batch))
    print(f"{len(paths)} batches in {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
