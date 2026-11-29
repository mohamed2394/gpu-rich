# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Catalog build, step 5: search quality, latency and field coverage of a built catalog.

Run from the project root, after crawl.py, extract.py and build.py:

    uv run --no-project --python 3.12 python -I catalog-build/evaluate.py --out WORK/out [--db FILE] [-v]

Queries: catalog-build/queries.json. Three sets, judged separately:
    dev           the 12 phase 0 queries (the spike tuned its ranking on them)
    heldout       the 8 phase 0 held-out queries (never used for tuning)
    heldout_new   10 queries written before the bigger index was built; never used for tuning
Labels: catalog-build/judgments.json {"fits": {query: {entry id: true|false}}}. Labels from the spike are
reused where the id is unchanged. A top-5 id without a label is reported as `unjudged` and counts as
not fitting until somebody labels it, so the numbers can only go up after labelling.
Fit rule (fixed in phase 0): see queries.json `fit_rule`.

The search is the runtime's own (src/gpu_rich/catalog/index.py, imported from the source tree, stdlib only).
Writes OUT/evaluation.json and catalog-build/evaluation.json (the summary, kept in git).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from gpu_rich.catalog import index as I  # noqa: E402

LATENCY_EXTRA = [
    "qwen grpo reinforcement learning", "segment anything inference", "controlnet", "summarization t5", "translation",
    "named entity recognition", "question answering squad", "depth estimation", "image captioning blip", "time series forecasting",
    "llava fine tune", "mistral conversational", "phi 4", "gguf export ollama", "tool calling", "donut receipts", "table detection",
    "audio classification", "video classification", "semantic segmentation segformer", "protein language model", "smolagents rag",
    "sdxl lora", "textual inversion", "inpainting", "onnx quantization", "sagemaker deploy", "knowledge distillation",
]


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def judge(cat: I.Catalog, queries: list[str], fits: dict) -> dict:
    rows = []
    for q in queries:
        res = cat.search(q, limit=5)
        labels = fits.get(q, {})
        ids = [e.id for e in res]
        rows.append({
            "query": q, "top5": [{"id": e.id, "title": e.title, "trains": e.trains, "tasks": e.tasks[:5], "models": e.models[:2],
                                  "label": labels.get(e.id)} for e in res],
            "fit_count": sum(bool(labels.get(i)) for i in ids),
            "rank1_ok": bool(ids and labels.get(ids[0])),
            "unjudged": [i for i in ids if i not in labels],
        })
    n = len(rows)
    return {
        "precision_at_5_pct": pct(sum(r["fit_count"] for r in rows), 5 * n),
        "rank1_ok": f"{sum(r['rank1_ok'] for r in rows)}/{n}",
        "queries_with_0_fit": [r["query"] for r in rows if r["fit_count"] == 0],
        "unjudged_total": sum(len(r["unjudged"]) for r in rows),
        "rows": rows,
    }


def latency(cat: I.Catalog, queries: list[str]) -> dict:
    qs = (queries + LATENCY_EXTRA)[:50]
    for q in qs[:5]:
        cat.search(q)
    ms = []
    for q in qs:
        t = time.perf_counter()
        cat.search(q)
        ms.append((time.perf_counter() - t) * 1000)
    ms.sort()
    return {"n_queries": len(qs), "median_ms": round(statistics.median(ms), 2), "p95_ms": round(ms[int(0.95 * len(ms)) - 1], 2),
            "max_ms": round(max(ms), 2), "note": "in-process, warm file, ranking included; CLI start-up is extra"}


def coverage(entries: list[dict]) -> dict:
    n = len(entries)
    return {
        "n": n,
        "summary_pct": pct(sum(bool(e["summary"]) for e in entries), n),
        "task_pct": pct(sum(bool([t for t in e["tasks"] if t != "inference"]) for e in entries), n),
        "framework_pct": pct(sum(bool(e["frameworks"]) for e in entries), n),
        "model_id_pct": pct(sum(bool(e["models"]) for e in entries), n),
        "dataset_id_pct": pct(sum(bool(e["datasets"]) for e in entries), n),
        "dependencies_pct": pct(sum(bool(e["dependencies"]) for e in entries), n),
        "vram_known_pct": pct(sum(e["min_vram_gb"] is not None for e in entries), n),
        "vram_source": dict(Counter(e["vram_source"] for e in entries)),
        "trains_pct": pct(sum(e["trains"] for e in entries), n),
        "needs_gpu_pct": pct(sum(e["needs_gpu"] for e in entries), n),
        "blockers_any_pct": pct(sum(bool(e["blockers"]) for e in entries), n),
        "secrets_any_pct": pct(sum(bool(e["needs_secrets"]) for e in entries), n),
        "kaggle_url_pct": pct(sum(bool(e["kaggle_url"]) for e in entries), n),
        "colab_url_pct": pct(sum(bool(e["colab_url"]) for e in entries), n),
        "last_commit_per_file_pct": pct(sum(e.get("last_commit_source") == "file" for e in entries), n),
        "with_variants_pct": pct(sum(bool(e["variants"]) for e in entries), n),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "_work" / "out")
    ap.add_argument("--db", type=Path, default=None, help="default: OUT/catalog.sqlite")
    ap.add_argument("-v", action="store_true", help="print the top 5 of every query")
    args = ap.parse_args()

    cat = I.Catalog(args.db or args.out / "catalog.sqlite")
    queries = json.loads((HERE / "queries.json").read_text())
    fits = json.loads((HERE / "judgments.json").read_text()).get("fits", {})
    sets = {k: judge(cat, queries[k], fits) for k in ("dev", "heldout", "heldout_new")}
    lat = latency(cat, queries["dev"] + queries["heldout"] + queries["heldout_new"])

    entries = [json.loads(l) for l in open(args.out / "catalog.jsonl", encoding="utf-8")]
    crawl = json.loads((args.out / "crawl_stats.json").read_text())
    per_source = {k: {"repo": v["repo"], "licence": v["licence"], "licence_detected": v.get("licence_detected"),
                      "files_found": v["counts"]["found"], "after_copy_rules": v["counts"]["kept"],
                      "entries": sum(e["source"] == k for e in entries),
                      "families": len({e["family"] for e in entries if e["source"] == k}),
                      "copies_by_rule": {r: c for r, c in sorted(v["counts"].items()) if r.startswith("R")}}
                  for k, v in crawl.items() if not k.startswith("_")}
    db_path = Path(cat.path)
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "catalog_built_at": cat.meta.get("built_at"),
        "sqlite_bytes": db_path.stat().st_size,
        "entries": len(entries), "families": len({e["family"] for e in entries}),
        "files_found": sum(v["files_found"] for v in per_source.values()),
        "per_source": per_source,
        "field_coverage": coverage(entries),
        "evaluation": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in sets.items()},
        "phase0_spike_numbers": {"dev": {"precision_at_5_pct": 56.7, "rank1_ok": "9/12"},
                                 "heldout": {"precision_at_5_pct": 52.5, "rank1_ok": "5/8"}},
        "latency": lat,
    }
    (args.out / "evaluation.json").write_text(json.dumps({**summary, "rows": {k: v["rows"] for k, v in sets.items()}},
                                                         indent=2, ensure_ascii=False))
    (HERE / "evaluation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    for k, v in sets.items():
        print(f"== {k}: precision@5 {v['precision_at_5_pct']}%  rank1 {v['rank1_ok']}  unjudged {v['unjudged_total']}")
        for r in v["rows"]:
            print(f"  {r['fit_count']}/5 {'R1' if r['rank1_ok'] else '--'}  {r['query']}")
            if args.v:
                for d in r["top5"]:
                    mark = "?" if d["label"] is None else ("Y" if d["label"] else "n")
                    print(f"       [{mark}] {d['id']} | {d['title'][:60]} | {'T' if d['trains'] else 'I'} | "
                          f"{','.join(d['tasks'][:5])} | {','.join(d['models'][:1])}")
    print(f"latency median {lat['median_ms']} ms, p95 {lat['p95_ms']} ms, max {lat['max_ms']} ms")
    print(f"entries {summary['entries']}, families {summary['families']}, sqlite {summary['sqlite_bytes']} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
