# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Catalog build, optional: per-family enrichment with the Anthropic Messages API.

    ANTHROPIC_API_KEY=... uv run --no-project --python 3.12 python -I catalog-build/enrich.py --out WORK [--limit N]

Reads WORK/catalog.jsonl and WORK/export.jsonl (extract.py). Sends one small request per family (its first
member: title, first 1,500 characters of markdown and of code, heuristic tags) and asks for strict JSON
{primary_task, recipe_type, primary_model, trains, summary} through a JSON schema.

Cache: one file per answer in --cache, keyed by family id + sha256 of the request content. A run that stops
part-way loses nothing: the next run sends only the families with no cached answer. Changed content gives a
new key, so it is asked again. At the end, every cached answer for a current family goes to --output
(default catalog-build/enrichment.jsonl), which build.py merges; enrichment wins over heuristics.

With no ANTHROPIC_API_KEY it writes --output from the cache only, or exits 2 with a message when the
cache has nothing. Stdlib only (urllib). Model: a small cheap one (--model).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_for_enrichment import family_records  # noqa: E402

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
MODEL = "claude-haiku-5-5"
MAX_TOKENS = 1024
RECIPE_TYPES = ["fine-tune", "train-from-scratch", "rl-training", "inference", "evaluation", "data-prep",
                "deployment", "tutorial"]
SCHEMA = {
    "type": "object",
    "properties": {
        "primary_task": {"type": "string"},
        "recipe_type": {"type": "string", "enum": RECIPE_TYPES},
        "primary_model": {"type": ["string", "null"]},
        "trains": {"type": "boolean"},
        "summary": {"type": "string"},
    },
    "required": ["primary_task", "recipe_type", "primary_model", "trains", "summary"],
    "additionalProperties": False,
}
SYSTEM = (
    "You label machine-learning notebooks and scripts for a search index. You see the title, the start of "
    "the prose, the start of the code and tags guessed by heuristics; the tags can be wrong. "
    "primary_task: one lower-case task tag with hyphens (for example speech-recognition, object-detection, "
    "text-classification, image-generation, language-modeling, rl, embeddings, rag). "
    "recipe_type: what running the file mainly does. primary_model: the main model id or name, else null. "
    "trains: true only when running the file trains or fine-tunes model weights. "
    "summary: one plain sentence, at most 200 characters, that says what running the file does. "
    "Answer from the given text only."
)

# transport(url, headers, body bytes, timeout) -> (status, response bytes)
Transport = Callable[[str, dict, bytes, float], tuple[int, bytes]]


class EnrichError(Exception):
    pass


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def content_key(rec: dict) -> str:
    blob = json.dumps({"title": rec["title"], "markdown": rec["markdown"], "code": rec["code"], "tags": rec["tags"]},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_path(cache: Path, family: str, key: str) -> Path:
    return cache / f"{hashlib.sha1(family.encode()).hexdigest()[:16]}-{key[:16]}.json"


def build_request(rec: dict, model: str = MODEL) -> dict:
    user = json.dumps({"title": rec["title"], "tags": rec["tags"], "markdown": rec["markdown"], "code": rec["code"]},
                      ensure_ascii=False)
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": f"Label this file.\n\n{user}"}],
    }


def parse_response(status: int, raw: bytes) -> dict:
    """The validated answer. EnrichError on HTTP errors, refusals, truncation or a bad shape."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise EnrichError(f"HTTP {status}: response is not JSON") from exc
    if status != 200:
        err = data.get("error", {}) if isinstance(data, dict) else {}
        raise EnrichError(f"HTTP {status}: {err.get('type', 'error')}: {err.get('message', '')}"[:300])
    stop = data.get("stop_reason")
    if stop == "refusal":
        raise EnrichError("the model declined this request")
    if stop == "max_tokens":
        raise EnrichError("the answer was cut at max_tokens")
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    try:
        ans = json.loads(text)
    except ValueError as exc:
        raise EnrichError("the answer is not JSON") from exc
    return validate(ans)


def validate(ans: object) -> dict:
    if not isinstance(ans, dict):
        raise EnrichError("the answer is not an object")
    missing = [k for k in SCHEMA["required"] if k not in ans]
    if missing:
        raise EnrichError(f"the answer has no {', '.join(missing)}")
    if not isinstance(ans["trains"], bool):
        raise EnrichError("trains is not a boolean")
    if ans["recipe_type"] not in RECIPE_TYPES:
        raise EnrichError(f"recipe_type '{ans['recipe_type']}' is not allowed")
    task = str(ans["primary_task"]).strip().lower().replace(" ", "-").replace("_", "-")[:40]
    model = ans["primary_model"]
    model = str(model).strip()[:120] if model not in (None, "", "null") else None
    return {"primary_task": task or None, "recipe_type": ans["recipe_type"], "primary_model": model,
            "trains": ans["trains"], "summary": " ".join(str(ans["summary"]).split())[:300]}


def enrich_one(rec: dict, api_key: str, transport: Transport, model: str = MODEL, timeout: float = 60.0,
               retries: int = 3) -> dict:
    headers = {"x-api-key": api_key, "anthropic-version": API_VERSION, "content-type": "application/json"}
    body = json.dumps(build_request(rec, model)).encode("utf-8")
    for attempt in range(retries + 1):
        try:
            status, raw = transport(API_URL, headers, body, timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == retries:
                raise EnrichError(f"network error: {exc}") from exc
            time.sleep(2 ** attempt)
            continue
        if status in (429, 500, 502, 503, 504, 529) and attempt < retries:
            time.sleep(2 ** attempt * 2)
            continue
        return parse_response(status, raw)
    raise EnrichError("no answer")


def run(records: list[dict], cache: Path, output: Path, *, api_key: str | None, transport: Transport | None = None,
        limit: int | None = None, model: str = MODEL, log=print) -> dict:
    """Ask for every family without a cached answer (at most `limit`), then write `output` from the cache."""
    cache.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not cache_path(cache, r["id"], content_key(r)).is_file()]
    stats = {"families": len(records), "cached_before": len(records) - len(todo), "asked": 0, "failed": 0}
    if api_key:
        transport = transport or urllib_transport
        for rec in todo[:limit] if limit is not None else todo:
            key = content_key(rec)
            try:
                ans = enrich_one(rec, api_key, transport, model)
            except EnrichError as exc:
                stats["failed"] += 1
                log(f"  {rec['id']}: {exc}")
                continue
            stats["asked"] += 1
            tmp = cache_path(cache, rec["id"], key).with_suffix(".tmp")
            tmp.write_text(json.dumps({"family": rec["id"], "key": key, "model": model, **ans}, ensure_ascii=False))
            tmp.replace(cache_path(cache, rec["id"], key))
    rows = []
    for rec in records:
        p = cache_path(cache, rec["id"], content_key(rec))
        if p.is_file():
            d = json.loads(p.read_text())
            rows.append({k: d.get(k) for k in ("family", "primary_task", "recipe_type", "primary_model", "trains", "summary")})
    if rows or output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    stats["written"] = len(rows)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="work dir of extract.py")
    ap.add_argument("--cache", type=Path, default=HERE / "_work" / "enrich-cache")
    ap.add_argument("--output", type=Path, default=HERE / "enrichment.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="ask for at most N families in this run")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    api_key = os.environ.get("ANTHROPIC_API_KEY") or None
    records = family_records(args.out)
    if not api_key:
        has_cache = args.cache.is_dir() and any(args.cache.glob("*.json"))
        if not has_cache:
            print("ANTHROPIC_API_KEY is not set, and the cache is empty: nothing to do.\n"
                  "Set ANTHROPIC_API_KEY to enrich, or skip this step: build.py works without enrichment.jsonl.",
                  file=sys.stderr)
            return 2
        print("ANTHROPIC_API_KEY is not set: writing enrichment.jsonl from the cache only.", file=sys.stderr)
    stats = run(records, args.cache, args.output, api_key=api_key, limit=args.limit, model=args.model)
    print(json.dumps(stats))
    return 1 if stats["failed"] and not stats["asked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
