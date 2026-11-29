# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Catalog build, step 1: clone the source repos and list the files that can become entries.

Run from the project root (-I = isolated mode: the clones are untrusted data):

    uv run --no-project --python 3.12 python -I catalog-build/crawl.py --src WORK/src --out WORK/out [--sync] [--only KEY]

`--sync` clones a missing repo (blobless, sparse) and fetches an existing one. Without it the clones are
used as they are. Nothing in a clone is executed or imported: files are listed, .ipynb files are parsed
as JSON, .py files are read as text.

Output
    OUT/candidates.jsonl   one line per file that stays in the catalog, with its copies as `variants`
    OUT/crawl_stats.json   counts per repo and per rule

Rules, in this order (first match wins). The copy rules are switched on per repo in sources.toml.
    R1 checkpoint       `.ipynb_checkpoints` folder or `-checkpoint.ipynb`
    R2 excluded         matches an `exclude` glob (templates, generated folders, tests)
    R3 translation      a path segment is a language folder (xx or xx-YY) with a sibling folder `en`
    R4 vendor_copy      `<Prefix>-<Name>.ipynb` next to `<Name>.ipynb` (unsloth: Kaggle-, AMD-, Intel-, ...),
                        or a file in a `variant_dirs` folder that also exists in the parent folder
    R5 unreadable       not a notebook JSON / not text
    R6 too_small        notebook with fewer than 2 code cells; script that is short or is a helper module
    R7 framework_copy   `tensorflow/X` or `X` next to `pytorch/X`; `X_tf`, `X_flax`, `X_jax` next to `X`
    R8 script_notebook  `X.py` and `X.ipynb` in one folder: one is the entry, the other a variant
    R9 exact_dup        same hash of the normalised code as an earlier kept file of the same repo
Copies are not thrown away: they stay on the base entry as `variants` ({label, name, path}), because the
Kaggle copy is often the file gpu-rich wants to run. Labels: kaggle, colab, framework, language, vendor,
script, duplicate.
Near-duplicates (same code, other model id) are not dropped here. extract.py groups them into families.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANG_RE = re.compile(r"^[a-z]{2}(-[A-Za-z]{2,4})?$")
LICENCE_FILES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE", "LICENCE.md", "COPYING", "COPYING.LESSER")
SPARSE_ALWAYS = ["/LICENSE*", "/LICENCE*", "/COPYING*"]
SCRIPT_SKIP_NAMES = {"__init__.py", "conftest.py", "setup.py", "utils.py", "util.py", "datautils.py", "preprocess.py"}
PEP723_RE = re.compile(r"^# /// script\s*$", re.M)
MAIN_GUARD_RE = re.compile(r"^if\s+__name__\s*==\s*[\"']__main__[\"']\s*:", re.M)


# --------------------------------------------------------------------------- sources


def load_sources(path: Path | None = None) -> dict[str, dict]:
    with open(path or HERE / "sources.toml", "rb") as f:
        data = tomllib.load(f)
    for key, cfg in data.items():
        for need in ("repo", "id_prefix", "licence", "include"):
            if need not in cfg:
                raise SystemExit(f"sources.toml: [{key}] has no `{need}`")
        cfg.setdefault("exclude", [])
        cfg.setdefault("sparse", [])
        cfg.setdefault("copies", {})
        cfg.setdefault("link_only", False)
        cfg.setdefault("api_only", "keep")
    return data


def glob_to_re(glob: str) -> re.Pattern:
    """`**/` = any number of folders, `**` = anything, `*` = anything inside one path segment."""
    out, i = "", 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out, i = out + r"(?:.*/)?", i + 3
        elif glob.startswith("**", i):
            out, i = out + r".*", i + 2
        elif glob[i] == "*":
            out, i = out + r"[^/]*", i + 1
        elif glob[i] == "?":
            out, i = out + r"[^/]", i + 1
        else:
            out, i = out + re.escape(glob[i]), i + 1
    return re.compile(out + r"\Z")


def _git(args: list[str], cwd: Path | None = None, timeout: int = 900) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    cmd = ["git"] + (["-C", str(cwd)] if cwd else []) + args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True, env=env).stdout


def sync(src_root: Path, key: str, cfg: dict) -> None:
    """Clone (blobless, no hooks, sparse) or update one source. Network: github.com only."""
    repo_dir = src_root / key
    url = f"https://github.com/{cfg['repo']}.git"
    if not (repo_dir / ".git").exists():
        src_root.mkdir(parents=True, exist_ok=True)
        cmd = ["clone", "--quiet", "--filter=blob:none", "--no-checkout", "--single-branch"]
        if cfg.get("depth1"):
            cmd += ["--depth", "1"]
        _git(cmd + [url, str(repo_dir)])
    else:
        shallow = _git(["rev-parse", "--is-shallow-repository"], repo_dir).strip() == "true"
        _git(["fetch", "--quiet"] + (["--depth", "1"] if shallow else []) + ["origin"], repo_dir)
    if cfg["sparse"]:
        _git(["sparse-checkout", "set", "--no-cone"] + cfg["sparse"] + SPARSE_ALWAYS, repo_dir)
    branch = _git(["symbolic-ref", "--short", "refs/remotes/origin/HEAD"], repo_dir).strip().split("/", 1)[1]
    _git(["checkout", "--quiet", "--force", "-B", branch, f"origin/{branch}"], repo_dir)


def detect_licence(repo_dir: Path) -> str:
    """SPDX id from the licence file text (keyword match, no network). `none` = no licence file."""
    for name in LICENCE_FILES:
        f = repo_dir / name
        if f.is_file():
            head = re.sub(r"\s+", " ", f.read_text(encoding="utf-8", errors="replace")[:1500].lower())
            if "apache license" in head and "version 2.0" in head:
                return "Apache-2.0"
            if "gnu lesser general public license" in head and "version 3" in head:
                return "LGPL-3.0"
            if "gnu affero general public license" in head:
                return "AGPL-3.0"
            if "gnu general public license" in head and "version 3" in head:
                return "GPL-3.0"
            if "mit license" in head or "permission is hereby granted, free of charge" in head:
                return "MIT"
            if "bsd 3-clause" in head or "redistribution and use in source and binary forms" in head:
                return "BSD-3-Clause"
            return "NOASSERTION"
    return "none"


def git_info(repo_dir: Path) -> dict:
    info = {"branch": "main", "head_commit": None, "head_date": None, "shallow": True}
    head = repo_dir / ".git" / "HEAD"
    if head.is_file():
        m = re.match(r"ref: refs/heads/(.+)", head.read_text().strip())
        if m:
            info["branch"] = m.group(1)
    try:
        out = _git(["log", "-1", "--format=%H %cI"], repo_dir, timeout=30).split()
        info["head_commit"], info["head_date"] = out[0], out[1]
        info["shallow"] = _git(["rev-parse", "--is-shallow-repository"], repo_dir, timeout=30).strip() == "true"
    except Exception:  # noqa: BLE001 - a clone without git metadata still crawls
        pass
    return info


# --------------------------------------------------------------------------- file content


def notebook_code_cells(nb: dict) -> list[str]:
    cells = nb.get("cells")
    if cells is None and nb.get("worksheets"):  # nbformat 3
        cells = nb["worksheets"][0].get("cells", [])
    out = []
    for c in cells or []:
        if not isinstance(c, dict) or c.get("cell_type") != "code":
            continue
        src = c.get("source", c.get("input", ""))
        if isinstance(src, list):
            src = "".join(str(s) for s in src)
        if isinstance(src, str) and src.strip():
            out.append(src)
    return out


def code_sha1(chunks: list[str]) -> str:
    h = hashlib.sha1()
    for src in chunks:
        for line in src.splitlines():
            line = line.strip()
            if line:
                h.update(line.encode("utf-8", "replace"))
                h.update(b"\n")
    return h.hexdigest()


TOP_SKIP_RE = re.compile(r"^(import |from |def |class |async def |@|#|\"\"\"|'''|[)\]}]|$)")


def script_facts(text: str) -> dict:
    """Is a .py file something a user runs, or a helper module? Text checks only."""
    lines = text.splitlines()
    code_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]
    top_calls = sum(1 for l in lines if l[:1] not in (" ", "\t") and "(" in l and not TOP_SKIP_RE.match(l))
    return {
        "n_code_lines": len(code_lines),
        "main_guard": bool(MAIN_GUARD_RE.search(text)),
        "pep723": bool(PEP723_RE.search(text)),
        "top_level_calls": top_calls,
    }


def script_is_entry(name: str, facts: dict) -> bool:
    if name in SCRIPT_SKIP_NAMES or facts["n_code_lines"] < 25:
        return False
    return facts["main_guard"] or facts["pep723"] or facts["top_level_calls"] >= 5


# --------------------------------------------------------------------------- crawl


def crawl_repo(repo_dir: Path, cfg: dict) -> tuple[list[dict], dict]:
    stats: Counter = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    variants: dict[str, list[dict]] = defaultdict(list)
    copies = cfg["copies"]

    def skip(rule: str, rel: str) -> None:
        stats[rule] += 1
        if len(examples[rule]) < 5:
            examples[rule].append(rel)

    include = [glob_to_re(g) for g in cfg["include"]]
    exclude = [glob_to_re(g) for g in cfg["exclude"]]
    found: list[str] = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d != ".git"]
        for f in files:
            if f.endswith((".ipynb", ".py")):
                rel = os.path.relpath(os.path.join(root, f), repo_dir).replace(os.sep, "/")
                if any(r.match(rel) for r in include):
                    found.append(rel)
    found.sort()
    stats["found"] = len(found)
    stats["found_ipynb"] = sum(f.endswith(".ipynb") for f in found)
    stats["found_py"] = sum(f.endswith(".py") for f in found)

    # ---- path rules R1-R4
    stage: list[str] = []
    for rel in found:
        parts = rel.split("/")
        if ".ipynb_checkpoints" in parts or rel.endswith("-checkpoint.ipynb"):
            skip("R1_checkpoint", rel)
        elif any(r.match(rel) for r in exclude):
            skip("R2_excluded", rel)
        else:
            stage.append(rel)
    stage_set = set(stage)

    if copies.get("translations"):
        kept = []
        for rel in stage:
            parts = rel.split("/")
            hit = None
            for i, seg in enumerate(parts[:-1]):
                if seg != "en" and LANG_RE.match(seg) and repo_dir.joinpath(*parts[:i], "en").is_dir():
                    hit = i
                    break
            if hit is None:
                kept.append(rel)
                continue
            base = "/".join(parts[:hit] + ["en"] + parts[hit + 1:])
            if base in stage_set:
                variants[base].append({"label": "language", "name": parts[hit], "path": rel})
            skip("R3_translation", rel)
        stage, stage_set = kept, set(kept)

    by_dir: dict[str, set[str]] = defaultdict(set)
    for rel in stage:
        by_dir[os.path.dirname(rel)].add(os.path.basename(rel))
    variant_dirs: dict[str, str] = copies.get("variant_dirs") or {}
    kept = []
    for rel in stage:
        d, name = os.path.dirname(rel), os.path.basename(rel)
        base_rel = label = vname = None
        if copies.get("vendor_prefixes"):
            base = None
            for other in by_dir[d]:
                if other != name and name.endswith("-" + other) and (base is None or len(other) > len(base)):
                    base = other  # longest base name wins
            if base:
                vname = name[: -len(base) - 1]
                label = "kaggle" if vname.lower() == "kaggle" else "vendor"
                base_rel = f"{d}/{base}" if d else base
        if base_rel is None and d in variant_dirs:
            cand = f"{os.path.dirname(d)}/{name}" if os.path.dirname(d) else name
            if cand in stage_set:
                base_rel, label, vname = cand, variant_dirs[d], os.path.basename(d)
        if base_rel:
            variants[base_rel].append({"label": label, "name": vname, "path": rel})
            skip("R4_vendor_copy", rel)
        else:
            kept.append(rel)
    stage = kept

    # ---- content rules R5-R6
    parsed: dict[str, dict] = {}
    for rel in stage:
        p = repo_dir / rel
        try:
            raw = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            skip("R5_unreadable", rel)
            continue
        if rel.endswith(".ipynb"):
            try:
                nb = json.loads(raw)
                if not isinstance(nb, dict):
                    raise ValueError("not an object")
            except Exception:  # noqa: BLE001
                skip("R5_unreadable", rel)
                continue
            cells = notebook_code_cells(nb)
            if len(cells) < 2:
                skip("R6_too_small", rel)
                continue
            parsed[rel] = {"kind": "notebook", "size_bytes": len(raw.encode("utf-8", "replace")), "n_code_cells": len(cells),
                           "code_sha1": code_sha1(cells)}
        else:
            facts = script_facts(raw)
            if not script_is_entry(os.path.basename(rel), facts):
                skip("R6_too_small", rel)
                continue
            parsed[rel] = {"kind": "script", "size_bytes": len(raw.encode("utf-8", "replace")), "n_code_cells": 0,
                           "code_sha1": code_sha1([raw]), **facts}

    # ---- R7 framework copies
    suffixes = copies.get("framework_suffixes") or []
    suffix_re = re.compile(r"^(?P<base>.+?)[-_](?P<fw>" + "|".join(map(re.escape, suffixes)) + r")$") if suffixes else None
    kept = []
    for rel in sorted(parsed):
        parts = rel.split("/")
        name = parts[-1]
        stem, ext = os.path.splitext(name)
        base_rel = fw = None
        if copies.get("framework_dirs"):
            if len(parts) >= 2 and parts[-2] in ("tensorflow", "flax", "jax"):
                cand = "/".join(parts[:-2] + ["pytorch", name])
                if cand in parsed:
                    base_rel, fw = cand, parts[-2]
            if base_rel is None:
                cand = "/".join(parts[:-1] + ["pytorch", name])
                if cand in parsed:
                    base_rel, fw = cand, "mixed"
        if base_rel is None and suffix_re:
            m = suffix_re.match(stem)
            if m:
                cand = "/".join(parts[:-1] + [m.group("base") + ext])
                if cand in parsed:
                    base_rel, fw = cand, m.group("fw")
        if base_rel:
            variants[base_rel].append({"label": "framework", "name": fw, "path": rel})
            skip("R7_framework_copy", rel)
        else:
            kept.append(rel)

    # ---- R8 script + notebook with the same name
    mode = copies.get("script_notebook")
    if mode in ("script", "notebook"):
        kept_set = set(kept)
        out = []
        for rel in kept:
            stem, ext = os.path.splitext(rel)
            twin = stem + (".py" if ext == ".ipynb" else ".ipynb")
            is_variant = twin in kept_set and ((mode == "script" and ext == ".ipynb") or (mode == "notebook" and ext == ".py"))
            if is_variant:
                variants[twin].append({"label": "colab" if ext == ".ipynb" else "script", "name": ext.lstrip("."), "path": rel})
                skip("R8_script_notebook", rel)
            else:
                out.append(rel)
        kept = out

    # ---- R9 exact duplicates
    by_hash: dict[str, list[str]] = defaultdict(list)
    for rel in kept:
        by_hash[parsed[rel]["code_sha1"]].append(rel)
    final: list[str] = []
    for rels in by_hash.values():
        rels.sort(key=lambda r: (len(r), r))
        final.append(rels[0])
        for dup in rels[1:]:
            variants[rels[0]].append({"label": "duplicate", "name": None, "path": dup})
            variants[rels[0]].extend(variants.pop(dup, []))
            skip("R9_exact_dup", dup)
    final.sort()

    stats["kept"] = len(final)
    stats["kept_notebook"] = sum(parsed[r]["kind"] == "notebook" for r in final)
    stats["kept_script"] = stats["kept"] - stats["kept_notebook"]
    recs = [{"path": rel, **parsed[rel], "variants": variants.get(rel, [])} for rel in final]
    return recs, {"counts": dict(stats), "skipped_examples": dict(examples)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=HERE / "_work" / "src", help="folder with one clone per source")
    ap.add_argument("--out", type=Path, default=HERE / "_work" / "out")
    ap.add_argument("--sources", type=Path, default=HERE / "sources.toml")
    ap.add_argument("--sync", action="store_true", help="clone missing repos and fetch the others (network: github.com)")
    ap.add_argument("--only", action="append", default=None, help="source key; repeatable")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = load_sources(args.sources)

    t0 = time.perf_counter()
    all_stats: dict[str, dict] = {}
    n_total = 0
    with open(args.out / "candidates.jsonl", "w", encoding="utf-8") as fh:
        for key, cfg in sources.items():
            if args.only and key not in args.only:
                continue
            repo_dir = args.src / key
            if args.sync:
                try:
                    sync(args.src, key, cfg)
                except subprocess.CalledProcessError as exc:
                    print(f"sync failed for {key}: {exc.stderr.strip()[:300]}", file=sys.stderr)
            if not repo_dir.is_dir():
                print(f"missing clone: {repo_dir} (run with --sync)", file=sys.stderr)
                continue
            t1 = time.perf_counter()
            recs, stats = crawl_repo(repo_dir, cfg)
            gi = git_info(repo_dir)
            detected = detect_licence(repo_dir)
            if detected != cfg["licence"]:
                print(f"licence check: {cfg['repo']} sources.toml says {cfg['licence']}, the licence file looks like {detected}",
                      file=sys.stderr)
            for r in recs:
                r.update({"source": key, "repo": cfg["repo"], "id_prefix": cfg["id_prefix"], "licence": cfg["licence"],
                          "link_only": bool(cfg["link_only"]), "branch": gi["branch"], "commit": gi["head_commit"],
                          "repo_head_date": gi["head_date"]})
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats.update({"repo": cfg["repo"], "licence": cfg["licence"], "licence_detected": detected,
                          "link_only": bool(cfg["link_only"]), "note": cfg.get("note"), **gi,
                          "seconds": round(time.perf_counter() - t1, 2)})
            all_stats[key] = stats
            n_total += len(recs)
            c = stats["counts"]
            print(f"{cfg['repo']:40s} found {c['found']:5d}  kept {c['kept']:5d}  "
                  + "  ".join(f"{k}={v}" for k, v in sorted(c.items()) if k.startswith("R")))
    all_stats["_total"] = {"kept": n_total, "seconds": round(time.perf_counter() - t0, 2)}
    (args.out / "crawl_stats.json").write_text(json.dumps(all_stats, indent=2))
    print(f"total kept {n_total} in {all_stats['_total']['seconds']}s -> {args.out / 'candidates.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
