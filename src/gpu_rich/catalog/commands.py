"""Catalog commands: search, show, fetch, report, and the `catalog` group (info, update)."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Annotated, Optional

import typer

from ..output import emit, fail, info

catalog_app = typer.Typer(no_args_is_help=True, help="About the recipe catalog: info, update.")


def _cat():
    from . import index

    try:
        return index.open_catalog()
    except index.CatalogError as e:
        fail(str(e), kind="platform", fix="Run `gpu-rich catalog update`, or reinstall gpu-rich.")


def _vram(e) -> str:
    if e.min_vram_gb is None:
        return "VRAM ?"
    if e.min_vram_gb == 0:
        return "no GPU"
    return f"VRAM {e.min_vram_gb:g} GB ({e.vram_source})"


def _search_line(i: int, e) -> str:
    fam = f"  (+{e.family_size - 1} similar)" if e.family_size > 1 else ""
    flags = ["trains" if e.trains else "inference", e.kind]
    vram = _vram(e) + ("?" if e.vram_fit == "unknown" and e.min_vram_gb is not None else "")
    blockers = f"  blockers: {', '.join(e.blockers)}" if e.blockers else ""
    return (f"{i}. {e.id}{fam}\n   {e.title[:100]}\n"
            f"   {' · '.join(flags)} · {', '.join(e.tasks[:4]) or '-'} · {vram} · portability {e.portability:.2f} · "
            f"{e.licence}{' (link only)' if e.link_only else ''}{blockers}")


COMPACT_FIELDS = ("id", "title", "summary", "kind", "trains", "tasks", "frameworks", "models", "min_vram_gb", "vram_source",
                  "portability", "blockers", "needs_secrets", "licence", "url", "kaggle_url", "score")


def _compact(e) -> dict:
    """The search fields an agent needs to choose an entry. `gpu-rich show ID` (or search --full) has the rest."""
    d = {k: getattr(e, k) for k in COMPACT_FIELDS}
    if len(d["summary"]) > 200:
        d["summary"] = d["summary"][:199].rstrip() + "…"
    d["models"] = d["models"][:3]
    if e.vram_fit is not None:
        d["vram_fit"] = e.vram_fit
    return d


def search(
    query: Annotated[list[str], typer.Argument(help="Words to search for, e.g. fine-tune whisper.")],
    task: Annotated[Optional[str], typer.Option("--task", help="Exact task tag, e.g. speech-recognition.")] = None,
    framework: Annotated[Optional[str], typer.Option("--framework", help="e.g. unsloth, transformers, keras.")] = None,
    max_vram: Annotated[Optional[float], typer.Option("--max-vram", help="GB of GPU memory you have. Unknown VRAM stays, marked ?.")] = None,
    source: Annotated[Optional[str], typer.Option("--source", help="Source key, repo or id prefix, e.g. unsloth.")] = None,
    kind: Annotated[Optional[str], typer.Option("--kind", help="notebook or script.")] = None,
    all_: Annotated[bool, typer.Option("--all", help="Do not put training recipes first.")] = False,
    limit: Annotated[int, typer.Option("--limit", "-n", help="Number of results.")] = 10,
    full: Annotated[bool, typer.Option("--full", help="JSON: every field of each result, as `show` gives.")] = False,
):
    """Search the recipe catalog (offline)."""
    if kind and kind not in ("notebook", "script"):
        fail(f"--kind must be notebook or script, not '{kind}'.", kind="usage")
    cat = _cat()
    q = " ".join(query)
    res = cat.search(q, task=task, framework=framework, max_vram=max_vram, source=source, kind=kind,
                     limit=max(1, limit), trains_first=not all_)
    filters = {"task": task, "framework": framework, "max_vram": max_vram, "source": source, "kind": kind,
               "trains_first": not all_}
    human = "\n".join(_search_line(i, e) for i, e in enumerate(res, 1)) if res else f"No match for '{q}'."
    if res:
        human += "\n\nDetails: gpu-rich show ID · Run: gpu-rich run ID"
    emit({"query": q, "filters": filters, "count": len(res), "catalog_built_at": cat.meta.get("built_at"),
          "results": [e.to_dict(search_fields=True) if full else _compact(e) for e in res]}, human)


def _get(entry_id: str):
    from . import index

    cat = _cat()
    try:
        return cat.get(entry_id)
    except LookupError as e:
        fail(str(e), kind="usage", fix="Find an id with `gpu-rich search QUERY`")


def show(entry_id: Annotated[str, typer.Argument(metavar="ID", help="Catalog id, or a unique part of it.")]):
    """Show every field of one catalog entry and how to run it."""
    e = _get(entry_id)
    d = e.to_dict()
    run = f"gpu-rich run {e.id}"
    rows = [
        (e.title, ""), ("id", e.id), ("summary", e.summary or "-"), ("kind", e.kind),
        ("source", f"{e.source_repo}  {e.path}"), ("url", e.url), ("colab", e.colab_url or "-"),
        ("kaggle", e.kaggle_url or "-"), ("licence", e.licence + ("  (link only: do not redistribute)" if e.link_only else "")),
        ("trains", "yes" if e.trains else "no"), ("tasks", ", ".join(e.tasks) or "-"),
        ("frameworks", ", ".join(e.frameworks) or "-"), ("models", ", ".join(e.models) or "-"),
        ("datasets", ", ".join(e.datasets) or "-"), ("dependencies", ", ".join(e.dependencies) or "-"),
        ("gpu", ("needs a GPU" if e.needs_gpu else "no GPU needed") + f" · {_vram(e)}"
         + (f" · basis {e.vram_basis}" if e.vram_basis else "")),
        ("portability", f"{e.portability:.2f}" + (f"  blockers: {', '.join(e.blockers)}" if e.blockers else "")),
        ("secrets", ", ".join(e.needs_secrets) or "-"), ("last commit", e.last_commit or "-"),
        ("family", f"{e.family} ({e.family_size} similar)" if e.family_size > 1 else "-"),
        ("tested", ", ".join(f"{t.get('backend')} {t.get('result')} {t.get('date')}" for t in e.tested) or "not yet"),
    ]
    lines = [rows[0][0]] + [f"  {k:<13}{v}" for k, v in rows[1:]]
    if e.variants:
        lines.append("  variants")
        lines += [f"    {v['label']}{':' + v['name'] if v.get('name') else ''}  {v['path']}" for v in e.variants]
    lines += ["", f"Run it:   {run}", f"Fetch it: gpu-rich fetch {e.id}"]
    if e.needs_secrets:
        lines.append(f"Secrets:  {run} " + " ".join(f"--secret {s}" for s in e.needs_secrets))
    emit({**d, "run_command": run}, "\n".join(lines))


def fetch(
    entry_id: Annotated[str, typer.Argument(metavar="ID", help="Catalog id.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Folder for the file.")] = Path("gpu-rich-recipes"),
    variant: Annotated[Optional[str], typer.Option("--variant", help="main, kaggle, colab, framework, language, ... Default: kaggle when there is one.")] = None,
):
    """Download an entry's notebook or script from its upstream URL."""
    from ..backends.base import BackendError
    from . import api

    _cat()
    try:
        path = api.fetch(entry_id, out, variant)
    except LookupError as e:
        fail(str(e), kind="usage", fix="Find an id with `gpu-rich search QUERY`")
    except BackendError as e:
        fail(str(e), kind=e.kind, fix=e.fix)
    emit({"id": entry_id, "path": str(path), "source_json": str(path.parent / "SOURCE.json")},
         f"{path}\n  provenance: {path.parent / 'SOURCE.json'}")


def report(run_id: Annotated[Optional[str], typer.Argument(help="Run id. Default: the latest run.")] = None):
    """Write the test report of a catalog run to ./gpu-rich-reports/RUN_ID.json."""
    from .. import store
    from . import report as rep

    try:
        run = store.get(run_id)
    except store.StoreError as e:
        fail(str(e), kind="usage")
    cat = _cat()
    try:
        entry = cat.get(run.target)
    except LookupError:
        fail(f"Run {run.run_id} did not run a catalog entry (target '{Path(run.target).name}').", kind="usage",
             fix="Reports are for runs started with `gpu-rich run CATALOG_ID`.")
    if not run.state.finished:
        info(f"{run.run_id} is still {run.state.value}; the report shows that state.")
    data = rep.build_report(run, entry.id, cat.meta.get("built_at"))
    path = rep.write_report(data, run.run_id)
    note = "Sharing is manual for now: attach this file to an issue if you want to share the result."
    emit({"report": data, "path": str(path), "note": note},
         "\n".join([f"{k:<17}{data[k]}" for k in rep.FIELDS]) + f"\n\nWrote {path}\n{note}")


@catalog_app.command("info")
def catalog_info():
    """Entries, sources, build date and file path of the catalog in use."""
    from . import index

    cat = _cat()
    srcs = cat.sources()
    d = {"path": str(cat.path), "packaged": cat.path == index.DATA_FILE, "built_at": cat.meta.get("built_at"),
         "schema_version": cat.meta.get("schema_version"), "entries": cat.count(),
         "families": int(cat.meta.get("families") or 0), "enriched_entries": int(cat.meta.get("enriched_entries") or 0),
         "sources": srcs}
    human = [f"catalog  {d['path']}{' (packaged)' if d['packaged'] else ''}",
             f"built    {d['built_at']}", f"entries  {d['entries']} in {d['families']} families", "sources"]
    human += [f"  {s['key']:<24}{s['entries'] or 0:>5}  {s['licence']}{' (link only)' if s['link_only'] else ''}  {s['repo']}"
              for s in srcs]
    emit(d, "\n".join(human))


@catalog_app.command("update")
def catalog_update(url: Annotated[Optional[str], typer.Option("--url", help="https URL of a catalog.sqlite file.")] = None):
    """Download a newer catalog.sqlite into $GPU_RICH_HOME/catalog/."""
    from .. import config
    from ..backends.base import BackendError
    from . import api, index

    url = url or ((config.load().get("catalog") or {}).get("url"))
    if not url:
        fail("No catalog URL is configured, and there is no public catalog release yet.", kind="usage",
             fix="Pass --url https://.../catalog.sqlite, or set `url` under [catalog] in $GPU_RICH_HOME/config.toml.")
    try:
        data = api.download(url, max_bytes=64 * 1024 * 1024, timeout=120, allowed_hosts=None)
    except BackendError as e:
        fail(str(e), kind=e.kind, fix=e.fix)
    dest = index.home_file()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    tmp.write_bytes(data)
    try:
        cat = index.Catalog(tmp)
        n, built = cat.count(), cat.meta.get("built_at")
        cat.close()
        if n <= 0:
            raise index.CatalogError("the file has no entries")
    except (index.CatalogError, sqlite3.Error) as e:
        tmp.unlink(missing_ok=True)
        fail(f"The downloaded file is not a usable catalog: {e}", kind="platform")
    os.replace(tmp, dest)
    emit({"path": str(dest), "entries": n, "built_at": built, "url": url}, f"Catalog updated: {n} entries, built {built}\n  {dest}")


def register(app: typer.Typer) -> None:
    app.command("search")(search)
    app.command("show")(show)
    app.command("fetch")(fetch)
    app.command("report")(report)
    app.add_typer(catalog_app, name="catalog")
