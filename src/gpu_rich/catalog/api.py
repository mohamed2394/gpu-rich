"""Fetch a catalog entry's file from its upstream URL. The catalog never holds a copy of it.

    fetch("unsloth/nb/whisper", Path("gpu-rich-recipes"))
      -> gpu-rich-recipes/unsloth-nb-whisper/Kaggle-Whisper.ipynb  (+ SOURCE.json next to it)

Rules: https only, hosts raw.githubusercontent.com and github.com only (redirects too), 20 MB cap, timeouts.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from ..backends.base import BackendError
from . import index

ALLOWED_HOSTS = {"raw.githubusercontent.com", "github.com"}
MAX_BYTES = 20 * 1024 * 1024
TIMEOUT_S = 30
MAIN_NAMES = {"main", "original", "base", "default", "github"}

Downloader = Callable[[str], bytes]


def check_url(url: str) -> None:
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https":
        raise BackendError(f"Refused to download {url}: only https URLs are allowed.", kind="platform")
    if (u.hostname or "").lower() not in ALLOWED_HOSTS:
        raise BackendError(f"Refused to download {url}: host {u.hostname} is not one of {', '.join(sorted(ALLOWED_HOSTS))}.",
                           kind="platform")


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401, ANN001
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, *, max_bytes: int = MAX_BYTES, timeout: float = TIMEOUT_S,
             allowed_hosts: set[str] | None = ALLOWED_HOSTS) -> bytes:
    """GET one URL with the rules above. Raises BackendError(kind="platform")."""
    if allowed_hosts is not None:
        check_url(url)
    elif not url.startswith("https://"):
        raise BackendError(f"Refused to download {url}: only https URLs are allowed.", kind="platform")
    opener = urllib.request.build_opener(_CheckedRedirect) if allowed_hosts is not None else urllib.request.build_opener()
    req = urllib.request.Request(url, headers={"User-Agent": "gpu-rich"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            if length and length.isdigit() and int(length) > max_bytes:
                raise BackendError(f"{url} is {int(length) // 1_000_000} MB; the limit is {max_bytes // 1_000_000} MB.",
                                   kind="platform")
            data = resp.read(max_bytes + 1)
    except BackendError:
        raise
    except urllib.error.HTTPError as exc:
        raise BackendError(f"Download failed: {url} answered HTTP {exc.code}.", kind="platform",
                           fix="The file may have moved upstream. Run `gpu-rich catalog update` or pick another entry.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BackendError(f"Download failed: {url}: {getattr(exc, 'reason', exc)}", kind="platform",
                           fix="Check your network connection and try again.") from exc
    if len(data) > max_bytes:
        raise BackendError(f"{url} is larger than {max_bytes // 1_000_000} MB.", kind="platform")
    return data


def choose(entry: index.Entry, variant: str | None) -> dict:
    """The file to download: {label, name, path, url, raw_url}. Default: the Kaggle copy when there is one."""
    main = {"label": "main", "name": None, "path": entry.path, "url": entry.url, "raw_url": entry.raw_url}
    if variant is None:
        return next((v for v in entry.variants if v.get("label") == "kaggle"), main)
    want = variant.lower()
    if want in MAIN_NAMES:
        return main
    for key in ("label", "name"):
        for v in entry.variants:
            if str(v.get(key) or "").lower() == want:
                return v
    for v in entry.variants:
        if v.get("path", "").lower().endswith(want):
            return v
    names = ["main"] + [v["label"] + (f":{v['name']}" if v.get("name") else "") for v in entry.variants]
    raise LookupError(f"Entry {entry.id} has no variant '{variant}'. Variants: {', '.join(names)}")


def slug(entry_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", entry_id.replace("/", "-")).strip("-")


def fetch(entry_id: str, dest_dir: Path, variant: str | None = None, *, downloader: Downloader | None = None,
          catalog_path: Path | str | None = None) -> Path:
    """Download the entry's file into dest_dir/<slug>/<file name>, write SOURCE.json next to it,
    and return the file path. LookupError for an unknown id or variant; BackendError on download failure."""
    entry = index.get(entry_id, path=catalog_path)  # EntryNotFound is a LookupError with close matches
    v = choose(entry, variant)
    url = v.get("raw_url") or ""
    if not url:
        raise BackendError(f"Entry {entry.id} has no download URL.", kind="platform")
    check_url(url)
    data = (downloader or download)(url)
    if len(data) > MAX_BYTES:
        raise BackendError(f"{url} is larger than {MAX_BYTES // 1_000_000} MB.", kind="platform")
    name = Path(v["path"]).name.replace(" ", "_")
    if name.endswith(".ipynb"):
        try:
            json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise BackendError(f"{url} did not return a notebook (JSON).", kind="platform") from exc
    folder = Path(dest_dir) / slug(entry.id)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    target.write_bytes(data)
    (folder / "SOURCE.json").write_text(json.dumps({
        "id": entry.id,
        "title": entry.title,
        "variant": v["label"] if v["label"] == "main" else v["label"] + (f":{v['name']}" if v.get("name") else ""),
        "url": v.get("url") or entry.url,
        "raw_url": url,
        "source_repo": entry.source_repo,
        "path": v["path"],
        "licence": entry.licence,
        "link_only": entry.link_only,
        "sha256": hashlib.sha256(data).hexdigest(),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2) + "\n")
    return target
