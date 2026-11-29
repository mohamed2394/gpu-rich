"""Open the catalog, search it, get one entry. Standard library only.

Which file: `$GPU_RICH_CATALOG` when set (tests, CI); else `$GPU_RICH_HOME/catalog/catalog.sqlite` (written by `gpu-rich catalog update`) when it exists
and was built no earlier than the packaged file; else the packaged `data/catalog.sqlite`.

Ranking (tuned in the phase 0 spike on 12 queries, then frozen):
    score = bm25 over 10 weighted columns (query terms OR-ed, with phrase expansion)
          x portability factor          (0.6 + 0.4 * portability)
          x term coverage               (0.35 + 0.65 * share_of_query_terms_matched ** 2)
          x training intent             (x0.55 for an entry that does not train, when the query says train/fine-tune;
                                         x0.6 for a GRPO/DPO/PPO recipe when the query asks for a plain fine-tune)
          x trains first                (x0.85 for an entry that does not train, unless trains_first=False: `--all`)
          x task boost                  (x1.6 per task tag the query names and the entry has)
          x task focus                  (only when the query names a task or --task is given:
                                         x0.6 for an overview page (quicktour, quickstart, overview, task summary ...);
                                         x0.75 for an entry tagged with 4 or more specific tasks the query did not ask for)
          x unknown VRAM                (x0.85 when max_vram is given and the entry's VRAM is unknown)
    then family collapse: the k-th member of a family (same code, other model id) is x0.5**k, so one member
    stays on the first page and the others are listed in `also_in_family`;
    then clean first, inside the returned page only: when the query names a task, an entry with blockers that scores
    less than 1.25x a clean entry with the same named task is moved just below it. The page keeps the same entries.

max_vram is honest about unknowns: an entry whose min_vram_gb is known and above the limit is removed; an
entry with unknown VRAM stays, ranks a little lower and carries `vram_fit = "unknown"` (`?` in the human view).
"""
from __future__ import annotations

import difflib
import json
import os
import re
import sqlite3
import threading
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parent / "data" / "catalog.sqlite"
SCHEMA_VERSION = "1"


def _fts5_available() -> bool:
    try:
        con = sqlite3.connect(":memory:")
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        con.close()
        return True
    except sqlite3.OperationalError:
        return False


FTS5_AVAILABLE = _fts5_available()  # checked once, at import


class CatalogError(RuntimeError):
    """The catalog file is missing, broken, or this Python's sqlite3 cannot read it."""


class EntryNotFound(LookupError):
    def __init__(self, message: str, suggestions: list[str] | None = None):
        super().__init__(message)
        self.suggestions = suggestions or []


@dataclass
class Entry:
    id: str
    title: str = ""
    summary: str = ""
    source: str = ""
    source_repo: str = ""
    path: str = ""
    url: str = ""
    raw_url: str = ""
    colab_url: str | None = None
    kaggle_url: str | None = None
    licence: str = ""
    link_only: bool = False
    kind: str = "notebook"
    tasks: list[str] = field(default_factory=list)
    frameworks: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    dependency_pins: list[str] = field(default_factory=list)
    requires_python: str | None = None
    trains: bool = False
    needs_gpu: bool = True
    min_vram_gb: float | None = None
    vram_source: str = "unknown"
    vram_basis: str = ""
    gpu_hints: list[str] = field(default_factory=list)
    portability: float = 1.0
    blockers: list[str] = field(default_factory=list)
    needs_secrets: list[str] = field(default_factory=list)
    headless_ok: bool = True
    last_commit: str | None = None
    n_code_cells: int = 0
    family: str = ""
    family_size: int = 1
    variants: list[dict] = field(default_factory=list)
    tested: list[dict] = field(default_factory=list)
    recipe_type: str | None = None
    primary_task: str | None = None
    primary_model: str | None = None
    enriched: bool = False
    # filled by search()
    score: float | None = None
    vram_fit: str | None = None  # "yes" | "unknown" when search had max_vram
    also_in_family: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Entry":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self, *, search_fields: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not search_fields:
            for k in ("score", "vram_fit", "also_in_family"):
                d.pop(k)
        return d


# ----------------------------------------------------------------------------- opening

def _built_at(path: Path) -> str:
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT value FROM meta WHERE key = 'built_at'").fetchone()
        finally:
            con.close()
        return row[0] if row else ""
    except sqlite3.Error:
        return ""


def home_file() -> Path:
    from .. import store  # lazy: keeps this module usable by the stdlib-only build tools

    return store.home() / "catalog" / "catalog.sqlite"


def resolve_path() -> Path:
    """The catalog file to use. $GPU_RICH_CATALOG (a file path) wins; then the downloaded file when it is
    at least as new as the packaged one; else the packaged one."""
    if os.environ.get("GPU_RICH_CATALOG"):
        return Path(os.environ["GPU_RICH_CATALOG"])
    try:
        home = home_file()
    except Exception:  # noqa: BLE001 - no writable home: use the packaged file
        home = None
    if home is not None and home.is_file():
        hb = _built_at(home)
        if hb and (not DATA_FILE.is_file() or hb >= _built_at(DATA_FILE)):
            return home
    return DATA_FILE


class Catalog:
    def __init__(self, path: Path | str):
        if not FTS5_AVAILABLE:
            raise CatalogError(
                f"This Python's sqlite3 ({sqlite3.sqlite_version}) has no FTS5, so the catalog cannot be searched. "
                "Use a Python from python.org, uv or Homebrew, which include FTS5.")
        self.path = Path(path)
        if not self.path.is_file():
            raise CatalogError(f"Catalog file not found: {self.path}")
        try:
            self.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
            self.meta = dict(self.db.execute("SELECT key, value FROM meta").fetchall())
            self.db.execute("SELECT rowid FROM fts WHERE fts MATCH 'x' LIMIT 1").fetchall()
        except sqlite3.Error as exc:
            raise CatalogError(f"Cannot read the catalog {self.path}: {exc}") from exc
        if self.meta.get("schema_version") != SCHEMA_VERSION:
            raise CatalogError(f"Catalog {self.path} has schema {self.meta.get('schema_version')}, "
                               f"this gpu-rich reads schema {SCHEMA_VERSION}. Run `gpu-rich catalog update`.")
        self._ids: list[str] | None = None
        self._source_keys: dict[str, str] | None = None

    def close(self) -> None:
        self.db.close()

    # -- small helpers
    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM entries").fetchone()[0]

    def sources(self) -> list[dict]:
        cols = ["key", "repo", "licence", "link_only", "entries", "files_found", "branch", "commit_sha", "head_date", "note"]
        rows = self.db.execute(f"SELECT {', '.join(cols)} FROM sources ORDER BY key").fetchall()
        return [dict(zip(cols, r)) | {"link_only": bool(r[3])} for r in rows]

    def ids(self) -> list[str]:
        if self._ids is None:
            self._ids = [r[0] for r in self.db.execute("SELECT id FROM entries ORDER BY id")]
        return self._ids

    def source_key(self, name: str) -> str | None:
        """Accept a source key (unsloth-notebooks), a repo (unslothai/notebooks) or an id prefix (unsloth)."""
        if self._source_keys is None:
            m: dict[str, str] = {}
            for key, repo in self.db.execute("SELECT key, repo FROM sources"):
                m[key.lower()] = key
                if repo:
                    m[repo.lower()] = key
                    m[repo.split("/")[-1].lower()] = m.get(repo.split("/")[-1].lower(), key)
            for src, eid in self.db.execute("SELECT source, min(id) FROM entries GROUP BY source"):
                m.setdefault(src.lower(), src)
                m[eid.split("/")[0].lower()] = src
            self._source_keys = m
        return self._source_keys.get(name.lower().strip("/"))

    def _entry(self, data: bytes) -> Entry:
        return Entry.from_dict(json.loads(zlib.decompress(data)))

    # -- lookup
    def get(self, entry_id: str) -> Entry:
        q = entry_id.strip().strip("/")
        q = re.sub(r"\.(ipynb|py)$", "", q)
        slug = "/".join(s for s in (re.sub(r"[^a-z0-9]+", "-", seg.lower()).strip("-") for seg in q.split("/")) if s)
        for cand in dict.fromkeys([q, slug]):
            row = self.db.execute("SELECT data FROM entries WHERE id = ?", (cand,)).fetchone()
            if row:
                return self._entry(row[0])
            al = self.db.execute("SELECT id FROM id_aliases WHERE alias = ?", (cand,)).fetchone()
            if al:
                row = self.db.execute("SELECT data FROM entries WHERE id = ?", (al[0],)).fetchone()
                if row:
                    return self._entry(row[0])
        if not slug:
            raise EntryNotFound("Empty catalog id.")
        ids = self.ids()
        prefix = [i for i in ids if i.startswith(slug)]
        if len(prefix) == 1:
            return self.get(prefix[0])
        suffix = [i for i in ids if i.endswith("/" + slug)]
        if len(suffix) == 1:
            return self.get(suffix[0])
        if len(prefix) > 1 or len(suffix) > 1:
            many = (prefix or suffix)
            raise EntryNotFound(f"'{entry_id}' matches {len(many)} catalog ids: {', '.join(many[:5])}"
                                + (" ..." if len(many) > 5 else ""), many[:5])
        sugg = difflib.get_close_matches(slug, ids, n=5, cutoff=0.6)
        last = slug.split("/")[-1]
        tails = {i.split("/")[-1]: i for i in ids}
        for t in difflib.get_close_matches(last, list(tails), n=3, cutoff=0.7):
            if tails[t] not in sugg:
                sugg.append(tails[t])
        hint = f" Did you mean: {', '.join(sugg[:5])}?" if sugg else " Search with `gpu-rich search QUERY`."
        raise EntryNotFound(f"No catalog entry '{entry_id}'.{hint}", sugg[:5])

    # -- search
    def search(self, query: str, *, task: str | None = None, framework: str | None = None, max_vram: float | None = None,
               source: str | None = None, trains: bool | None = None, kind: str | None = None, limit: int = 10,
               trains_first: bool = True, collapse: bool = True) -> list[Entry]:
        match, toks = build_match(query)
        if not toks:
            return []
        weights = ", ".join(str(WEIGHTS[c]) for c in FTS_COLUMNS)
        where = ["fts MATCH ?"]
        params: list[Any] = [match]
        if task:
            where.append("e.rowid IN (SELECT entry_rowid FROM entry_tasks WHERE task = ?)")
            params.append(task)
        if framework:
            where.append("e.rowid IN (SELECT entry_rowid FROM entry_frameworks WHERE framework = ?)")
            params.append(framework.lower())
        if source:
            key = self.source_key(source)
            if key is None:
                return []
            where.append("e.source = ?")
            params.append(key)
        if kind:
            where.append("e.kind = ?")
            params.append(kind)
        if trains is not None:
            where.append("e.trains = ?")
            params.append(int(trains))
        if max_vram is not None:
            where.append("(e.min_vram_gb <= ? OR e.min_vram_gb IS NULL)")
            params.append(max_vram)
        sql = (f"SELECT e.rowid, e.id, e.trains, e.portability, e.family, e.min_vram_gb, -bm25(fts, {weights}) AS rel, "
               f"e.data "
               f"FROM fts JOIN entries e ON e.rowid = fts.rowid WHERE {' AND '.join(where)} ORDER BY rel DESC LIMIT 200")
        rows = self.db.execute(sql, params).fetchall()
        if not rows:
            return []

        own = [t for t in tokenize(query) if t not in STOPWORDS] or toks
        rowids = [r[0] for r in rows]
        hit = dict.fromkeys(rowids, 0)
        marks = ",".join("?" * len(rowids))
        for t in own:
            for (rid,) in self.db.execute(f"SELECT rowid FROM fts WHERE fts MATCH ? AND rowid IN ({marks})",
                                          [f'"{t}"', *rowids]):
                hit[rid] += 1
        tasks: dict[int, set[str]] = {rid: set() for rid in rowids}
        for rid, t in self.db.execute(f"SELECT entry_rowid, task FROM entry_tasks WHERE entry_rowid IN ({marks})", rowids):
            tasks[rid].add(t)
        wants_training = bool(TRAIN_INTENT_RE.search(query))
        wants_rl = bool(RL_QUERY_RE.search(query))
        wanted_tasks = [t for pat, t in QUERY_TASKS if re.search(pat, query, re.I)]
        focus = set(wanted_tasks) | ({task} if task else set())

        scored: list[list] = []  # [score, rowid, id, family, vram, blocked]
        for rid, eid, tr, port, family, vram, rel, blob in rows:
            s = rel * (1 - PORTABILITY_WEIGHT + PORTABILITY_WEIGHT * port)
            s *= 0.35 + 0.65 * (hit[rid] / len(own)) ** 2
            if wants_training and not tr:
                s *= 0.55
            elif wants_training and not wants_rl and RL_TASKS & tasks[rid]:
                s *= 0.6  # a GRPO / DPO / PPO recipe is not a plain fine-tune
            elif trains_first and not tr:
                s *= 0.85
            if wanted_tasks:
                s *= (1 + TASK_BOOST) ** sum(t in tasks[rid] for t in wanted_tasks)
            blocked = False
            if focus:
                f, blocked = _focus_factor(eid, tasks[rid], focus, blob)
                s *= f
            if max_vram is not None and vram is None:
                s *= 0.85
            scored.append([s, rid, eid, family, vram, blocked])
        scored.sort(key=lambda x: -x[0])
        also: dict[int, list[str]] = {}
        if collapse:
            first: dict[str, list] = {}
            for row in scored:
                f = first.get(row[3])
                if f is None:
                    first[row[3]] = [row[1], 0]
                else:
                    f[1] += 1
                    row[0] *= DUP_PENALTY ** f[1]
                    if len(also.setdefault(f[0], [])) < 3:
                        also[f[0]].append(row[2])
            scored.sort(key=lambda x: -x[0])
        top = scored[: max(1, limit)]
        if focus:
            _clean_first(top, tasks, focus)
            top.sort(key=lambda x: -x[0])
        data = dict(self.db.execute(f"SELECT rowid, data FROM entries WHERE rowid IN ({','.join('?' * len(top))})",
                                    [r[1] for r in top]).fetchall())
        res = []
        for s, rid, _eid, _fam, vram, *_ in top:
            e = self._entry(data[rid])
            e.score = round(s, 3)
            e.also_in_family = also.get(rid, [])
            if max_vram is not None:
                e.vram_fit = "unknown" if vram is None else "yes"
            res.append(e)
        return res


# ----------------------------------------------------------------------------- ranking constants

FTS_COLUMNS = ["title", "name", "tasks", "models", "frameworks", "datasets", "headings", "summary", "body", "aliases"]
WEIGHTS = {"title": 5.0, "name": 4.0, "tasks": 4.0, "models": 3.0, "frameworks": 1.0, "datasets": 1.0,
           "headings": 1.5, "summary": 1.0, "body": 0.3, "aliases": 2.5}
PORTABILITY_WEIGHT = 0.4
DUP_PENALTY = 0.5
TASK_BOOST = 0.6
STOPWORDS = {"a", "an", "the", "for", "my", "on", "of", "to", "in", "with", "and", "or", "how", "i", "me", "is", "it", "do", "can",
             "want", "using", "use", "from", "own", "your", "that", "this", "at", "by", "be"}
# Query-side expansion: phrase in the query -> extra OR terms.
EXPANSIONS = [
    (r"fine[- ]?tun\w*|finetun\w*", ["fine", "tune", "finetune", "finetuning"]),
    (r"text[- ]to[- ]speech|\btts\b", ["tts", "speech"]),
    (r"speech[- ]to[- ]text|\basr\b|transcri\w+", ["asr", "speech", "recognition"]),
    (r"vision[- ]language|\bvlm\b", ["vlm", "vision", "multimodal"]),
    (r"sentence embeddings?|embedding model", ["embeddings", "sentence", "transformers"]),
    (r"4[- ]?bit", ["4bit", "qlora"]),
    (r"\bqa\b", ["question", "answering"]),
    (r"object detection|detector", ["detection", "object"]),
]
# Query phrase -> task tag. An entry with the tag gets score x (1 + TASK_BOOST).
QUERY_TASKS = [
    (r"text[- ]to[- ]speech|\btts\b|voice clon", "text-to-speech"),
    (r"speech[- ]recognition|speech[- ]to[- ]text|\basr\b|transcri|whisper", "speech-recognition"),
    (r"vision[- ]language|\bvlm\b|multimodal", "vision-language"),
    (r"embedding", "embeddings"),
    (r"document (visual )?question answering|docvqa|document qa", "document-question-answering"),
    (r"(train|build)\w* (a |new |my |own )*tokenizer|tokenizer (training|from scratch)", "tokenizer-training"),
    (r"object detection|\byolo|detector", "object-detection"),
    (r"image classification", "image-classification"),
    (r"text classification|sentiment", "text-classification"),
    (r"dream ?booth", "dreambooth"),
    (r"stable diffusion|text[- ]to[- ]image|\bsdxl\b", "text-to-image"),
    (r"\bq?lora\b|\bpeft\b", "lora"),
    (r"segmentation", "image-segmentation"),
    (r"named entity|\bner\b|token classification", "token-classification"),
    (r"summari[sz]", "summarization"),
    (r"translat", "translation"),
    (r"\bgrpo\b|reinforcement", "reinforcement-learning"),
    (r"\brag\b|retrieval augmented", "rag"),
]
TRAIN_INTENT_RE = re.compile(r"fine[- ]?tun|finetun|\btrain|\blora\b|\bqlora\b|dreambooth", re.I)
RL_QUERY_RE = re.compile(r"\b(grpo|ppo|dpo|orpo|kto|dqn|rl|rlhf|reinforcement|reward|preference|agents?)\b", re.I)
RL_TASKS = {"reinforcement-learning", "preference-optimization"}
# Task focus: when the query names a task, a focused, clean recipe for that task beats a broad or blocked one.
SIMILAR_RATIO = 1.25  # a blocked entry stays above a clean one only when it scores 1.25x more
OVERVIEW_PENALTY = 0.6
BROAD_PENALTY = 0.75
BROAD_MIN_TASKS = 4  # specific task tags the query did not ask for
GENERIC_TASKS = {"fine-tuning", "inference", "lora", "quantization", "audio", "deployment"}
OVERVIEW_RE = re.compile(r"quick[- _]?tour|quick[- _]?start|overview|task[- _]summary|getting[- _]started|"
                         r"pipeline[- _]function", re.I)


def _focus_factor(entry_id: str, entry_tasks: set[str], focus: set[str], blob: bytes) -> tuple[float, bool]:
    """Score factor for an overview page or a broad entry, and whether the entry has blockers."""
    f = 1.0
    e = json.loads(zlib.decompress(blob))
    if OVERVIEW_RE.search(entry_id.rsplit("/", 1)[-1]) or OVERVIEW_RE.search(e.get("title") or ""):
        f *= OVERVIEW_PENALTY
    if len(entry_tasks - GENERIC_TASKS - focus) >= BROAD_MIN_TASKS:
        f *= BROAD_PENALTY
    return f, bool(e.get("blockers"))


def _clean_first(scored: list[list], tasks: dict[int, set[str]], focus: set[str]) -> None:
    """Move a blocked entry just below the best similar clean entry of the same page: one that has a named task the
    blocked entry has and scores within SIMILAR_RATIO of it. Rows: [score, rowid, id, family, vram, blocked]."""
    clean = [r for r in scored if not r[5] and tasks[r[1]] & focus]
    for r in scored:
        if not r[5] or not tasks[r[1]] & focus:
            continue
        rivals = [c[0] for c in clean if tasks[c[1]] & tasks[r[1]] & focus
                  and r[0] / SIMILAR_RATIO <= c[0] < r[0]]
        if rivals:
            r[0] = max(rivals) * 0.999


def tokenize(q: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", q.lower())


def build_match(query: str) -> tuple[str, list[str]]:
    toks = [t for t in tokenize(query) if t not in STOPWORDS]
    for pat, extra in EXPANSIONS:
        if re.search(pat, query, re.I):
            toks += extra
    toks = list(dict.fromkeys(toks)) or tokenize(query)
    return " OR ".join(f'"{t}"' for t in toks), toks


# ----------------------------------------------------------------------------- module API

_lock = threading.Lock()
_cache: dict[tuple[str, float], Catalog] = {}


def open_catalog(path: Path | str | None = None) -> Catalog:
    """Open (and cache) the catalog. `path` overrides the file choice (tests, build tools)."""
    p = Path(path) if path else resolve_path()
    try:
        key = (str(p), p.stat().st_mtime)
    except OSError:
        raise CatalogError(f"Catalog file not found: {p}") from None
    with _lock:
        cat = _cache.get(key)
        if cat is None:
            cat = Catalog(p)
            _cache.clear()
            _cache[key] = cat
        return cat


def search(query: str, *, task: str | None = None, framework: str | None = None, max_vram: float | None = None,
           source: str | None = None, trains: bool | None = None, kind: str | None = None, limit: int = 10,
           trains_first: bool = True, path: Path | str | None = None) -> list[Entry]:
    return open_catalog(path).search(query, task=task, framework=framework, max_vram=max_vram, source=source,
                                     trains=trains, kind=kind, limit=limit, trains_first=trains_first)


def get(entry_id: str, *, path: Path | str | None = None) -> Entry:
    return open_catalog(path).get(entry_id)

