"""Build -> search round trip, ranking rules, id lookup, packaged catalog."""
from __future__ import annotations

import sqlite3

import pytest

from _catalog_helpers import build_entries, build_fixture, load_script, make_entry
from gpu_rich.catalog import index as I


@pytest.fixture(scope="module")
def fixture_cat(tmp_path_factory):
    fx = build_fixture(tmp_path_factory.mktemp("rt"))
    return I.Catalog(fx["db"])


def test_round_trip_from_notebooks(fixture_cat):
    assert fixture_cat.count() == 3
    res = fixture_cat.search("fine-tune whisper for my language")
    assert res[0].id == "demo/en/whisper-finetune"
    assert res[0].min_vram_gb == 10.0 and res[0].variants and res[0].score > 0
    assert fixture_cat.sources()[0]["repo"] == "example/demo-notebooks"
    assert fixture_cat.meta["schema_version"] == "1" and fixture_cat.meta["entries"] == "3"


def test_filters(fixture_cat):
    assert [e.id for e in fixture_cat.search("bert", task="inference")] == ["demo/en/bert-inference"]
    assert fixture_cat.search("whisper", source="demo")[0].id == "demo/en/whisper-finetune"
    assert fixture_cat.search("whisper", source="nope") == []
    assert fixture_cat.search("whisper", kind="script") == []
    assert fixture_cat.search("zzqxv") == []


@pytest.fixture(scope="module")
def rank_cat(tmp_path_factory):
    entries = [
        make_entry("demo/infer-sentiment", "Sentiment classification inference", tasks=["text-classification", "inference"]),
        make_entry("demo/train-sentiment", "Sentiment classification training", tasks=["text-classification", "fine-tuning"],
                   trains=True),
        # one family of three near-copies of a speech recipe
        make_entry("demo/speech-a", "Speech recognition fine-tune whisper", tasks=["speech-recognition", "fine-tuning"],
                   trains=True, family="demo/speech-a", family_size=3, min_vram_gb=12.0, vram_source="observed"),
        make_entry("demo/speech-b", "Speech recognition fine-tune whisper copy", tasks=["speech-recognition", "fine-tuning"],
                   trains=True, family="demo/speech-a", family_size=3, min_vram_gb=12.0, vram_source="observed"),
        make_entry("demo/speech-c", "Speech recognition fine-tune whisper again", tasks=["speech-recognition", "fine-tuning"],
                   trains=True, family="demo/speech-a", family_size=3, min_vram_gb=12.0, vram_source="observed"),
        make_entry("demo/speech-other", "Speech recognition fine-tune wav2vec2 whisper", tasks=["speech-recognition", "fine-tuning"],
                   trains=True, min_vram_gb=None),
        make_entry("demo/speech-big", "Speech recognition fine-tune whisper large", tasks=["speech-recognition", "fine-tuning"],
                   trains=True, min_vram_gb=40.0, vram_source="inferred"),
    ]
    db = build_entries(entries, tmp_path_factory.mktemp("rank") / "c.sqlite",
                       aliases=[("demo/old-speech-name", "demo/speech-a")])
    return I.Catalog(db)


def test_training_recipes_come_first(rank_cat):
    ids = [e.id for e in rank_cat.search("sentiment classification")]
    assert ids.index("demo/train-sentiment") < ids.index("demo/infer-sentiment")


def test_family_collapse_pushes_copies_down(rank_cat):
    res = rank_cat.search("speech recognition fine-tune whisper", limit=10)
    ids = [e.id for e in res]
    fam = [i for i in ids if i.startswith("demo/speech-") and i[-1] in "abc"]
    first = ids.index(fam[0])
    assert ids.index("demo/speech-other") < max(ids.index(f) for f in fam[1:])
    assert len(res[first].also_in_family) == 2
    flat = [e.id for e in rank_cat.search("speech recognition fine-tune whisper", limit=10, collapse=False)]
    assert set(flat) == set(ids)


def test_max_vram_keeps_unknown_and_drops_known_too_big(rank_cat):
    res = rank_cat.search("speech recognition whisper", max_vram=16, limit=10)
    ids = {e.id: e for e in res}
    assert "demo/speech-big" not in ids
    assert ids["demo/speech-other"].vram_fit == "unknown"
    assert ids["demo/speech-a"].vram_fit == "yes"
    assert "demo/speech-big" in {e.id for e in rank_cat.search("speech recognition whisper", limit=10)}


def test_get_exact_alias_prefix_and_suggestions(rank_cat):
    assert rank_cat.get("demo/speech-a").id == "demo/speech-a"
    assert rank_cat.get("demo/speech-a.ipynb").id == "demo/speech-a"
    assert rank_cat.get("demo/old-speech-name").id == "demo/speech-a"
    assert rank_cat.get("speech-big").id == "demo/speech-big"   # unique suffix
    assert rank_cat.get("demo/train-sent").id == "demo/train-sentiment"  # unique prefix
    with pytest.raises(I.EntryNotFound) as many:
        rank_cat.get("demo/speech")
    assert len(many.value.suggestions) >= 3
    with pytest.raises(LookupError) as miss:
        rank_cat.get("demo/speach-bigg")
    assert "demo/speech-big" in miss.value.suggestions and "Did you mean" in str(miss.value)


def test_enrichment_wins_over_heuristics(tmp_path):
    e = make_entry("demo/x", "Some notebook", tasks=["inference"])
    db = build_entries([e], tmp_path / "e.sqlite", enrichment={"demo/x": {
        "family": "demo/x", "primary_task": "object-detection", "recipe_type": "fine-tune",
        "primary_model": "ultralytics/yolo11n", "trains": True, "summary": "Fine-tunes YOLO11 on a custom dataset."}})
    cat = I.Catalog(db)
    got = cat.get("demo/x")
    assert got.trains and got.tasks[0] == "object-detection" and got.models[0] == "ultralytics/yolo11n" and got.enriched
    assert cat.meta["enriched_entries"] == "1"
    assert cat.search("object detection yolo")[0].id == "demo/x"


def test_previous_aliases_follow_moved_files(tmp_path):
    build = load_script("build")
    old = build_entries([make_entry("demo/old/path", "A", code_sha1="h1")], tmp_path / "old.sqlite")
    new_entries = [make_entry("demo/new/path", "A", code_sha1="h1")]
    assert build.previous_aliases(old, new_entries) == [("demo/old/path", "demo/new/path")]


def test_wrong_schema_is_a_clear_error(tmp_path):
    db = build_entries([make_entry("demo/x", "X")], tmp_path / "s.sqlite")
    con = sqlite3.connect(db)
    con.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    con.commit()
    con.close()
    with pytest.raises(I.CatalogError, match="schema 99"):
        I.Catalog(db)
    with pytest.raises(I.CatalogError, match="not found"):
        I.Catalog(tmp_path / "missing.sqlite")


def test_packaged_catalog_opens_and_has_entries():
    assert I.FTS5_AVAILABLE
    assert I.DATA_FILE.is_file() and I.DATA_FILE.stat().st_size < 8 * 1024 * 1024
    cat = I.Catalog(I.DATA_FILE)
    assert cat.count() > 1000
    assert cat.search("fine-tune whisper")
    cat.close()


def test_env_var_picks_the_catalog(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_RICH_CATALOG", str(tmp_path / "x.sqlite"))
    assert I.resolve_path() == tmp_path / "x.sqlite"
    monkeypatch.delenv("GPU_RICH_CATALOG")
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path / "home"))
    assert I.resolve_path() == I.DATA_FILE


def test_packaged_ranking_puts_clean_focused_entries_first():
    cat = I.Catalog(I.DATA_FILE)
    for q in ("whisper fine-tune", "fine-tune whisper small"):
        top = cat.search(q, limit=5)
        top3 = [e.id for e in top[:3]]
        assert "hf/transformers-doc/en/pytorch/quicktour" not in top3 and "hf/diffusers/speech-to-image" not in top3
        assert not top[0].blockers, f"{q}: a blocked entry ranks first: {top[0].id}"
    cat.close()


def test_clean_first_only_reorders_similar_entries():
    tasks = {1: {"speech-recognition"}, 2: {"speech-recognition"}, 3: {"text-classification"}}
    rows = [[10.0, 1, "a", "a", None, True], [9.0, 2, "b", "b", None, False], [8.0, 3, "c", "c", None, False]]
    I._clean_first(rows, tasks, {"speech-recognition"})
    rows.sort(key=lambda r: -r[0])
    assert [r[2] for r in rows] == ["b", "a", "c"]
    far = [[20.0, 1, "a", "a", None, True], [9.0, 2, "b", "b", None, False]]
    I._clean_first(far, tasks, {"speech-recognition"})
    assert far[0][0] == 20.0  # more than SIMILAR_RATIO apart: order kept
