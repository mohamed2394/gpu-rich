"""enrich.py request / parse / cache logic with a fake transport, and export_for_enrichment.py batches.
No network and no API key are used."""
from __future__ import annotations

import json

import pytest

from _catalog_helpers import load_script

enrich = load_script("enrich")
export = load_script("export_for_enrichment")

ANSWER = {"primary_task": "Speech Recognition", "recipe_type": "fine-tune", "primary_model": "openai/whisper-small",
          "trains": True, "summary": "Fine-tunes  Whisper small\non Common Voice Hindi."}


def rec(fid: str, code: str = "trainer.train()") -> dict:
    return {"id": fid, "title": f"Title {fid}", "markdown": "# Whisper", "code": code,
            "tags": {"source": "demo", "kind": "notebook", "trains": True, "tasks": ["speech-recognition"]}}


def reply(answer: dict | str, stop: str = "end_turn") -> bytes:
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return json.dumps({"type": "message", "stop_reason": stop, "content": [{"type": "text", "text": text}]}).encode()


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def test_request_shape():
    req = enrich.build_request(rec("demo/a"))
    assert req["model"] == enrich.MODEL and req["max_tokens"] > 0
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["output_config"]["format"]["schema"]["required"] == ["primary_task", "recipe_type", "primary_model", "trains",
                                                                   "summary"]
    assert req["messages"][-1]["role"] == "user"  # no assistant prefill
    assert "temperature" not in req and "Title demo/a" in req["messages"][0]["content"]


def test_headers_and_parse():
    t = FakeTransport((200, reply(ANSWER)))
    ans = enrich.enrich_one(rec("demo/a"), "test-key", t)
    url, headers, _ = t.calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "test-key" and headers["anthropic-version"] and headers["content-type"] == "application/json"
    assert ans == {"primary_task": "speech-recognition", "recipe_type": "fine-tune", "primary_model": "openai/whisper-small",
                   "trains": True, "summary": "Fine-tunes Whisper small on Common Voice Hindi."}


@pytest.mark.parametrize("status,raw,msg", [
    (400, json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}).encode(), "HTTP 400"),
    (200, reply(ANSWER, stop="refusal"), "declined"),
    (200, reply("{\"primary_task\": ", stop="max_tokens"), "max_tokens"),
    (200, reply("not json"), "not JSON"),
    (200, reply({**ANSWER, "trains": "yes"}), "boolean"),
    (200, reply({**ANSWER, "recipe_type": "magic"}), "not allowed"),
    (200, reply({k: v for k, v in ANSWER.items() if k != "summary"}), "summary"),
    (200, b"<html>", "not JSON"),
])
def test_parse_errors(status, raw, msg):
    with pytest.raises(enrich.EnrichError, match=msg):
        enrich.parse_response(status, raw)


def test_retries_on_overload(monkeypatch):
    monkeypatch.setattr(enrich.time, "sleep", lambda s: None)
    t = FakeTransport((529, b'{"type":"error","error":{"type":"overloaded_error","message":"busy"}}'), (200, reply(ANSWER)))
    assert enrich.enrich_one(rec("demo/a"), "k", t)["trains"] is True
    assert len(t.calls) == 2


def test_run_caches_resumes_and_respects_limit(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "enrichment.jsonl"
    recs = [rec("demo/a"), rec("demo/b"), rec("demo/c")]
    t = FakeTransport((200, reply(ANSWER)))
    s1 = enrich.run(recs, cache, out, api_key="k", transport=t, limit=2, log=lambda m: None)
    assert s1["asked"] == 2 and s1["written"] == 2 and len(t.calls) == 2
    s2 = enrich.run(recs, cache, out, api_key="k", transport=t, log=lambda m: None)
    assert s2["cached_before"] == 2 and s2["asked"] == 1 and len(t.calls) == 3  # only the missing family
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["family"] for r in rows] == ["demo/a", "demo/b", "demo/c"]
    assert set(rows[0]) == {"family", "primary_task", "recipe_type", "primary_model", "trains", "summary"}
    # changed content -> new cache key -> asked again
    recs[0] = rec("demo/a", code="model.fit(x)")
    s3 = enrich.run(recs, cache, out, api_key="k", transport=t, log=lambda m: None)
    assert s3["asked"] == 1 and len(t.calls) == 4


def test_run_without_key_uses_cache_only(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "e.jsonl"
    t = FakeTransport((200, reply(ANSWER)))
    enrich.run([rec("demo/a")], cache, out, api_key="k", transport=t, log=lambda m: None)
    s = enrich.run([rec("demo/a"), rec("demo/b")], cache, out, api_key=None, transport=t, log=lambda m: None)
    assert s["asked"] == 0 and s["written"] == 1 and len(t.calls) == 1


def test_failures_are_logged_and_skipped(tmp_path):
    logs = []
    t = FakeTransport((200, reply("nope")))
    s = enrich.run([rec("demo/a")], tmp_path / "c", tmp_path / "e.jsonl", api_key="k", transport=t, log=logs.append)
    assert s["failed"] == 1 and s["written"] == 0 and "demo/a" in logs[0]


def test_main_without_key_exits_2(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    work.mkdir()
    (work / "catalog.jsonl").write_text("")
    (work / "export.jsonl").write_text("")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["enrich.py", "--out", str(work), "--cache", str(tmp_path / "empty-cache")])
    assert enrich.main() == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_export_batches(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    entries, exports = [], []
    for i in range(5):
        fam = f"demo/n{i // 2 * 2}"  # families of two: n0,n0,n2,n2,n4
        eid = f"demo/n{i}"
        entries.append({"id": eid, "family": fam, "title": f"T{i}", "source": "demo", "kind": "notebook", "trains": True,
                        "tasks": ["fine-tuning"], "frameworks": ["transformers"], "models": [], "datasets": [], "family_size": 2})
        exports.append({"id": eid, "family": fam, "markdown": "m" * 2000, "code": "c" * 2000})
    (work / "catalog.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (work / "export.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exports))
    recs = export.family_records(work)
    assert [r["id"] for r in recs] == ["demo/n0", "demo/n2", "demo/n4"]
    assert len(recs[0]["markdown"]) == 1500 and len(recs[0]["code"]) == 1500 and recs[0]["tags"]["trains"] is True
    paths = export.write_batches(recs, tmp_path / "out", size=2)
    assert [p.name for p in paths] == ["batch-001.json", "batch-002.json"]
    b1 = json.loads(paths[0].read_text())
    assert [f["id"] for f in b1["families"]] == ["demo/n0", "demo/n2"] and "answer_format" in b1
    assert json.loads((tmp_path / "out" / "index.json").read_text())["families"] == 3
