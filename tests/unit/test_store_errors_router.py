import pytest

from gpu_rich import errors, router, store
from gpu_rich.models import AuthState, JobSpec, Offer, Quota, Run, RunState


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_RICH_HOME", str(tmp_path / "home"))


def _run(i):
    t = store.now()
    return Run(run_id=i, target="t.py", backend="local", created_at=t, updated_at=t)


def test_store_roundtrip_prefix_latest():
    with pytest.raises(store.StoreError, match="No runs yet"):
        store.get()
    store.save(_run("r-aaa111"))
    store.save(_run("r-aab222"))
    assert store.get("r-aaa111").run_id == "r-aaa111"
    assert store.get("r-aab").run_id == "r-aab222"
    assert store.get().run_id == "r-aab222"
    with pytest.raises(store.StoreError, match="matches 2 runs"):
        store.get("r-aa")
    with pytest.raises(store.StoreError, match="No run with id"):
        store.get("r-zzz")
    r = store.get("r-aaa111")
    r.state = RunState.succeeded
    store.save(r)
    assert store.get("r-aaa111").state == RunState.succeeded
    assert [x.run_id for x in store.recent()] == ["r-aab222", "r-aaa111"]
    assert store.new_run_id() != store.new_run_id()


@pytest.mark.parametrize("line,state,code,cls", [
    ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate", RunState.failed, 1, "out_of_memory"),
    ("ModuleNotFoundError: No module named 'peft'", RunState.failed, 1, "missing_dependency"),
    ("huggingface_hub.errors.GatedRepoError: 401 Client Error", RunState.failed, 1, "missing_secret"),
    ("OSError: [Errno 28] No space left on device", RunState.failed, 1, "disk_full"),
    ("FileNotFoundError: [Errno 2] No such file or directory: 'data/train.csv'", RunState.failed, 1, "missing_file"),
    ("step 10", RunState.timed_out, 124, "timeout"),
    ("pip failed", RunState.failed, 97, "missing_dependency"),
    ("ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 "
     "are supported", RunState.failed, 1, "missing_dependency"),
    ("", RunState.failed, None, "platform"),
    ("ValueError: boom", RunState.failed, 3, "job_failed"),
    ("anything", RunState.cancelled, None, "cancelled"),
])
def test_classify(line, state, code, cls):
    info = errors.classify([line], state, code)
    assert info.error_class == cls and info.hint


def test_classify_none_for_success_and_running():
    assert errors.classify(["x"], RunState.succeeded, 0) is None
    assert errors.classify(["x"], RunState.running) is None
    assert "peft" in errors.classify(["ModuleNotFoundError: No module named 'peft'"], RunState.failed, 1).hint


class Fake:
    def __init__(self, name, offers, ok=True, quota=None, boom=None):
        self.name, self._offers, self._ok, self._quota, self._boom = name, offers, ok, quota, boom

    def doctor(self):
        if self._boom:
            raise self._boom
        return AuthState(ok=self._ok, detail="" if self._ok else "no token", fix=None if self._ok else "sign in")

    def offers(self):
        return self._offers

    def quota(self):
        return self._quota


def _plan(monkeypatch, tmp_path, fakes, **kw):
    monkeypatch.setattr(router.backends, "get", lambda n: fakes[n])
    src = tmp_path / "t.py"
    src.write_text("print(1)")
    spec = JobSpec(source=src, kind="script", **kw.pop("spec", {}))
    return router.plan(spec, list(fakes), **kw)


def T4(b, free=True, price=0.0, hours=12):
    return Offer(backend=b, gpu="T4", gpu_count=1, vram_gb=15, max_hours=hours, free=free, usd_per_hour=price)


def test_router_prefers_free_then_order(monkeypatch, tmp_path):
    fakes = {"paid": Fake("paid", [T4("paid", False, 0.5)]), "free": Fake("free", [T4("free")])}
    p = _plan(monkeypatch, tmp_path, fakes, allow_paid=True)
    assert p.chosen == "free" and [c.backend for c in p.usable()] == ["free", "paid"]


def test_router_blocks_paid_without_consent_and_respects_budget(monkeypatch, tmp_path):
    fakes = {"paid": Fake("paid", [T4("paid", False, 0.5)])}
    p = _plan(monkeypatch, tmp_path, fakes)
    assert p.chosen is None and "--allow-paid" in p.candidates[0].reason
    assert _plan(monkeypatch, tmp_path, fakes, budget_usd=1.0).chosen == "paid"
    assert _plan(monkeypatch, tmp_path, fakes, budget_usd=0.1, allow_paid=True).chosen is None


def test_router_filters(monkeypatch, tmp_path):
    q = Quota(unit="hours", used=29.5, total=30, remaining=0.5)
    fakes = {
        "noauth": Fake("noauth", [T4("noauth")], ok=False),
        "quota": Fake("quota", [T4("quota")], quota=q),
        "short": Fake("short", [T4("short", hours=0.5)]),
        "cpu": Fake("cpu", [Offer(backend="cpu", gpu="none", gpu_count=0)]),
        "boom": Fake("boom", [], boom=RuntimeError("sdk missing")),
        "good": Fake("good", [T4("good")]),
    }
    p = _plan(monkeypatch, tmp_path, fakes, spec={"max_hours": 1.0})
    reasons = {c.backend: c.reason for c in p.candidates}
    assert p.chosen == "good"
    assert "sign in" in reasons["noauth"] and "0.5 h left" in reasons["quota"]
    assert "time limit" in reasons["short"] and reasons["cpu"] == "no GPU" and "sdk missing" in reasons["boom"]


def test_router_gpu_and_vram(monkeypatch, tmp_path):
    fakes = {"a": Fake("a", [T4("a")])}
    assert _plan(monkeypatch, tmp_path, fakes, spec={"gpu": "A100"}).chosen is None
    assert _plan(monkeypatch, tmp_path, fakes, spec={"gpu": "t4"}).chosen == "a"
    assert _plan(monkeypatch, tmp_path, fakes, spec={"min_vram_gb": 24}).chosen is None
    # A CPU job may run on a free machine that has a GPU, never on a paid GPU machine.
    assert _plan(monkeypatch, tmp_path, fakes, spec={"gpu": "none"}).chosen == "a"
    paid = {"p": Fake("p", [T4("p", False, 0.5)])}
    assert _plan(monkeypatch, tmp_path, paid, spec={"gpu": "none"}, allow_paid=True).chosen is None


def test_router_forced_backend_and_secrets(monkeypatch, tmp_path):
    cpu = {"local": Fake("local", [Offer(backend="local", gpu="none", gpu_count=0)])}
    assert _plan(monkeypatch, tmp_path, cpu).chosen is None                      # auto mode wants a GPU
    assert _plan(monkeypatch, tmp_path, cpu, forced=True).chosen == "local"       # the user named it
    fakes = {"kaggle": Fake("kaggle", [T4("kaggle")]), "other": Fake("other", [T4("other")])}
    p = _plan(monkeypatch, tmp_path, fakes, spec={"secrets": ["HF_TOKEN"]})
    assert p.chosen == "other" and "secrets" in {c.backend: c.reason for c in p.candidates}["kaggle"]
