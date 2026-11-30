"""Pick a backend for a job: capability, sign-in, live quota, then price."""
from __future__ import annotations

from pydantic import BaseModel

from . import backends
from .backends.base import BackendError
from .models import JobSpec, Offer, Quota


class Candidate(BaseModel):
    backend: str
    ok: bool
    reason: str
    offer: Offer | None = None
    quota: Quota | None = None
    est_cost_usd: float | None = None


class Plan(BaseModel):
    chosen: str | None
    reason: str
    candidates: list[Candidate]

    def usable(self) -> list[Candidate]:
        return [c for c in self.candidates if c.ok]


# Backends that cannot take secrets yet. An adapter can override this with a `supports_secrets` attribute.
_NO_SECRETS = {"kaggle"}


def _fits(offer: Offer, spec: JobSpec, forced: bool = False) -> str | None:
    """Return None when the offer fits the job, else the reason it does not.

    `forced` means the user named this backend: a job that names no GPU may then run on a CPU machine.
    A CPU job may always run on a free machine that happens to have a GPU.
    """
    want = (spec.gpu or "").lower()
    has_gpu = offer.gpu.lower() != "none"
    if want in ("none", "cpu"):
        if has_gpu and not offer.free:
            return "job asks for CPU only"
    elif want:
        if want not in offer.gpu.lower() and want != (offer.stands_in_for or "").lower():
            return f"no {spec.gpu} GPU"
    elif not has_gpu and not forced:
        return "no GPU"
    if spec.min_vram_gb and has_gpu and offer.vram_gb is not None and offer.vram_gb < spec.min_vram_gb:
        return f"{offer.vram_gb:g} GB VRAM is below the {spec.min_vram_gb:g} GB the job needs"
    if offer.max_hours is not None and spec.max_hours > offer.max_hours:
        return f"time limit is {offer.max_hours:g} h, job asks for {spec.max_hours:g} h"
    return None


def _evaluate(name: str, spec: JobSpec, allow_paid: bool, budget_usd: float | None, forced: bool = False) -> Candidate:
    try:
        be = backends.get(name)
        if spec.secrets and not getattr(be, "supports_secrets", name not in _NO_SECRETS):
            return Candidate(backend=name, ok=False, reason="does not accept secrets yet")
        auth = be.doctor()
        if not auth.ok:
            return Candidate(backend=name, ok=False, reason=f"not ready: {auth.detail or 'sign-in needed'}"
                             + (f" Fix: {auth.fix}" if auth.fix else ""))
        offers_for = getattr(be, "offers_for", None)  # a marketplace picks its best deal for this job
        offers = offers_for(spec) if callable(offers_for) else be.offers()
        fitting = [(o, _fits(o, spec, forced)) for o in offers]
        good = [o for o, why in fitting if why is None]
        if not good:
            why = "; ".join(sorted({w for _, w in fitting if w})) or "no machine offered"
            return Candidate(backend=name, ok=False, reason=why)
        cpu_job = (spec.gpu or "").lower() in ("none", "cpu")
        offer = sorted(good, key=lambda o: (not o.free, o.usd_per_hour, cpu_job and o.gpu.lower() != "none",
                                            -(o.vram_gb or 0)))[0]
        cost = round(offer.usd_per_hour * spec.max_hours, 4) if not offer.free else 0.0
        if not offer.free:
            if not allow_paid and not (budget_usd and budget_usd > 0):
                return Candidate(backend=name, ok=False, offer=offer, est_cost_usd=cost,
                                 reason=f"paid (about ${cost:.2f} for this run); pass --allow-paid or --budget")
            if budget_usd and cost > budget_usd:
                return Candidate(backend=name, ok=False, offer=offer, est_cost_usd=cost,
                                 reason=f"about ${cost:.2f}, above the ${budget_usd:.2f} budget")
        quota = be.quota()
        if quota and quota.unit == "hours" and quota.remaining is not None and quota.remaining < spec.max_hours:
            return Candidate(backend=name, ok=False, offer=offer, quota=quota, est_cost_usd=cost,
                             reason=f"quota: {quota.remaining:.1f} h left, job asks for {spec.max_hours:g} h")
        left = f", {quota.remaining:.1f} {quota.unit} left" if quota and quota.remaining is not None else ""
        price = "free" if offer.free else f"about ${cost:.2f}"
        count = f" x{offer.gpu_count}" if offer.gpu_count > 1 else ""
        swap = f" in place of {offer.stands_in_for}" if offer.stands_in_for else ""
        return Candidate(backend=name, ok=True, offer=offer, quota=quota, est_cost_usd=cost,
                         reason=f"{offer.gpu}{count}{swap}, {price}{left}")
    except BackendError as e:
        return Candidate(backend=name, ok=False, reason=str(e) + (f" Fix: {e.fix}" if e.fix else ""))
    except Exception as e:  # one broken adapter must not break planning
        return Candidate(backend=name, ok=False, reason=f"{type(e).__name__}: {e}")


def plan(
    spec: JobSpec,
    names: list[str] | None = None,
    *,
    allow_paid: bool = False,
    budget_usd: float | None = None,
    forced: bool = False,
) -> Plan:
    """Evaluate every backend and choose one. `names` gives the preference order.

    `forced` is True when the user named the backend with --backend.
    """
    order = list(names or backends.names())
    cands = [_evaluate(n, spec, allow_paid, budget_usd, forced) for n in order]
    usable = [c for c in cands if c.ok]
    # Free first, then cheapest, then the caller's preference order. `local` wins only when asked for by order.
    usable.sort(key=lambda c: (c.est_cost_usd or 0.0, order.index(c.backend)))
    ranked = usable + [c for c in cands if not c.ok]
    if not usable:
        return Plan(chosen=None, reason="No backend can run this job now.", candidates=ranked)
    best = usable[0]
    return Plan(chosen=best.backend, reason=f"{best.backend}: {best.reason}", candidates=ranked)
