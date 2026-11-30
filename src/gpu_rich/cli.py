"""The gpu-rich command line. Every command works for a person and, with --json, for an agent."""
from __future__ import annotations

import importlib
import os
import time
from pathlib import Path
from typing import Annotated, Optional

import typer

from . import __version__, backends, config, errors, output, store
from .backends.base import BackendError
from .models import Run, RunState
from .output import emit, fail, info, line

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Run notebooks and training scripts on free GPUs. Add --json before the command for machine output.",
)
DEFAULT_PULL_DIR = "gpu-rich-runs"


@app.callback(invoke_without_command=True)
def _main(
    ctx: typer.Context,
    json_out: Annotated[bool, typer.Option("--json", help="Print one JSON document on stdout.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="No progress messages.")] = False,
    version: Annotated[bool, typer.Option("--version", help="Print the version and exit.")] = False,
):
    output.state.json, output.state.quiet = json_out, quiet
    if version:
        emit({"version": __version__}, __version__)
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        print(ctx.get_help())
        raise typer.Exit()


# ---------- helpers ---------------------------------------------------------

def _guard(fn, *a, **kw):
    """Call an adapter and turn its errors into the documented exit codes."""
    try:
        return fn(*a, **kw)
    except BackendError as e:
        fail(str(e), kind=e.kind, fix=e.fix)


def _load(run_id: str | None) -> Run:
    try:
        return store.get(run_id)
    except store.StoreError as e:
        fail(str(e), kind="usage")


def _view(run: Run) -> dict:
    d = run.model_dump(mode="json", exclude={"spec", "remote"})
    d["url"] = run.remote.url if run.remote else None
    return d


def _human(run: Run) -> str:
    out = [f"{run.run_id}  {run.state.value}  {run.backend}" + (f"  {run.gpu}" if run.gpu else "") + f"  {run.target}"]
    if run.remote and run.remote.url:
        out.append(f"  url      {run.remote.url}")
    if run.exit_code is not None:
        out.append(f"  exit     {run.exit_code}")
    if run.error:
        out.append(f"  error    {run.error.error_class}: {run.error.hint}")
    if run.outputs_dir:
        out.append(f"  outputs  {run.outputs_dir}")
    if run.last_lines and run.state != RunState.succeeded:
        out += ["  last lines:"] + [f"    {l}" for l in run.last_lines[-8:]]
    return "\n".join(out)


def _tail(run: Run, n: int = 200) -> list[str]:
    try:
        lines = list(backends.get(run.backend).logs(run.remote, follow=False))
    except Exception:
        return []
    return [l for l in lines if l.strip()][-n:]


def _refresh(run: Run, with_tail: bool = True) -> Run:
    """Ask the platform for the run's state and save it."""
    if run.state.finished or run.remote is None:
        return run
    st = _guard(backends.get(run.backend).status, run.remote)
    state = st.state
    if run.cancel_requested and (state.finished or state == RunState.unknown):
        state = RunState.cancelled
    lines = _tail(run) if with_tail else []
    if state == RunState.unknown:  # the platform lost the run and nobody cancelled it
        state = RunState.failed
        st.exit_code = None
    run.state, run.exit_code = state, st.exit_code
    if state == RunState.running and not run.started_at:
        run.started_at = store.now()
    if lines:
        run.last_lines = lines[-20:]
    if state.finished:
        run.ended_at = run.ended_at or store.now()
        run.error = errors.classify(lines or run.last_lines, state, st.exit_code)
        if st.message and run.error and run.error.error_class == "platform":
            run.error.hint = f"{st.message}. {run.error.hint}"
    return store.save(run)


def _pull(run: Run, dest: Path | None = None, quiet_fail: bool = False) -> Run:
    dest = (dest or Path(DEFAULT_PULL_DIR) / run.run_id).resolve()
    try:
        files = backends.get(run.backend).pull(run.remote, dest)
    except BackendError as e:
        if quiet_fail:
            info(f"Outputs not pulled: {e}")
            return run
        fail(str(e), kind=e.kind, fix=e.fix)
    run.outputs_dir = str(dest)
    info(f"Pulled {len(files)} files to {dest}")
    return store.save(run)


def _finish(run: Run, auto_pull: bool) -> Run:
    """After a run ends: bring the files home once, so remote resources can be released."""
    if auto_pull and run.state.finished and not run.outputs_dir and run.remote is not None:
        if not (run.state == RunState.cancelled and run.backend != "local"):
            run = _pull(run, quiet_fail=True)
    return run


def _exit_for(run: Run) -> int:
    if run.state == RunState.succeeded or not run.state.finished:
        return output.EXIT_OK
    return output.EXIT_RUN_FAILED


def _secrets(names: list[str]) -> dict[str, str]:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        fail(f"Secret not set in your environment: {', '.join(missing)}", kind="usage",
             fix=f"export {missing[0]}=... before the command")
    return {n: os.environ[n] for n in names}


def _resolve_target(target: str) -> tuple[Path, object | None]:
    """A local file, or a catalog id that is fetched into ./gpu-rich-recipes/.

    Returns the local path and, for a catalog id, the catalog entry.
    """
    p = Path(target).expanduser()
    if p.is_file():
        return p, None
    try:
        api = importlib.import_module("gpu_rich.catalog.api")
        index = importlib.import_module("gpu_rich.catalog.index")
    except ModuleNotFoundError:
        fail(f"File not found: {target}", kind="usage")
    try:
        entry = index.get(target)
        path = api.fetch(entry.id, Path("gpu-rich-recipes").resolve())
        info(f"Fetched {entry.id} to {path}")
        return path, entry
    except LookupError as e:
        fail(f"'{target}' is not a file and not a catalog id. {e}", kind="usage",
             fix="Find an id with `gpu-rich search QUERY`")
    except index.CatalogError as e:
        fail(f"The recipe catalog cannot be opened: {e}", kind="platform", fix="Run `gpu-rich catalog info`")
    except BackendError as e:
        fail(str(e), kind=e.kind, fix=e.fix)


def _queued_seconds(run: Run) -> float:
    """How long the run has existed, measured from its creation time, so repeated `wait` calls add up."""
    from datetime import datetime, timezone

    try:
        return max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(run.created_at)).total_seconds())
    except ValueError:
        return 0.0


def _wait_loop(run: Run, timeout: float, queue_timeout: float) -> Run:
    """Poll until the run ends or the time is up. Cancels a run that stays queued too long."""
    start, be, shown = time.time(), backends.get(run.backend), None
    while True:
        run = _refresh(run)
        if run.state.finished:
            return run
        queued = _queued_seconds(run)
        if run.state == RunState.queued and queue_timeout > 0 and queued >= queue_timeout:
            info(f"{run.run_id} stayed queued for {int(queued)} s. Cancelling it.")
            run.cancel_requested = True
            store.save(run)
            _guard(be.cancel, run.remote)
            run = _refresh(run)
            run.error = errors.ErrorInfo(
                error_class="queue_timeout",
                hint=f"{run.backend} had no free machine for {int(queued)} s. Queues stall at times: run the same "
                     "command again first, because a new run often starts within seconds. If it stalls again, "
                     "use another --backend.",
            )
            return store.save(run)
        if timeout > 0 and time.time() - start >= timeout:
            return run
        if shown != run.state:
            info(f"{run.run_id} {run.state.value} on {run.backend}")
            shown = run.state
        time.sleep(min(8.0, max(1.0, (time.time() - start) / 10)))


def _follow_logs(run: Run) -> None:
    try:
        for l in backends.get(run.backend).logs(run.remote, follow=True):
            (info if output.state.json else line)(l)
    except BackendError as e:
        info(f"Log stream stopped: {e}")
    except KeyboardInterrupt:
        info("Stopped following. The run continues. Use `gpu-rich wait` or `gpu-rich cancel`.")
        raise typer.Exit(output.EXIT_OK)


# ---------- commands --------------------------------------------------------

@app.command()
def doctor():
    """Check sign-in and quota for every backend."""
    rows = []
    for name in backends.names():
        row = {"backend": name, "ok": False, "account": None, "detail": "", "fix": None, "quota": None}
        try:
            be = backends.get(name)
            auth = be.doctor()
            row.update(ok=auth.ok, account=auth.account, detail=auth.detail, fix=auth.fix)
            if auth.ok:
                q = be.quota()
                row["quota"] = q.model_dump(mode="json") if q else None
        except BackendError as e:
            row.update(detail=str(e), fix=e.fix)
        except Exception as e:
            row.update(detail=f"{type(e).__name__}: {e}")
        rows.append(row)
    human = []
    for r in rows:
        q = r["quota"]
        left = f"  {q['remaining']:.1f} {q['unit']} left" if q and q.get("remaining") is not None else ""
        human.append(f"{'ok ' if r['ok'] else 'NO '} {r['backend']:<10} {r['account'] or ''}{left}"
                     + (f"  {r['detail']}" if r["detail"] else "") + (f"\n     fix: {r['fix']}" if r["fix"] else ""))
    ready = [r["backend"] for r in rows if r["ok"]]
    remote_ready = [b for b in ready if b != "local"]
    next_step = None
    if not remote_ready:
        next_step = ("No GPU backend is ready. Kaggle is the fastest free start: create a token at "
                     "kaggle.com > Settings > API, save it to ~/.kaggle/access_token, then run `gpu-rich doctor` again.")
        human.append("\n" + next_step)
    emit({"ready": ready, "remote_ready": remote_ready, "backends": rows, "next_step": next_step}, "\n".join(human))
    if not remote_ready:  # nothing but this machine can run a job: exit 3 so scripts notice
        raise typer.Exit(output.EXIT_AUTH)


@app.command("backends")
def backends_cmd():
    """List the machines each backend offers, with price and quota."""
    rows = []
    for name in backends.names():
        try:
            be = backends.get(name)
            if not be.doctor().ok:
                rows.append({"backend": name, "ready": False, "offers": [], "quota": None})
                continue
            q = be.quota()
            rows.append({"backend": name, "ready": True, "offers": [o.model_dump(mode="json") for o in be.offers()],
                         "quota": q.model_dump(mode="json") if q else None})
        except Exception as e:
            rows.append({"backend": name, "ready": False, "offers": [], "quota": None, "detail": str(e)})
    human = []
    for r in rows:
        if not r["ready"]:
            human.append(f"{r['backend']:<10} not ready (run `gpu-rich doctor`)")
            continue
        for o in r["offers"]:
            price = "free" if o["free"] else f"${o['usd_per_hour']:.2f}/h"
            vram = f"{o['vram_gb']:g} GB" if o.get("vram_gb") else ""
            human.append(f"{r['backend']:<10} {o['gpu']:<8} x{o['gpu_count']}  {vram:<7} {price:<9} "
                         f"max {o['max_hours'] or '?'} h  {o.get('note') or ''}")
    emit({"backends": rows}, "\n".join(human))


def _spec(target, args, gpu, hours, outputs, include, env, secrets):
    from .jobspec import JobSpecError, build_spec

    env_map = {}
    for item in env or []:
        if "=" not in item:
            fail(f"--env needs KEY=VALUE, got '{item}'", kind="usage")
        k, v = item.split("=", 1)
        env_map[k] = v
    path, entry = _resolve_target(target)
    try:
        spec = build_spec(path, args=args, gpu=gpu, hours=hours, outputs=outputs or None,
                          include=include or None, env=env_map or None, secrets=secrets or None)
    except JobSpecError as e:
        fail(str(e), kind="usage")
    if entry is not None:  # a catalog recipe: use what the index knows when the file says nothing
        if not spec.dependencies and spec.kind == "script":
            spec.dependencies = list(getattr(entry, "dependencies", None) or [])
        if spec.min_vram_gb is None and getattr(entry, "vram_source", None) == "observed":
            spec.min_vram_gb = getattr(entry, "min_vram_gb", None)
    return spec


def _order(backend: str | None) -> list[str]:
    if backend:
        return [backend]
    preferred = [n for n in (config.defaults().get("backends") or []) if n in backends.names()]
    return preferred or [n for n in backends.names() if n != "local"]


@app.command()
def plan(
    target: Annotated[str, typer.Argument(help="A .py or .ipynb file, or a catalog id.")],
    backend: Annotated[Optional[str], typer.Option("--backend", "-b")] = None,
    gpu: Annotated[Optional[str], typer.Option("--gpu")] = None,
    hours: Annotated[Optional[float], typer.Option("--hours")] = None,
    allow_paid: Annotated[bool, typer.Option("--allow-paid")] = False,
    budget: Annotated[Optional[float], typer.Option("--budget", help="Most this run may cost, in USD.")] = None,
):
    """Dry run: show which backend would run the job, why, and the cost."""
    from . import router

    spec = _spec(target, [], gpu, hours, None, None, None, None)
    budget = budget if budget is not None else config.defaults().get("budget_usd")
    p = router.plan(spec, _order(backend), allow_paid=allow_paid, budget_usd=budget, forced=bool(backend))
    human = [f"chosen: {p.chosen or 'none'}  ({p.reason})"]
    human += [f"  {'ok ' if c.ok else 'no '} {c.backend:<10} {c.reason}" for c in p.candidates]
    emit(p.model_dump(mode="json"), "\n".join(human))
    if not p.chosen:
        raise typer.Exit(output.EXIT_QUOTA)


@app.command(context_settings={"ignore_unknown_options": False})
def run(
    target: Annotated[str, typer.Argument(help="A .py or .ipynb file, or a catalog id.")],
    args: Annotated[Optional[list[str]], typer.Argument(help="Arguments for the script. Put them after `--`.")] = None,
    backend: Annotated[Optional[str], typer.Option("--backend", "-b", help="Force one backend.")] = None,
    gpu: Annotated[Optional[str], typer.Option("--gpu", help="GPU name, e.g. T4. `none` for CPU.")] = None,
    hours: Annotated[Optional[float], typer.Option("--hours", help="Time limit for the job.")] = None,
    outputs: Annotated[Optional[list[str]], typer.Option("--output", "-o", help="Path to bring back. Repeatable.")] = None,
    include: Annotated[Optional[list[str]], typer.Option("--include", help="Extra file or folder to ship. Repeatable.")] = None,
    env: Annotated[Optional[list[str]], typer.Option("--env", help="KEY=VALUE for the job. Repeatable. Not for secrets.")] = None,
    secret: Annotated[Optional[list[str]], typer.Option("--secret", help="Name of an environment variable to pass as a secret.")] = None,
    detach: Annotated[bool, typer.Option("--detach", "-d", help="Return the run id at once.")] = False,
    allow_paid: Annotated[bool, typer.Option("--allow-paid", help="Allow backends that cost money.")] = False,
    budget: Annotated[Optional[float], typer.Option("--budget", help="Most this run may cost, in USD.")] = None,
    queue_timeout: Annotated[Optional[float], typer.Option("--queue-timeout", help="Seconds to wait in a queue before trying the next backend. 0 = wait forever.")] = None,
    requeue: Annotated[int, typer.Option("--requeue", help="How many times to submit again to the same backend when its queue stalls, before the next backend is tried.")] = 2,
    no_pull: Annotated[bool, typer.Option("--no-pull", help="Do not download outputs when the run ends.")] = False,
):
    """Run a script or a notebook on a remote GPU."""
    from . import router
    from .bundle import BundleError, build_bundle

    spec = _spec(target, list(args or []), gpu, hours, outputs, include, env, secret)
    secrets = _secrets(spec.secrets)
    budget = budget if budget is not None else config.defaults().get("budget_usd")
    qt = queue_timeout if queue_timeout is not None else float(config.defaults().get("queue_timeout_s", 300))
    p = router.plan(spec, _order(backend), allow_paid=allow_paid, budget_usd=budget, forced=bool(backend))
    usable = [c.backend for c in p.usable()]
    if not usable:
        sep = "; " if output.state.json else "\n  "  # one line for JSON readers, one backend per line for people
        reasons = sep.join(f"{c.backend}: {c.reason}" for c in p.candidates)
        fail(f"No backend can run this job now.{' ' if output.state.json else sep}{reasons}", kind="quota",
             fix="Run `gpu-rich doctor`")
    # Free queues stall at times, and a fresh submission often starts in seconds. So each backend gets
    # `requeue` extra tries before the next backend is used.
    attempts = [n for n in usable for _ in range(1 + (max(0, requeue) if qt > 0 else 0))]
    refused: set[str] = set()

    run_obj: Run | None = None
    for i, name in enumerate(attempts):
        if name in refused:
            continue
        later = [n for n in attempts[i + 1:] if n not in refused]
        run_id = store.new_run_id()
        try:
            bundle = build_bundle(spec, run_id, store.home() / "bundles")
        except BundleError as e:
            fail(str(e), kind="usage")
        be = backends.get(name)
        info(f"Submitting {spec.source.name} to {name} as {run_id}")
        try:
            ref = be.submit(bundle, spec, run_id, secrets or None)
        except BackendError as e:
            refused.add(name)  # this backend cannot take the job; another one may
            later = [n for n in later if n != name]
            if later:
                info(f"{name} refused the job: {e}. Trying {later[0]}.")
                continue
            fail(str(e), kind=e.kind, fix=e.fix)
        offer = next((c.offer for c in p.candidates if c.backend == name), None)
        t = store.now()
        run_obj = store.save(Run(run_id=run_id, target=target, backend=name, created_at=t, updated_at=t, remote=ref,
                                 cost_usd=0.0 if offer and offer.free else None,
                                 spec=spec, gpu=(f"{offer.gpu} x{offer.gpu_count}" if offer and offer.gpu_count > 1
                                                 else offer.gpu if offer else None)))
        if detach:
            break
        last = not later
        run_obj = _wait_loop(run_obj, timeout=1.0, queue_timeout=0)
        # Wait for a machine; move to the next backend when the queue is too slow.
        t0 = time.time()
        while run_obj.state == RunState.queued:
            if not last and qt > 0 and time.time() - t0 > qt:
                info(f"{name} queue is slow. Cancelling {run_id} and "
                     + ("submitting again." if later[0] == name else f"trying {later[0]}."))
                run_obj.cancel_requested = True
                store.save(run_obj)
                _guard(be.cancel, run_obj.remote)
                run_obj = _refresh(run_obj)
                break
            time.sleep(5)
            run_obj = _refresh(run_obj, with_tail=False)
        if run_obj.state == RunState.cancelled and not last:
            continue
        _follow_logs(run_obj)
        run_obj = _wait_loop(run_obj, timeout=0, queue_timeout=0)
        break

    run_obj = _finish(run_obj, auto_pull=not no_pull)
    emit(_view(run_obj), _human(run_obj))
    raise typer.Exit(_exit_for(run_obj))


@app.command()
def status(run_id: Annotated[Optional[str], typer.Argument(help="Run id. Without it, list recent runs.")] = None):
    """Show one run, or the recent runs."""
    if run_id:
        r = _refresh(_load(run_id))
        emit(_view(r), _human(r))
        return
    runs = [_refresh(r, with_tail=False) if not r.state.finished else r for r in store.recent(15)]
    # The list view is a summary: no log lines. Ask for one run to see them.
    emit({"runs": [{k: v for k, v in _view(r).items() if k != "last_lines"} for r in runs]},
         "\n".join(f"{r.run_id}  {r.state.value:<10} {r.backend:<8} {r.created_at}  {r.target}" for r in runs)
         or "No runs yet.")


@app.command()
def logs(
    run_id: Annotated[Optional[str], typer.Argument(help="Run id. Default: the latest run.")] = None,
    follow: Annotated[bool, typer.Option("--follow", "-f")] = False,
    tail: Annotated[int, typer.Option("--tail", "-n", help="Only the last N lines. 0 = all.")] = 0,
):
    """Print the job's log."""
    r = _load(run_id)
    if r.remote is None:
        fail("This run has no remote job.", kind="usage")
    if follow and not r.state.finished:
        _follow_logs(r)  # with --json the live lines go to stderr, then the full log is printed as JSON
        if not output.state.json:
            return
    lines = _guard(lambda: list(backends.get(r.backend).logs(r.remote, follow=False)))
    if not lines and r.last_lines:
        lines = r.last_lines
    if tail > 0:
        lines = lines[-tail:]
    emit({"run_id": r.run_id, "lines": lines}, "\n".join(lines))


@app.command()
def wait(
    run_id: Annotated[Optional[str], typer.Argument(help="Run id. Default: the latest run.")] = None,
    timeout: Annotated[float, typer.Option("--timeout", "-t", help="Seconds to wait. 0 = until the run ends.")] = 300,
    queue_timeout: Annotated[float, typer.Option("--queue-timeout", help="Cancel when still queued after this many seconds. 0 = never.")] = 0,
    no_pull: Annotated[bool, typer.Option("--no-pull", help="Do not download outputs when the run ends.")] = False,
):
    """Wait for a run, at most --timeout seconds. Exit 0 when it succeeded or still runs, 1 when it failed."""
    r = _wait_loop(_load(run_id), timeout=timeout, queue_timeout=queue_timeout)
    r = _finish(r, auto_pull=not no_pull)
    emit(_view(r), _human(r))
    raise typer.Exit(_exit_for(r))


@app.command()
def pull(
    run_id: Annotated[Optional[str], typer.Argument(help="Run id. Default: the latest run.")] = None,
    out: Annotated[Optional[Path], typer.Option("--out", "-o", help=f"Folder for the files. Default: ./{DEFAULT_PULL_DIR}/RUN_ID")] = None,
):
    """Download the outputs, result.json and the executed notebook."""
    r = _refresh(_load(run_id), with_tail=False)
    if r.remote is None:
        fail("This run has no remote job.", kind="usage")
    if r.outputs_dir and out is None and Path(r.outputs_dir).is_dir():
        info(f"Already pulled to {r.outputs_dir}")
    else:
        r = _pull(r, out)
    files = sorted(str(p.relative_to(r.outputs_dir)) for p in Path(r.outputs_dir).rglob("*") if p.is_file())
    emit({**_view(r), "files": files}, f"{r.outputs_dir}\n" + "\n".join(f"  {f}" for f in files))


@app.command()
def cancel(run_id: Annotated[Optional[str], typer.Argument(help="Run id. Default: the latest run.")] = None):
    """Stop a run and free the remote machine."""
    r = _load(run_id)
    if r.remote is None or r.state.finished:
        emit(_view(r), f"{r.run_id} is already {r.state.value}.")
        return
    lines = _tail(r)
    if lines:
        r.last_lines = lines[-20:]
    r.cancel_requested = True
    store.save(r)
    _guard(backends.get(r.backend).cancel, r.remote)
    r = _refresh(r, with_tail=False)
    if not r.state.finished:  # platforms can take a moment to confirm
        r.state, r.ended_at = RunState.cancelled, store.now()
        r.error = errors.classify([], RunState.cancelled)
        store.save(r)
    r = _finish(r, auto_pull=True)
    emit(_view(r), _human(r))


# Optional command groups. Each module exposes `register(app)`.
for _mod in ("gpu_rich.catalog.commands", "gpu_rich.skills_cmd"):
    try:
        importlib.import_module(_mod).register(app)
    except ModuleNotFoundError as _e:
        if not (_e.name or "").startswith("gpu_rich"):
            raise

if __name__ == "__main__":
    app()
