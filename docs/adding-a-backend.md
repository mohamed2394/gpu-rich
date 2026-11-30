# Adding a backend

A backend is one adapter class that turns the shared job bundle into a run on one platform. All platform knowledge lives in the adapter. The CLI, the router, the bundle and the runner stay the same.

Read these files first:

- `src/gpu_rich/backends/base.py`: the `Backend` protocol and the rules every adapter follows.
- `src/gpu_rich/backends/kaggle.py`: a complete adapter, with the spike facts that shaped it.
- `src/gpu_rich/backends/local.py`: the smallest adapter.
- `src/gpu_rich/bootstrap/runner.py`: the program your adapter starts on the remote machine.
- `tests/contract/test_kaggle_fake.py`: the fake-platform test pattern.

## 1. Do a spike first

Before you write the adapter, run the platform by hand with a small script under `spikes/<platform>/`. Record every surprise in `spikes/<platform>/findings.json`. The `spikes/` folder is in `.gitignore`, because the findings hold account names and run links. Answer at least these questions:

- How do I start a job that keeps running after my process exits? What id do I get back?
- How does a NEW process find the job again, read its state and its exit code?
- How do I read the logs while the job runs, and after it ends? How long are they kept?
- How do I get files back? Is there a size limit?
- How do I stop the job, and does billing stop at once?
- How do I read the quota or the money left?
- What happens when there is no free GPU, when the sign-in expired, and when the job prints nothing for a long time?

## 2. The adapter contract, as a checklist

Create `src/gpu_rich/backends/<name>.py` with one class that has a `name` attribute and these eight methods.

- [ ] `doctor() -> AuthState`
  - Returns `ok=True` with the account name when the user is signed in.
  - Returns `ok=False` with `detail` and a `fix`: one command or one sentence the user can follow (for example `modal token new`).
  - A missing SDK or CLI is `ok=False` (or `BackendError(kind="auth")`) with a `fix` that installs it.
  - Never opens a browser and never waits for keyboard input. Close stdin when you call a platform CLI.
- [ ] `offers() -> list[Offer]`
  - One `Offer` per machine shape: `gpu`, `gpu_count`, `vram_gb` (per GPU), `max_hours`, `usd_per_hour`, `free`.
  - Paid shapes have `free=False` and an honest `usd_per_hour`. The router uses it for `est_cost_usd`.
- [ ] `quota() -> Quota | None`
  - Live quota when the platform has an API: `unit` (`hours`, `usd` or `compute_units`), `used`, `total`, `remaining`, `resets_at`.
  - Return `None` when it is unknown. Never guess.
- [ ] `submit(bundle, spec, run_id, secrets) -> RemoteRef`
  - Returns fast. It never waits for the job.
  - Gets the bundle onto the machine, extracts it to some folder `DIR`, and starts `python -u DIR/runner.py --bundle-dir DIR --out-dir OUT [--secrets-file FILE]`.
  - Applies the time limit (`spec.max_hours`) on the platform side too, when the platform supports it.
  - Puts everything a later process needs into the `RemoteRef` (`id`, `url`, `extra`).
  - Secrets go into a file that the runner reads and deletes. Never put a secret value into source code, command lines, environment history, logs or the `RemoteRef`. When the platform cannot take secrets safely, raise `BackendError(kind="usage")`.
  - Raises `BackendError(kind="quota")` when the platform refuses for quota, so `run` tries the next backend.
- [ ] `status(ref) -> RunStatus`
  - Works from a new process with only the `RemoteRef`.
  - Reports the JOB result, not the platform result. Read the exit code from the `[gpr] exit_code=N` log line or from `_gpr/result.json` / `_gpr/exit_code`. Map it with `state_from_exit_code`.
  - A run the platform no longer knows is `RunState.unknown`.
- [ ] `logs(ref, follow=False) -> Iterator[str]`
  - Yields the job's own lines, without trailing newlines and without platform noise.
  - With `follow=True` it ends when the run ends (after the `[gpr] done` line).
- [ ] `pull(ref, dest) -> list[Path]`
  - Puts `dest/_gpr/result.json`, `dest/_gpr/exit_code`, the declared outputs (`dest/outputs/...`), `dest/_gpr/executed.ipynb` for notebooks, and `dest/_gpr/log.txt` when the log is still available.
  - After a successful pull of a FINISHED run, releases every remote resource that still costs money or quota (session, VM, app, volume).
- [ ] `cancel(ref) -> None`
  - Stops billing and quota use. Safe to call twice and on a finished run.
  - Saves what it can (logs, partial outputs) before it destroys anything, when the platform allows it.

General rules:

- [ ] Raise `BackendError(message, kind=..., fix=...)` for problems the user can act on. `kind` is `auth`, `quota`, `platform` or `usage`. The CLI turns it into the exit code.
- [ ] Never print. Never log, store or return secret values. Scrub tokens from error messages.
- [ ] Import third-party SDKs inside methods, never at module import time. A missing SDK must break only this backend.

## 3. The runner contract

The runner (`src/gpu_rich/bootstrap/runner.py`) is the same on every platform. It is one file, standard library only, Python 3.8 or newer. It:

1. loads and deletes the secrets file,
2. prints `[gpr] start ...` and one `[gpr] gpu=...` line per GPU,
3. installs the dependencies (`[gpr] phase=deps`),
4. runs the script, or the notebook with papermill (`[gpr] phase=run`), with live output and the time limit,
5. copies the declared outputs to `OUT`, also after a failure (`[gpr] phase=collect`),
6. writes `OUT/_gpr/result.json` and `OUT/_gpr/exit_code`,
7. prints `[gpr] exit_code=N` and `[gpr] done`, and exits with the job's exit code.

Special exit codes: 97 dependency install failed, 98 runner error, 124 time limit, 130 and 143 stopped by a signal.

Your adapter must not change the runner. When the platform's own exit status is wrong (Kaggle says COMPLETE, `colab exec` always exits 0), trust the runner's markers and files.

## 4. Fake-platform contract tests

Every adapter has a test file `tests/contract/test_<name>_fake.py` that runs without network and without an account. The pattern from `test_kaggle_fake.py`:

- Replace the platform SDK or CLI with a small fake object (monkeypatch the factory the adapter uses). The fake keeps state in memory: created jobs, their state, their log lines, their files.
- Use a stub runner that prints the `[gpr]` markers and writes `_gpr/result.json`, so tests are fast.
- Set `GPU_RICH_HOME` to a tmp folder. Never read the real home folder, the real run store or a real token.

Cover at least:

- [ ] `doctor` signed in, signed out, SDK missing (with a `fix`).
- [ ] `submit` returns a `RemoteRef` at once, and the job keeps its settings (GPU, time limit, internet).
- [ ] `status` goes queued, running, then succeeded; a job exit code of 1 under a platform "complete" is `failed`; 124 is `timed_out`; a deleted job is `unknown`.
- [ ] `logs` returns the job lines in order, without platform noise; `follow=True` ends at `[gpr] done`.
- [ ] `pull` writes `_gpr/result.json` and the outputs, and releases remote resources.
- [ ] `cancel` twice does not raise.
- [ ] An expired sign-in in the middle of a run gives `BackendError(kind="auth")`.
- [ ] Secret values never appear in errors, logs, the `RemoteRef` or files the adapter writes.
- [ ] The adapter satisfies `isinstance(adapter, Backend)`.

## 5. Live tests

Live tests use a real account and real quota or money. Put them in `tests/live/test_<name>_live.py`:

```python
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("GPU_RICH_LIVE") != "1", reason="set GPU_RICH_LIVE=1"),
]
```

- Run them by hand: `GPU_RICH_LIVE=1 uv run --group dev pytest tests/live/test_<name>_live.py -m live -x -s`.
- They never run in CI. The default `addopts` in `pyproject.toml` already deselects the `live` marker.
- Keep each job short (one or two minutes). Use throwaway names. Delete every remote resource in a `finally` block, also when the test fails.

## 6. Cost safety

A paid backend must make surprise costs impossible:

- [ ] Paid offers have `free=False`. The router then refuses them unless the user passes `--allow-paid` or `--budget`.
- [ ] Every job has a hard time limit on the platform side, not only in the runner.
- [ ] Machines that bill while idle (VMs, sessions) always get an auto-stop or auto-delete.
- [ ] `cancel` and the release after `pull` stop billing. Test it live once and note the result in the spike findings.
- [ ] Report the cost when the platform gives it, but never block on it.
- [ ] Respect the platform terms: one account, no keep-alive tricks, no tunnels, no serving.

## 7. Register the backend

1. Add the name to `_NAMES` (router preference order) and the module and class to `_CLASSES` in `src/gpu_rich/backends/__init__.py`. Free backends go before paid ones.
2. When the SDK is optional, add an extra in `pyproject.toml` (`[project.optional-dependencies]`) and add it to the `dev` group for the fake tests.
3. Add a section to `skills/gpu-rich/references/backends.md`: what it is good for, limits, price, traps from the spike, and whether a real run verified it.
4. Add a row to the status table in `README.md`. Write "built from documentation, not yet run" until a live test passed.
5. Run `uv run --group dev pytest` and check `gpu-rich doctor` shows the new backend with a useful `fix`.
