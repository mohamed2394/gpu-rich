# JSON contract

Copied from the code in `src/gpu_rich/cli.py`, `models.py`, `router.py`, `output.py` and `bootstrap/runner.py`. Field names change only with a schema bump.

## General rules

- `--json` goes before the command: `gpu-rich --json COMMAND ...`.
- stdout holds exactly one JSON document, pretty-printed. Progress messages go to stderr. `--quiet` (`-q`) silences them.
- Times are ISO 8601 strings in UTC. Unknown values are `null`.

## Exit codes

| Code | Name | When |
|---|---|---|
| 0 | ok | The command worked. For `run`, `wait` and `status`: the run succeeded or is still `queued` or `running`. |
| 1 | run failed | `run` or `wait`: the run ended as `failed`, `timed_out` or `cancelled`. |
| 2 | usage | Wrong flags, missing file, bad header, unknown run id, missing secret, a backend refused the job shape. |
| 3 | auth | Sign-in problem. `doctor` also exits 3 when no backend other than `local` is ready. |
| 4 | quota | No backend can run the job: `plan` found none, or `run` found none. |
| 5 | platform | The platform returned an error. |

## Command error

When a command fails (exit 2 to 5), stdout holds:

```json
{"error": {"error_class": "usage", "hint": "File not found: train.py", "kind": "usage",
           "message": "File not found: train.py", "fix": null}}
```

Read `error.error_class` and `error.hint`. A run object's `error` has the same two fields, so one reader handles both. `error_class` equals `kind` here (`usage`, `auth`, `quota` or `platform`). `hint` is `fix` when there is one, else `message`. `kind`, `message` and `fix` are extra detail on command errors only.

A run object always has `run_id`. A command error has only the `error` key.

## version

`gpu-rich --version` prints the version, for example `0.0.3`, and exits. `gpu-rich --json --version` gives `{"version": "0.0.3"}`.

## doctor

```json
{
  "backends": [
    {
      "backend": "kaggle",
      "ok": true,
      "account": "student123",
      "detail": "Signed in to Kaggle as student123.",
      "fix": null,
      "quota": {"unit": "hours", "used": 1.2, "total": 30.0, "remaining": 28.8, "resets_at": "2026-12-05T00:00:00Z"}
    },
    {"backend": "colab", "ok": false, "account": null, "detail": "...", "fix": "...", "quota": null}
  ]
}
```

- One row per backend: kaggle, colab, modal, hf, brev, local, and one `ssh:<host>` per configured host.
- `quota.unit` is `hours`, `usd` or `compute_units`. `quota` is `null` when the backend is not ready or reports no quota.

## backends

```json
{
  "backends": [
    {
      "backend": "kaggle",
      "ready": true,
      "offers": [
        {"backend": "kaggle", "gpu": "T4", "gpu_count": 2, "vram_gb": 15.0, "max_hours": 12.0,
         "usd_per_hour": 0.0, "free": true, "accelerator_id": "NvidiaTeslaT4", "note": null}
      ],
      "quota": {"unit": "hours", "used": 1.2, "total": 30.0, "remaining": 28.8, "resets_at": "..."}
    },
    {"backend": "modal", "ready": false, "offers": [], "quota": null}
  ]
}
```

`vram_gb` is per GPU. `max_hours` is the platform's longest job, not the time limit of your job. A row may carry `detail` when the backend raised an error.

## plan

```json
{
  "chosen": "kaggle",
  "reason": "kaggle: T4 x2, free, 28.8 hours left",
  "candidates": [
    {
      "backend": "kaggle",
      "ok": true,
      "reason": "T4 x2, free, 28.8 hours left",
      "offer": {"backend": "kaggle", "gpu": "T4", "gpu_count": 2, "vram_gb": 15.0, "max_hours": 12.0,
                "usd_per_hour": 0.0, "free": true, "accelerator_id": "NvidiaTeslaT4", "note": null},
      "quota": {"unit": "hours", "used": 1.2, "total": 30.0, "remaining": 28.8, "resets_at": "..."},
      "est_cost_usd": 0.0
    },
    {"backend": "modal", "ok": false, "reason": "paid (about $1.18 for this run); pass --allow-paid or --budget",
     "offer": {"...": "..."}, "quota": null, "est_cost_usd": 1.18}
  ]
}
```

- Usable candidates come first, sorted by cost, then by preference order. `chosen` is the first usable one, or `null` (exit code 4).
- `offer.max_hours` is the platform's limit. The job's own limit is its `max_hours` setting.
- `est_cost_usd` is the offer price times the job's `max_hours`, so it is an upper bound. It is `0.0` for free offers and `null` when the backend was not evaluated that far.

## The run object: run, status RUN_ID, wait, cancel

```json
{
  "run_id": "r-7f3a9c",
  "target": "train.py",
  "backend": "kaggle",
  "gpu": "T4 x2",
  "state": "failed",
  "exit_code": 1,
  "created_at": "2026-11-29T10:12:00Z",
  "updated_at": "2026-11-29T10:27:12Z",
  "started_at": "2026-11-29T10:12:09Z",
  "ended_at": "2026-11-29T10:27:12Z",
  "cost_usd": null,
  "error": {"error_class": "out_of_memory", "hint": "The GPU ran out of memory. Lower the batch size, ..."},
  "outputs_dir": "/home/me/project/gpu-rich-runs/r-7f3a9c",
  "cancel_requested": false,
  "last_lines": ["torch.OutOfMemoryError: CUDA out of memory. Tried to allocate ..."],
  "url": "https://www.kaggle.com/code/student123/gpr-r-7f3a9c"
}
```

- `state`: `queued`, `running`, `succeeded`, `failed`, `cancelled`, `timed_out`. (`unknown` exists inside the tool, but a run the platform lost is reported as `failed` with class `platform`.)
- `exit_code`: the job's own exit code when known, else `null`.
- `error`: `null` unless the run ended without success. `error_class` is one of `out_of_memory`, `missing_dependency`, `missing_secret`, `disk_full`, `missing_file`, `timeout`, `queue_timeout`, `platform`, `job_failed`, `cancelled`.
- `last_lines`: the newest non-empty log lines, at most 20.
- `outputs_dir`: the local folder after an automatic or manual pull, else `null`.
- `url`: the platform page of the run, or `null`.
- `cost_usd`: `0` for a run on a free offer. `null` means unknown, for example a paid backend before its billing data arrives.

`run` without `--detach` follows the run and prints the run object at the end. `cancel` on a finished run prints the run object unchanged and exits 0.

## status without a run id

`{"runs": [RUN, RUN, ...]}` with the 15 most recent runs, newest first. Each item is a run object.

## logs

`{"run_id": "r-...", "lines": ["...", "..."]}`. `--tail N` keeps the last N lines. `--follow` is ignored with `--json`.

## pull

The run object plus `files`: paths relative to `outputs_dir`.

```json
{"run_id": "r-...", "state": "succeeded", "outputs_dir": "/.../gpu-rich-runs/r-...",
 "files": ["_gpr/exit_code", "_gpr/log.txt", "_gpr/result.json", "outputs/metrics.json"], "...": "..."}
```

Files under `_gpr/`: `result.json` (below), `exit_code` (the job's exit code as plain text), `log.txt` (the full log, when the platform still has it), `executed.ipynb` for a notebook job, and on Kaggle `kaggle_raw_log.json` (the platform's raw log). Everything under `outputs/` comes back whole, so keep it under a few GB.

`pull -o DIR` downloads into another folder.

## _gpr/result.json (written by the runner on the remote machine)

```json
{
  "schema": 1,
  "run_id": "r-...",
  "kind": "script",
  "exit_code": 0,
  "phase": "done",
  "timed_out": false,
  "started_at": "2026-11-29T10:12:10Z",
  "ended_at": "2026-11-29T10:27:01Z",
  "duration_s": 891.2,
  "outputs": ["outputs/metrics.json", "outputs/adapter/adapter_model.safetensors"],
  "python": "3.11.13",
  "gpus": [{"name": "Tesla T4", "memory_mb": 15360}],
  "error": null
}
```

- `phase` is where the job stopped: `deps`, `run`, `collect`, or `done` after a full success.
- `error` is a short text, or `null`.
- Runner exit codes: 97 dependency install failed, 98 runner error, 124 time limit, 130 and 143 stopped by a signal.

## search

`{"query", "filters", "count", "catalog_built_at", "results": [...]}`. Each result is compact by default: `id`, `title`, `summary` (at most 200 characters), `kind`, `trains`, `tasks`, `frameworks`, `models` (first 3), `min_vram_gb`, `vram_source`, `portability`, `blockers`, `needs_secrets`, `licence`, `url`, `kaggle_url`, `score`, and `vram_fit` when `--max-vram` is given. `search --full` gives every field. `show ID` gives every field of one entry plus `run_command`.

## skills

- `skills install`: `{"skill", "source", "origin", "scope", "installed": [{"path", "agents", "action", "fallback"}], "notes": []}`. `action` is `written`, `replaced` or `unchanged`.
- `skills path`: `{"skill", "path", "origin"}`. `origin` is `package` or `checkout`.
- `skills show`: `{"skill", "path", "origin", "files", "content"}`.
