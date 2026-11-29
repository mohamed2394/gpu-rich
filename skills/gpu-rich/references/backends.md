# Backends

Use `--backend NAME` (or `-b NAME`) on `plan` and `run` to force one backend. Without it, the router tries the backends in the order of `defaults.backends` in `~/.gpu-rich/config.toml`, else in this order: kaggle, colab, modal, hf, brev, then each `ssh:<host>`. `local` is used only when you name it.

Run `gpu-rich --json backends` to see the machines (`offers[]`) each ready backend gives: `gpu`, `gpu_count`, `vram_gb`, `max_hours`, `usd_per_hour`, `free`. An offer's `max_hours` is the platform's longest job, not your job's time limit.

| Backend | Cost | Verified by a real run |
|---|---|---|
| `kaggle` | free, weekly quota | yes (phase 0 spike and live test) |
| `colab` | free when a GPU is available; uses compute units when the account has them | yes (phase 0 spike) |
| `modal` | paid, monthly credits | yes (phase 0 spike) |
| `hf` | paid | no, built from documentation |
| `brev` | paid | no, built from documentation |
| `ssh:<host>` | the user's own machine | depends on the host |
| `local` | this machine | yes |

## kaggle

Good for: most student jobs. Free T4 x2 (15 GB VRAM per GPU), or CPU.

- Two GPUs: a script that uses multi-GPU helpers (`Trainer`, `accelerate`, `DataParallel`) uses both T4s. That doubles the effective batch size. Pass `--env CUDA_VISIBLE_DEVICES=0` to `run` when you want one GPU.
- Outputs come back whole: a 255 MB model came back fine in a test. Keep outputs under a few GB, and save adapters rather than full models when you can.
- After the run, `_gpr/kaggle_raw_log.json` holds Kaggle's own log next to `_gpr/log.txt`.
- A free run reports `cost_usd: 0`.

- Quota: 30 GPU hours each week. `doctor` shows `quota.remaining` in hours and `resets_at`. The router refuses a job whose `max_hours` is larger than the hours left.
- Longest job: 12 hours.
- Queue: the spike saw 8 seconds twice and more than 10 minutes once. Always pass `--queue-timeout` to `wait`. After a `queue_timeout`, run the same command again first: a fresh submission often starts in seconds.
- Each run gets its own private kernel. `cancel` deletes that kernel, which stops the GPU at once. After a cancel, the logs and outputs that were not saved before are gone, and `status` cannot ask Kaggle about the run any more.
- The job has internet access.
- Secrets: not supported yet. A job that declares `secrets` fails on Kaggle with exit code 2. Use a public model, or another backend.
- Size limit: the whole bundle (script plus `include` files) must stay under about 1.5 MB. Download data sets inside the job.
- GPU names: only `T4` and `none`. Any other `gpu` value is refused.
- Sign-in fix: create a token at kaggle.com > Settings > API and save it to `~/.kaggle/access_token`. The account needs phone verification for GPU use.

## colab

Good for: a second free GPU when Kaggle is full or slow.

- Works on Linux and macOS only, because the official Colab CLI does not support Windows. On Windows, suggest WSL.
- A T4 is ready in 4 to 6 seconds when one is free. When no GPU is free, allocation can hang for 95 to 195 seconds and then fail.
- Free sessions last at most 12 hours. Free GPU availability is not guaranteed.
- Cost: when the account has paid compute units, every run uses them (about 1.24 units per hour on a T4). The balance shown by Colab lags behind, so it is not a per-run meter. Treat Colab as paid when the user has units, and say so.
- A detached job runs as a background process. How long Colab keeps an idle kernel alive is not tested beyond a few minutes. Prefer Kaggle for runs longer than one hour.
- Secrets travel as a file that the runner deletes. Never pass a secret with `--env`: Colab writes `--env` values into a local history file in clear text.
- Outputs come back as one tar file. Keep outputs small (no full model checkpoints when an adapter is enough).
- Sign-in: the user installs the Colab CLI and signs in once in a terminal. You never handle the sign-in.

## modal

Good for: reliable GPUs and short paid runs. Never use it without the user's permission (see the money rules).

- The Starter plan gives 30 USD of credits each month. GPU use needs a payment method on file.
- No API reports the credits left. `quota` is unknown, so the router needs `--allow-paid` or `--budget`.
- One Sandbox per run. A T4 starts in 3 to 5 seconds. `cancel` takes under 1 second.
- T4 price: about 0.59 USD per hour. The run cost is known about one minute after the run ends.
- Logs stay for 1 day on the Starter plan. Pull outputs soon after a run.
- Exit code 137 means the run was stopped (cancel, kill, or probably out of system memory).
- Sign-in fix: `modal token new` in the user's terminal.

## hf

Hugging Face Jobs. Paid from the first minute. `doctor` reports `ok: false` with "signed in, but this account cannot pay for Jobs" when the account has no payment method or credit; show its `fix` to the user. T4-small costs about 0.40 USD per hour, A10G-small about 1.00 USD per hour. Built from the documentation and not yet verified by a real run. Use it only when the user asks for it and allows paid compute. Report every surprise to the user.

## brev

NVIDIA Brev GPU machines. Paid with prepaid credits. L4 about 0.17 USD per hour, T4 about 0.40 USD per hour (estimates from the pricing page). A forgotten machine keeps billing, so always `cancel` or let the run end. Built from the documentation and not yet verified by a real run. Use it only when the user asks for it and allows paid compute.

## ssh:<host>

A machine the user already has: a lab server, a university GPU box, a rented machine. The user adds it to `~/.gpu-rich/config.toml`:

```toml
[ssh.hosts.lab]
host = "gpu.lab.example.edu"
user = "me"
gpu = "RTX 3090"
vram_gb = 24
```

Then the backend name is `ssh:lab`. It costs nothing through gpu-rich. Respect the rules of the machine's owner (shared GPUs, quotas, queue systems).

## local

Runs the bundle on this machine. Use it for a short smoke test before a remote run: `gpu-rich --json run train.py --backend local --gpu none --detach -- --max-steps 2`. Pass `--gpu none` on a machine without an NVIDIA GPU (for example a Mac), and leave it out on a machine with one: the router refuses a CPU-only job on a GPU machine and a GPU job on a CPU machine. Dependencies are installed with `uv`, so `uv` must be on PATH. Do not use it for real training unless the user asks.
