# Troubleshooting

## Two kinds of failure

In both kinds, read `error.error_class` and `error.hint`. These two fields are always there.

1. The command failed. stdout holds `{"error": {"error_class", "hint", "kind", "message", "fix"}}` and the exit code is 2, 3, 4 or 5. No run started, or the command could not reach the run. `error_class` equals `kind`. `message` and `fix` are extra detail.
2. The run failed. The command worked, stdout holds a run, `state` is `failed`, `timed_out` or `cancelled`, and `wait` exits with 1. The run's `error` has only `error_class` and `hint`.

| Exit | `error.error_class` (= `kind`) | Meaning | What to do |
|---|---|---|---|
| 2 | `usage` | Wrong flag, missing file, bad header, unknown run id, secret not exported, Kaggle refused secrets. | Read `message`. Fix the command or the file. |
| 3 | `auth` | Not signed in, or the token expired. `doctor` also exits 3 when no remote backend is ready. | Show `fix` to the user. The user signs in. |
| 4 | `quota` | No backend can run the job now: quota used up, job too long, paid backend not allowed. | Read `candidates[].reason` from `plan`. Shorten `max_hours`, try later, or ask the user about another backend. |
| 5 | `platform` | The platform answered with an error. | Run the same command once more. Then try another backend. |

## Error classes of a failed run

The class comes from the last log lines and the exit code.

### out_of_memory

The GPU ran out of memory (`CUDA out of memory`, `OutOfMemoryError`). Apply the first change that fits, then run again:

1. Halve `per_device_train_batch_size` and double `gradient_accumulation_steps`. The effective batch stays the same.
2. Turn on gradient checkpointing: `gradient_checkpointing=True` in `TrainingArguments`, or `model.gradient_checkpointing_enable()`.
3. Shorten the maximum sequence length (`max_seq_length`, `max_length`, `max_source_length`). 512 instead of 2048 saves a lot.
4. Use half precision: `fp16=True` on a T4. A T4 has no bf16 support.
5. Load the model in 4-bit and train a LoRA adapter (QLoRA), see below.
6. Use a smaller model.

Make one or two changes at a time, and write them down in your reply, so the user sees what changed.

### missing_dependency

`ModuleNotFoundError`, a failed install (exit code 97), or packages that do not fit together. Add the package to `dependencies`. The pip name can differ from the import name (`import cv2` needs `opencv-python-headless`, `import sklearn` needs `scikit-learn`). When the install fails, read the log for the package that failed and pin versions that work together. Do not pin `torch`: the platform image already has a CUDA build.

### missing_secret

`401 Client Error`, `GatedRepoError`, or a login prompt. Choose in this order:

1. Use a public model or data set that does the same job (for example an ungated copy).
2. Declare `secrets = ["HF_TOKEN"]`, read `os.environ["HF_TOKEN"]` in the job, ask the user to export the variable in their shell, and run on a backend that accepts secrets (not Kaggle, for now).

Remove `notebook_login()` and `huggingface-cli login` from the job in both cases.

### timeout

The job reached `max_hours` (exit code 124). Lower `max_steps` or `num_train_epochs`, train on a subset, or raise `max_hours` when the quota allows it. Resume from the last checkpoint under `outputs/` when there is one.

### queue_timeout

The run stayed `queued` too long and was cancelled. The platform had no free machine at that moment.

1. Run the same command again first. Free queues stall, and a fresh submission often starts in seconds.
2. When it stalls again, run with another backend (`--backend colab`), or try the same backend later. Do not retry in a tight loop.

- Detached runs: `gpu-rich --json wait RUN_ID --timeout 300 --queue-timeout 300` cancels a run still queued at the end of the call.
- Attached runs (`run` without `--detach`, with `--queue-timeout`): `run --requeue N` (default 2) submits again to the same backend N times when its queue stalls, before it tries the next backend.

### disk_full

`No space left on device`. Set `save_total_limit=1`, save only the LoRA adapter instead of the full model, stream the data set (`streaming=True`), and delete caches you do not need during the run.

### missing_file

`FileNotFoundError`. Add the file or folder to `include`, check that the path is relative to the script folder, or download the data inside the job.

### platform

The platform or the runner failed before the job finished (exit code 98 or unknown), or the platform lost the run. Read the full log with `gpu-rich --json logs RUN_ID`. Run once more. When it fails again, try another backend and tell the user.

### job_failed

The job exited with a non-zero code for another reason. Read the traceback in `last_lines`, or the full log. Fix the code. Run a short smoke test (fewer steps) before the full run again.

### cancelled

Someone ran `cancel`. Nothing to fix.

## Reading logs

- `last_lines` in the run JSON holds the newest 20 non-empty lines.
- `gpu-rich --json logs RUN_ID --tail 200` gives more as `lines`.
- After the run, `gpu-rich-runs/<run_id>/_gpr/` holds the runner files: `log.txt` (the full log, when the platform still had it), `result.json` (`error`, `phase`, `exit_code`), `exit_code` (the job's exit code as plain text), `executed.ipynb` for a notebook, and on Kaggle `kaggle_raw_log.json` (the platform's raw log, useful when `log.txt` is short).
- Lines that start with `[gpr]` come from the runner: `phase=deps` (installing), `phase=run` (your job runs), `phase=collect` (copying outputs), `exit_code=N`, `done`. A run that fails in `phase=deps` is a dependency problem, not a code problem.

Runner exit codes: 0 success, 1 or other job errors, 97 dependency install failed, 98 runner error, 124 time limit, 130 and 143 stopped by a signal.

## Sizing a model for a 16 GB T4

A T4 has about 15 GB of usable memory, no bf16, and is slow. Kaggle gives two T4s. A plain PyTorch loop uses one. A script with multi-GPU helpers (`Trainer`, `accelerate`, `DataParallel`) uses both, so the effective batch size doubles and the step count halves. When you want one GPU, pass `--env CUDA_VISIBLE_DEVICES=0` to `run`.

### Library mismatch on a third-party notebook

A catalog recipe can fail on the first run even at portability 1.00: the platform image has other library versions than the author had. In a usability test, such a recipe failed on Kaggle because of a version mismatch. Expect one or two fix rounds: read the traceback, pin the packages it names in `dependencies`, run a short test again.

These are ROUGH rules of thumb. Real use depends on sequence length, batch size, optimizer and framework. Always test with a few steps first.

| Setup | Rough GPU memory |
|---|---|
| Inference in fp16 | about 2 GB per billion parameters, plus activations |
| Full fine-tuning with AdamW in mixed precision | about 16 GB per billion parameters |
| LoRA on an fp16 base model | about 2 GB per billion parameters, plus activations |
| QLoRA (4-bit base model plus LoRA) | about 0.7 GB per billion parameters, plus activations |

So on one T4, roughly:

- Full fine-tuning: models up to about 0.5 billion parameters (BERT, T5-base, Whisper small, small vision models).
- LoRA in fp16: models up to about 3 billion parameters with short sequences.
- QLoRA: models up to about 8 billion parameters with a sequence length of 1024 or less and batch size 1 or 2.

### 4-bit loading (QLoRA)

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                          target_modules="all-linear"))
```

Add `bitsandbytes`, `peft` and `accelerate` to `dependencies`. Use `compute_dtype=torch.float16` on a T4, not bfloat16.

### Batch size and gradient accumulation

Start with `per_device_train_batch_size=1` or `2` and `gradient_accumulation_steps=8` or `16`. Raise the batch size only after one run succeeds and the log shows memory to spare. The effective batch size is the batch size times the accumulation steps.

### Sequence length

Memory for activations grows with the sequence length (and faster than linear for attention without flash attention, which a T4 does not support well). Check the length of your data first, and cut to the length most examples need.
