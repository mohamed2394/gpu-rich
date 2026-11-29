# Job format

A job is one `.py` script or one `.ipynb` notebook, plus the files it names in `include`. The settings come from three places. Flags win over the file, and the file wins over the defaults.

## The script header (PEP 723)

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers>=4.46", "datasets", "peft", "bitsandbytes"]
#
# [tool.gpu-rich]
# gpu = "T4"
# min_vram_gb = 14
# max_hours = 2
# outputs = ["outputs"]
# include = ["data/train.jsonl", "configs"]
# secrets = ["HF_TOKEN"]
# env = { WANDB_MODE = "disabled" }
# ///
```

- The block starts with `# /// script` and ends with `# ///`. Every line in between starts with `#`. The content is TOML.
- Only one `# /// script` block is allowed in a file.
- `dependencies` are pip requirement strings. The runner installs them on the remote machine before the job starts. Pin versions when two packages must match.
- The same file still runs with plain `uv run train.py`. Tools that do not know `[tool.gpu-rich]` ignore it.

## Keys of `[tool.gpu-rich]`

Any other key is an error (exit code 2).

| Key | Type | Default | Meaning | Flag on `run` |
|---|---|---|---|---|
| `gpu` | string | any GPU | GPU name, for example `"T4"`. `"none"` or `"cpu"` asks for CPU only. | `--gpu` |
| `min_vram_gb` | number | none | Backends with less VRAM per GPU are skipped. | none |
| `max_hours` | number | `1` | Time limit. The runner stops the job at this time (exit code 124, state `timed_out`). Must be greater than 0. | `--hours` |
| `outputs` | list of paths | `["outputs"]` | Files or folders to bring back, relative to the script folder. | `--output` / `-o`, repeatable |
| `include` | list of paths | `[]` | Extra files or folders to send with the job, relative to the script folder. | `--include`, repeatable |
| `secrets` | list of names | `[]` | Names of environment variables to pass as secrets. | `--secret`, repeatable |
| `env` | table | `{}` | Plain environment variables. Not for secrets. | `--env KEY=VALUE`, repeatable |

`plan` takes only `--backend`, `--gpu`, `--hours`, `--allow-paid` and `--budget`. The other keys come from the file.

## Paths

- The job runs with the script folder as its working directory. Use relative paths: `data/train.jsonl`, `outputs/model`.
- Paths in `outputs` and `include` must stay below the script folder. Absolute paths and `..` are refused.
- Symlinks that point outside the script folder are refused.
- The whole bundle may hold at most 20 MB. The Kaggle backend allows only about 1.5 MB. Download big data sets inside the job, for example with `datasets.load_dataset`.
- The runner also sets `GPU_RICH_OUTPUT_DIR` (a folder that comes back) and `GPU_RICH_RUN_ID`. Writing to `outputs/` is simpler and works the same.
- Outputs are copied after the job ends, also after a failure, so partial results and checkpoints survive.

## Secrets and environment

- Put only the NAME of a secret in the file. The value comes from the user's environment when they run `gpu-rich run`. When a declared secret is not set, `run` stops with exit code 2 and the fix `export NAME=... before the command`.
- Ask the user to export the variable in their own shell. Never ask for the value in the chat. Never print a secret in the job.
- The runner masks secret values in the log, but do not rely on it.
- The Kaggle backend does not accept secrets yet. A job with secrets must run on another backend.
- `env` and `--env` values are plain text. They can end up in logs and history files.

## Script arguments

Put arguments for the script after `--`:

```bash
gpu-rich --json run train.py --detach -- --epochs 3 --lr 2e-4
```

For a notebook, the arguments go to papermill. Pass parameters as `-p NAME VALUE`, and tag one cell `parameters` in the notebook.

## Notebooks

A notebook keeps its settings in the notebook metadata under the key `gpu-rich`. It accepts the same keys as `[tool.gpu-rich]`, plus `dependencies`:

```json
{
  "metadata": {
    "gpu-rich": {
      "gpu": "T4",
      "max_hours": 2,
      "dependencies": ["transformers", "datasets"],
      "outputs": ["outputs"]
    }
  }
}
```

Edit the metadata with a short Python script that uses `json`, or pass the values as flags on `run`.

- The runner executes the notebook with papermill. It stops at the first cell that raises. The executed notebook comes back as `_gpr/executed.ipynb`.
- `%pip install` cells work, but `dependencies` in the metadata are faster and are installed before the first cell.
- Remove or replace before you run:
  - `from google.colab import drive` and `drive.mount(...)`: download the data in the notebook instead.
  - `files.upload()` and `files.download()`: use `include` and `outputs`.
  - `notebook_login()`, `login()`, `wandb.login()`: use public models, or a secret read from `os.environ`.
  - `input()`, `getpass()`, ipywidgets and progress widgets that wait for a click.
  - `/content/...` paths: use relative paths.
  - `!nvidia-smi` is fine. Shell cells that start servers, tunnels or UIs are not allowed.
- Set the report target of trainers to none (`report_to="none"`) unless the user set up a tracker.

## A good job, in short

- It ends on its own and its exit code is 0 only when it worked.
- It prints a progress line every few steps with `flush=True`.
- It writes metrics to `outputs/metrics.json` and the model or adapter under `outputs/`.
- It saves a checkpoint every few hundred steps and keeps only the newest one or two.
- It never waits for keyboard input and never contains a token.
