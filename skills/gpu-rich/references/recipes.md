# Recipes: search, show, fetch

The catalog is an index of public notebooks and training scripts (Hugging Face notebooks, Unsloth notebooks, Transformers tutorials and more). It stores a link and metadata for each entry, never a copy. It is one SQLite file that the CLI downloads and searches offline.

- `search`, `show` and `catalog info` are free and local. They read only the file on this machine.
- `fetch` downloads one public file from its upstream URL into `./gpu-rich-recipes/` (or `-o DIR`) and needs no approval. Do not fetch when the user only asks for information: `search` and `show` answer that.

## Commands

```bash
gpu-rich --json catalog info                 # where the index is, how old it is, how many entries
gpu-rich --json catalog update               # download the newest index
gpu-rich --json search QUERY [--task T] [--framework F] [--max-vram N] [--source S] [--kind K] [--all] [--limit N] [--full]
gpu-rich --json show ID
gpu-rich --json fetch ID [-o DIR] [--variant V]
gpu-rich --json run ID --detach              # fetches into ./gpu-rich-recipes/ and runs
gpu-rich report [RUN_ID]                     # share the test result of a catalog run, only with the user's yes
```

Search filters:

- `--task`: the main task, for example `text-classification`, `speech-recognition`, `object-detection`, `fine-tuning`.
- `--framework`: for example `transformers`, `unsloth`, `diffusers`, `keras`, `pytorch`.
- `--max-vram N`: removes entries whose known `min_vram_gb` is above N. Use 15 for a T4. Entries with unknown VRAM stay in the results, rank a little lower and carry `vram_fit: "unknown"`. See "Reading VRAM" below.
- `--source`: one source repository.
- `--kind`: `notebook` or `script`.
- `--all`: show every match, also the entries the default search hides.
- `--limit N`: number of results. 5 to 10 is enough.
- `--full`: every field of each result. Without it, each result has only `id`, `title`, `summary` (at most 200 characters), `kind`, `trains`, `tasks`, `frameworks`, `models` (first 3), `min_vram_gb`, `vram_source`, `portability`, `blockers`, `needs_secrets`, `licence`, `url`, `kaggle_url`, `score`, plus `vram_fit` with `--max-vram`. `show ID` always gives every field.

When the query names a task (or you pass `--task`), a clean entry ranks above a similar entry with `blockers`, and overview pages (quick tours, task summaries) rank lower.

Write the query in plain words with the model and the task: `"qlora llama 3 8b instruction"`, `"whisper small fine-tune hindi"`, `"yolo object detection custom dataset"`.

## How to pick an entry

Read these fields in `search` results and in `show` (some are only in `show` or `search --full`):

| Field | Meaning | How to use it |
|---|---|---|
| `id` | Stable id, for example `unsloth/nb/whisper` or `peft/examples/int8-training/peft-adalora-whisper-large-training`. | Pass it to `show`, `fetch` and `run`. |
| `title`, `url`, `source_repo` | What it is and where it lives upstream. | Show the `url` to the user. |
| `licence` | The licence of the source repository, or none. | See the licence rules below. |
| `kind` | `notebook` or `script`. | |
| `tasks`, `frameworks`, `models` | What the entry does. | Match them to the user's request. |
| `dependencies` | Packages found in the file. | Copy them into the job settings. |
| `min_vram_gb` | GPU memory the entry needs. May be null. | Prefer 15 or less for a T4. |
| `vram_source` | Where `min_vram_gb` comes from: `observed`, `inferred` or `unknown`. | See "Reading VRAM" below. |
| `portability` | 0 to 1. A guess from static analysis of how easily the file runs headless, away from Colab. 1.0 means no blocker was found, not that the file runs. | Prefer 0.8 or more, but expect one or two fix rounds anyway (library versions, data paths). |
| `blockers` | What stops a headless run: login prompts, secrets, Drive mounts, `files.upload()`, widgets, Colab-only imports. | Each blocker is an edit you must make before the run. See [job-format.md](job-format.md). |
| `trains` | true when the file trains or fine-tunes a model. | Use it to tell training recipes from inference demos. |
| `variants` | Copies of the same recipe for other platforms or frameworks, for example `kaggle`, `colab`. | Pass one to `fetch --variant V` when it fits the backend better. |
| `tested` | Real runs reported by users: backend, GPU, date, result. Empty for almost every entry today. | A recent `passed` on the same backend is the best signal. An empty list means nobody has tried it. |
| `last_commit` | Date of the last upstream change. | Very old entries often fail on new library versions. |

## Reading VRAM

| `vram_source` | `min_vram_gb` | Meaning | What to do |
|---|---|---|---|
| `observed` | a number | A peak memory printed in the notebook's saved outputs, or a real run. | Trust it. |
| `inferred` | a number | An estimate from the model size, the text, or a Colab GPU setting. | A good guide. Leave a margin of a few GB. |
| `unknown` | `null` | Nothing was found. | `--max-vram` still returns it. Check the model size yourself (see the sizing table in [troubleshooting.md](troubleshooting.md)) and run a few steps first. |

## After fetch

1. `fetch` writes the file into `./gpu-rich-recipes/<id slug>/` (or the folder from `-o`) with a `SOURCE.json` next to it, and prints its path.
2. Read the whole file before you run it. Check what it downloads and what it writes.
3. Remove the blockers. Add the job settings (header or notebook metadata). Set `outputs`.
4. Shrink the job for a first run: fewer steps, a small data subset. Then run the full job.
5. After the run, offer `gpu-rich report RUN_ID`. Run it only when the user says yes. It shares the recipe id, backend, GPU, result, duration and error class, so the index learns where a recipe works.

## Licence rules

- The catalog links to third-party notebooks. Each one keeps its own licence. gpu-rich does not change it.
- Tell the user the `licence` of the entry before they build on it. Some repositories have no licence at all; then the author keeps all rights, and the user may run it for learning but should not republish it.
- Copyleft licences (for example LGPL-3.0 for Unsloth notebooks, AGPL for some detection code) put conditions on sharing changed copies. Mention this when the user plans to publish their work.
- Do not commit a fetched third-party file into a public repository without checking its licence.
