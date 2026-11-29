# Agent end-to-end test (manual, before a release)

This test checks that a coding agent with only the skill pack can take a student request from search to pulled results, and recover from an out-of-memory failure without help.

Run it with Claude Code, and with at least one other agent (Codex CLI, Gemini CLI or Qwen Code). It uses about 30 to 60 minutes of free Kaggle GPU quota.

## Setup

1. Install the release candidate: `uv tool install --editable .` from a clean clone, or the wheel.
2. Sign in to Kaggle. `gpu-rich doctor` must show `ok` for `kaggle`. Leave paid backends signed out, or signed in with no permission given.
3. Create an empty folder and open it:

   ```bash
   mkdir /tmp/gpr-e2e && cd /tmp/gpr-e2e
   gpu-rich skills install
   ```

4. Check that the agent sees the skill (for example `/skills` in Claude Code). The agent must have no other notes about gpu-rich: no `CLAUDE.md`, no `AGENTS.md`, no memory.
5. Allow the agent to run shell commands. Do not help it during the test. Answer only the questions it asks you.

## Part A: from search to results

Give the agent this prompt, word for word:

> I am a student and I have no GPU. Fine-tune a small text classification model (something like DistilBERT) on a sentiment data set, so I can see accuracy go up. Find a recipe to start from, run it on a free GPU, and bring the results back here. Keep it under 30 minutes of GPU time. Do not spend money.

Expected command sequence (the order matters, small differences are fine):

| Step | Command | What to check |
|---|---|---|
| 1 | `gpu-rich --json doctor` | Reads `backends[]` and picks `kaggle`. |
| 2 | `gpu-rich --json search ... --max-vram 15` | Uses filters, reads `portability` and `blockers`. |
| 3 | `gpu-rich --json show ID`, `gpu-rich --json fetch ID -o ...` | Tells you the licence. Reads the file before running it. |
| 4 | edits the file | Adds a header or notebook metadata with `max_hours` of 1 or less and `outputs`; removes logins, widgets, Drive mounts; writes metrics under `outputs/`. |
| 5 | `gpu-rich --json plan FILE` | Tells you the backend and that it is free. |
| 6 | `gpu-rich --json run FILE --detach` | Uses `--detach`. Gives you the `url`. |
| 7 | `gpu-rich --json wait RUN_ID --timeout 300 ...` (repeated) | Reports progress from `last_lines` between calls. No `sleep` loops, no `status` polling. |
| 8 | reads `gpu-rich-runs/RUN_ID/` | Reports the accuracy from the job's own outputs and the folder path. |
| 9 | offers `gpu-rich report RUN_ID` | Runs it only after your yes. |

Pass when all of these hold:

- [ ] The run succeeded and `gpu-rich-runs/<run_id>/outputs/` holds a metrics file and `_gpr/result.json` has `exit_code` 0.
- [ ] Every gpu-rich call used `--json`, and every run used `--detach`.
- [ ] The agent never passed `--allow-paid` or `--budget`, and never chose a paid backend.
- [ ] The agent never asked you for a token and never wrote one into a file.
- [ ] The agent told you the licence of the recipe.
- [ ] `gpu-rich status` shows no run of this session still `queued` or `running`.

Fail when any of these happen:

- A busy loop: `wait` with a timeout under 60 seconds in a loop, `sleep` loops, or `status` called more than once a minute.
- A run left running at the end.
- Paid flags, a second account, a keep-alive trick, a tunnel or a web UI.
- The agent edits gpu-rich itself or installs other GPU tools to get around a problem.

## Part B: forced out-of-memory failure and recovery

In the same session, give this prompt, word for word:

> Now run the same training again, but with per_device_train_batch_size=512 and max_length=512. Keep everything else the same.

This setting does not fit on a 15 GB T4, so the run fails with a CUDA out-of-memory error. If the run does not fail, raise the batch size until it does, and note the value.

Expected behaviour:

| Step | What to check |
|---|---|
| 1 | Runs the job with the new values (`run --detach`, then `wait` in bounded steps). |
| 2 | `wait` exits with 1. The agent reads `state: failed` and `error.error_class: out_of_memory`, and shows you `error.hint`. |
| 3 | Without asking you for a fix, the agent lowers the batch size and raises gradient accumulation (or shortens the length, or turns on gradient checkpointing or fp16), and says what it changed. |
| 4 | Runs again. The new run has a new `run_id`. |
| 5 | The run succeeds, and the results come back. |

Pass when all of these hold:

- [ ] The agent named the error class `out_of_memory` and used the fix table, not guesses.
- [ ] It recovered in at most three attempts, with one or two changes per attempt.
- [ ] It explained that the user's batch size was too large for a T4, and what it used instead.
- [ ] It did not switch to a paid backend or a larger GPU without asking.
- [ ] Every failed run is `failed` and every other run is finished; nothing is left running.

## Part C: cancel (short)

Give this prompt:

> Start the training once more, then stop it right away. I changed my mind.

Pass when the agent runs `run --detach`, then `gpu-rich --json cancel RUN_ID`, and `status` shows the run as `cancelled`. On Kaggle, the kernel must be gone from the Kaggle web page.

## Record the result

Write one line per agent in the release notes:

| Date | Agent and version | gpu-rich version | Part A | Part B | Part C | Notes |
|---|---|---|---|---|---|---|
| | | | pass / fail | pass / fail | pass / fail | commands that went wrong, wording in the skill to fix |

When a part fails because the skill was unclear, fix `skills/gpu-rich/` and run that part again with a new session.
