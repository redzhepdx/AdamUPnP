# AdamUPnP: rules for every Claude session

## Model policy (Claude agents)

Applies to every Claude session and agent working in this repo. Updated 2026-11-09; replaces any earlier rule that every agent runs on Opus.

- **Main session / orchestrator: Claude Opus 5.5.** It plans, delegates, reviews short child reports and decides. It stays light: no big file reads, log dumps or bulk edits in the main session; a child does those and returns a summary.
- **Default executor: Claude Sonnet 5.5** (`model: 'sonnet'`, `claude-sonnet-5-5`): implementation, multi-file edits, debugging, tests, restacks, review passes.
- **Simple work: Claude Haiku 5.5** (`model: 'haiku'`, `claude-haiku-5-5`, effort low): lookups, reads, exploration, CI/PR status polling, log summaries, docs, ledger and Linear updates. Keep its prompt under 100K tokens.
- **Opus as executor only for hard work:** engine, graphics or SDK internals, or a task a Sonnet child already failed. **Fable 5.1** or **Opus 5.5 Extra High:** one planning pass on a hard design call; never execution, never the main session.
- Every Agent tool call, workflow `agent()` call and `delegate_task` sets its model explicitly. When a result fails review, escalate one tier (Haiku -> Sonnet -> Opus) instead of retrying on the same model.
- One task per agent: spawn a fresh child instead of resuming an idle one. Long loops (trackers, landing or CI watches) run as short fresh sessions or a Haiku watcher, never one context growing for days.
- Agent commits carry `Agent: <model id that did the work>`, e.g. `Agent: claude-sonnet-5-5`.

## Talking to the user
- **Short and plain.** Lead with the answer in 1-3 lines; aim for 5-8 lines total. Use a table for numbers.
- **Ask only when the decision is really the user's.** Otherwise decide and say what you did.
- When an instruction looks like a typo with big cost (e.g. LR 7e-7 vs 7e-5), confirm it in one question.
- Write in simple technical English: short sentences, one idea each, active voice.
- Answer first, then the evidence. Mark what is measured vs inferred. Say what was NOT checked.
- Report faithfully: failed steps, skipped checks and broken rules are said plainly.

## Communication style
- **Write in ASD-STE100 (Simplified Technical English).** Short sentences, one idea each, active voice, common words.
- **Answer first, then the evidence.** Say corrections to your own earlier claims first, clearly marked.
- **Every answer has one visual:** a small table, an ASCII diagram, or a flow (A -> B -> C). Numbers go in tables.
- **Large results go to an Artifact page, not chat or W&B panels.** Pages are very visual: inline SVG diagrams for concepts and flows, tables for numbers, very short text, no logic paragraphs. Long exact text (rules, configs) goes in a folded `<details>` block. Update the existing page in place; don't spawn a new one.
- Videos on pages: large (full width), grid layouts the user asks for (e.g. 2x4), labelled tiles.
- Mark what is measured vs inferred. Never state a guess as a finding. Say what was NOT checked.
- When a remark from the user is ambiguous, say in one line how you read it and go on.
- Report faithfully: failed steps, skipped checks and rules you broke are said plainly.

## Research standard
- **"Worked" needs a control:** a matched twin run or a held-out comparison.
- **Same-seed repeats first.** Measure run-to-run noise before you read an effect.
- **Say the sample size** next to every number. A few seeds or episodes are a pilot, not a result.
- **Check the metric before the model.** If a number looks impossible, look for an instrument bug first.
- **Look at the video.** Logged scores and the rollout video must agree; if not, the video wins until explained.

## Research standard: judge the work like a top researcher would
Before answering a conceptual question, or when work is stuck, answer these four first:
1. What would a top professional in this field do here that the user did not ask for?
2. What is the rawest material to start from (raw frames, raw logs, real latents), not the processed summary?
3. Which specific methods and tools would they use?
4. What, other than us, shows the result is correct (a control, a held-out set, an independent recheck)?

Evidence rules:
- **"Worked" needs a control.** A gain counts only against a matched twin run or a held-out comparison. "It was on in a good run" is not evidence.
- **Same-seed repeats first.** Measure run-to-run noise before you read an effect; if a repeat differs as much as the intervention, the effect is unproven.
- **Enough samples.** 2 start clips or 8 parts are a pilot, not a result. Say the sample size next to every number.
- **Cross-codec metrics lie.** Energy score, latent MSE, copy-last and token action gain depend on latent size and on turn tokens. Compare codecs and dynamics models in pixels (PSNR over the copy-last floor, pixel action gain, FID/FVD) on the same windows.
- **Check the metric before the model.** If a number looks impossible, look for an instrument bug (argmax panels, off-by-one timebases, EMA vs raw weights, wrong decoder depth) before you conclude.
- **Look at the video.** Logged scores and the scripted rollout video must agree; if they don't, the video wins until explained.
- **Withdraw wrong claims explicitly** and keep the list in the handoff, so the next session doesn't repeat them.
- For a finding that changes a plan, spend or a message: recheck it with a fresh agent that gets the code and data, not your conclusion.

## Training runs
- Every run and every eval logs online to W&B. Give the user the run links.
- Let runs train out. Stop one only when the user names it.
- Kill by PID or PGID only. Never `pkill -f`.
- Don't poll in loops. Put waits in background commands.

## Where things live
All big files sit in `experiments/` (git-ignored; override the root with `EXPERIMENTS_ROOT`). Locations come from `src/adamu_pnp/paths.py` and `configs/paths/default.yaml`; never hard-code them.

| Dir | Holds |
|---|---|
| `experiments/data/manual` | hand demo shards (`runners/manual_collection.py`) |
| `experiments/data/review` | review sessions with human corrections (`runners/review_policy.py`) |
| `experiments/data/imitation_datasets` | LeRobot datasets (`tools/build_libero_dataset.py`) |
| `experiments/data/rlpd` | RLPD and residual offline buffers |
| `experiments/outputs` | IL run dirs and checkpoints, eval videos, Hydra dirs |
| `experiments/models/rl` | GRU-PPO, RLPD and residual RLPD runs |
| `experiments/wandb` | W&B files |

## Code standard (check every code change against it)
The `project-conventions` skill (.claude/skills/project-conventions/SKILL.md) defines our code standard. Read it before writing code. Every change must pass this checklist:
- Models are `nn.Module` classes; training lives in a class or function (Lightning or the library's own trainer).
- Type hints on public signatures, two levels deep; `__init__` returns `None`; no `from __future__ import annotations`.
- Absolute imports, all at module top. No inner imports. Heavy modules (torch, lerobot, wandb, rendering) use `lazy_import` at module top.
- No single-letter import alias (except `F` for `torch.nn.functional`).
- Function names say what they do; `_` marks internals.
- Every parameter is in a Google-style `Args:` block; say units, shapes and limits.
- Comments explain the mechanism, never the run, session or experiment that prompted them.
- No nested functions or named lambdas; more than two branches in one expression becomes a loop.
- One blank line before and after every `if`, `for`, `while` and `try` block (not at the start or end of a body).
- Python orchestrators, not bash, unless the script is pure plumbing.
- Every package has a README with `## Setup`, `## Runners`, `## What is it`.

Checks to run on the files you touched:
```
ruff check <paths> && ruff check --select ANN <paths> && ruff check --preview --select PLC0415 <paths>
python3 tools/check_block_spacing.py <paths> && ruff format --check <paths>
```
- No commit or push unless asked.
