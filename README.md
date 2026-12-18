# AdamUPnP

Tiny-object (22 mm hex nut) pick-and-place with ADAM-U in MuJoCo, using small imitation learning methods (Diffusion Policy, ACT, SmolVLA), human corrections and optional RL post-training (RLPD, residual RLPD).

## Successful policy demonstrations

Each clip shows the front, wrist and top cameras. The episode succeeds when the nut rests within 10 mm of the target after the hand lets go.

| Diffusion Policy + human corrections (225 demos) | Diffusion Policy (124 hand demos) | ACT (124 hand demos) |
|---|---|---|
| ![Diffusion Policy with corrections](media/diffusion_fixes_success_seed100000.gif) | ![Diffusion Policy](media/diffusion_success_seed100001.gif) | ![ACT](media/act_success_seed100001.gif) |
| seed 100000, 3.0 mm from the target | seed 100001, 3.5 mm from the target | seed 100001, 6.7 mm from the target |

### Residual RLPD on top of Diffusion Policy

Left: the frozen Diffusion Policy (+ corrections) alone. Right: the same policy plus the residual RLPD actor (10k env steps). Same seed and same render for both. The first 12 s are shown.

![Residual RLPD vs Diffusion Policy alone](media/residual_rlpd_vs_diffusion_seed600040.gif)

| seed | Diffusion Policy alone | Diffusion Policy + residual RLPD |
|---|---|---|
| 600040 | fail: time-out, 12.0 mm from the target | success in 7.5 s, 2.7 mm from the target |

This seed was picked because the base policy misses here. Over 100 validation seeds the gain is small: success 0.94 vs 0.93 (10 mm). See [docs/reproduction.md](docs/reproduction.md).

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are needed. Training uses a CUDA GPU. The simulator alone runs on the CPU.

```bash
git clone <this repo> AdamUPnP && cd AdamUPnP

# ADAM-U MuJoCo model (vendor repo, not changed; the scene is edited in code)
git clone https://github.com/pndbotics/pnd_mujoco
git -C pnd_mujoco checkout 84873eb3c4afd584d468864ba41527a1c14fb688

# all Python dependencies, from uv.lock
uv sync

# activate the environment; every command below runs in it
source .venv/bin/activate
```

All data, checkpoints and run outputs go to `experiments/` (git-ignored). Set `EXPERIMENTS_ROOT` to use another folder.

### Keys (`.env`)

Runs log to Weights & Biases. SmolVLA downloads its base model and tokenizer from the Hugging Face Hub. Put the keys in a `.env` file in the repo root (git-ignored):

```bash
cp .env.example .env
# then fill in:
# WANDB_API_KEY  from https://wandb.ai/authorize
# HF_TOKEN       from https://huggingface.co/settings/tokens (read access is enough)
```

The code does not read `.env` itself. Export it into the shell after you activate the environment:

```bash
set -a && source .env && set +a
```

| Key | Needed for | Without it |
|---|---|---|
| `WANDB_API_KEY` | every training and eval run | add `wandb.mode=disabled` to the command |
| `HF_TOKEN` | SmolVLA (`imitation=smolvla`) | public downloads still work, with lower rate limits |
| `WANDB_ENTITY` (optional) | log to a team instead of your user | runs go to your default entity |
| `EXPERIMENTS_ROOT` (optional) | keep data and checkpoints in another folder | `experiments/` in the repo |

To reproduce the reported results with the published [dataset](https://huggingface.co/datasets/redzhepdx/adamu-pnp-dataset) and [checkpoints](https://huggingface.co/redzhepdx/adamu-pnp-policies), see [docs/reproduction.md](docs/reproduction.md).

## Tests

```bash
python3 -m pytest
```

All tests must pass. Tests that need local data (a built dataset, a trained checkpoint) are skipped when the data is missing. On a fresh clone the result is `256 passed, 19 skipped, 1 xfailed`.

## Workflows

Step-by-step commands for every pipeline are in [docs/workflows.md](docs/workflows.md):

| Workflow | What it does |
|---|---|
| Main | hand demos -> dataset -> Diffusion Policy -> human corrections -> new dataset -> re-training |
| Optional: RLPD and residual RLPD | RL post-training on top of the hand and corrected data |
| Optional: GRU-PPO | RL from scratch with recurrent PPO |

## Configs (Hydra)

One config per runner in `configs/`, plus shared groups. Any key can be changed on the command line (`key=value`).

| Runner | Config | Groups it uses |
|---|---|---|
| `runners/manual_collection.py` | `manual_collection.yaml` | `randomization` |
| `runners/review_dataset.py` | `review_dataset.yaml` | |
| `runners/train_imitation.py` | `train_imitation.yaml` | `imitation`, `preset` |
| `runners/eval_imitation.py` | `eval_imitation.yaml` | |
| `runners/review_policy.py` | `review_policy.yaml` | |
| `runners/train_rlpd.py` | `train_rlpd.yaml` | `randomization` |
| `runners/train_residual_rlpd.py` | `train_residual_rlpd.yaml` | |
| `runners/train_rl.py` | `train_rl.yaml` | `randomization` |
| `runners/infer_rl.py` | `infer_rl.yaml` | `randomization` |

| Group | Options | What it sets |
|---|---|---|
| `imitation/` | `diffusion` (default), `act`, `smolvla` | policy type and LeRobot policy fields |
| `preset/` | `default` (round 1), `corrected` (round 2) | batch size, eval scenes, checkpoint ranking |
| `randomization/` | `toppled_no_edge` (flat nut), `manual_side50` (half of the nuts on a side face); `collector`, `heavy`, `edge`, `recovery`, `low`, `none` are kept for the tests and the eval code | nut and target areas, physics ranges, action noise |
| `paths/` | `default` | `experiments/` locations |

Keys marked `???` must be given on the command line (checkpoints, datasets, buffers).

## Repository layout

```
src/adamu_pnp/  sim/ (scene, env, task, randomization, IK) · data/ (manual collection, review merge)
                imitation/ (LeRobot training, sim eval, review window) · rlpd/ (RLPD, residual RLPD) · rl/ (GRU-PPO)
runners/        training, evaluation, collection and review entry points
tools/          dataset and buffer builders, nut mesh assets, style check
configs/        Hydra configs
tests/          pytest
docs/           workflows.md (step-by-step commands), reproduction.md (reported results)
challenge/      the nut mesh given with the task (nut.stl, mm)
media/          demo clips
pnd_mujoco/     vendor model (cloned in Setup, git-ignored)
experiments/    data, checkpoints, outputs (git-ignored)
```

Each package in `src/adamu_pnp/` has its own README.

## Working with Claude Code

`CLAUDE.md` holds the rules for Claude Code sessions in this repo: how to report, the research standard, where files live and the code checklist. The full code standard is the `project-conventions` skill in `.claude/skills/project-conventions/`.

## License

See `LICENSE`. The ADAM-U model in `pnd_mujoco/` keeps its own license.
