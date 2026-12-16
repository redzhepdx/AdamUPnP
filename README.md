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

Every step is one command. The output of a step is the input of the next one. The paths in the examples are suggestions; use any folder names you like.

Checkpoint paths: training prints `best_checkpoint` at the end (`.../checkpoints/<step>/pretrained_model`). Use that path wherever an example shows a step such as `100000` or `030000`; with early stopping, a given step may not exist.

### Main: hand demos, Diffusion Policy, human corrections, re-training

```mermaid
flowchart LR
  A[1. manual data collection] --> B[2. data conversion]
  B --> C[3. Diffusion Policy training]
  C --> D[4. review and correction<br/>with the policy]
  D --> E[5. convert the corrected data]
  E --> F[6. re-training]
  F --> G[7. evaluation]
  F -. next round .-> D
```

**1. Manual data collection.** Drive the hand in a window with the mouse (drag the goal circle, `C` = gripper), the keyboard or a gamepad. At the end of each episode: `Enter` saves, `Backspace` drops, `R` redoes. Run it once per batch.

```bash
python3 runners/manual_collection.py out_root=experiments/data/manual/batch_1 n_episodes=50
python3 runners/manual_collection.py out_root=experiments/data/manual/batch_2 n_episodes=50 seed_start=7100000
```

**2. Data conversion.** Raw shards become a LeRobot dataset. Every episode is replayed with cameras (bit-exact check), filtered, and labelled with absolute hand goals.

```bash
python3 tools/build_libero_dataset.py --name manual \
    --source experiments/data/manual/batch_1 --source experiments/data/manual/batch_2
# -> experiments/data/imitation_datasets/manual
```

**3. Diffusion Policy training.** The policy is graded in the simulator during training, and the best checkpoint is kept. Use `imitation=act` or `imitation=smolvla` to compare methods on the same data.

```bash
python3 runners/train_imitation.py imitation=diffusion dataset_root=experiments/data/imitation_datasets/manual
# -> experiments/outputs/imitation/diffusion_n<demos>_manual/checkpoints/<step>/pretrained_model
```

**4. Review and correction with the policy.** The policy drives. When it goes wrong, press `C` to take over, fix the episode by hand, and press `C` again to hand back. `Enter` saves, `Backspace` drops, `N` starts a new scene. Half of the starts have the nut standing on a side face.

```bash
python3 runners/review_policy.py \
    checkpoint=experiments/outputs/imitation/diffusion_n124_manual/checkpoints/100000/pretrained_model \
    dataset_root=experiments/data/imitation_datasets/manual run_name=round1
# -> experiments/data/review/round1/manual/shard_*.npz
```

**5. Convert the corrected data.** Merge the review sessions, replay them under one success rule (any resting pose, 10 mm), then build one dataset from the hand demos and the corrected episodes.

```bash
python3 tools/merge_review_batches.py \
    --batch round1=experiments/data/review/round1/manual \
    --out experiments/data/review/corrected

python3 tools/build_libero_dataset.py --name corrected \
    --source experiments/data/manual/batch_1@toppled_no_edge \
    --source experiments/data/manual/batch_2@toppled_no_edge \
    --source experiments/data/review/corrected@manual_side50 \
    --success-only-source experiments/data/review/corrected \
    --eval-scene manual_side50 \
    --eval-task-override success_any_resting_pose=true --eval-task-override success_xy_tol=0.01 \
    --fixed-val-from experiments/data/imitation_datasets/manual --val-per-new-scene 8
# -> experiments/data/imitation_datasets/corrected
```

**6. Re-training.** Same model, new data. `preset=corrected` sets batch size 128 and grades on both scenes.

```bash
python3 runners/train_imitation.py imitation=diffusion preset=corrected \
    dataset_root=experiments/data/imitation_datasets/corrected
```

**7. Evaluation.** 100 held-out scenes (50 flat nut, 50 with half of the nuts on a side face), with Wilson 95 % intervals.

```bash
python3 runners/eval_imitation.py \
    checkpoint=experiments/outputs/imitation/diffusion_n225_corrected/checkpoints/030000/pretrained_model \
    dataset_root=experiments/data/imitation_datasets/corrected
```

For another round, go back to step 4 with the new checkpoint and the `corrected` dataset.

### Optional: RLPD and residual RLPD

```mermaid
flowchart LR
  M[MAIN workflow] --> R1[RLPD offline buffer] --> R2[RLPD training]
  M --> F1[failure collection<br/>with the policy] --> F2[residual offline buffer]
  R1 --> F2
  F2 --> F3[residual RLPD training]
```

**RLPD.** SAC with 10 critics, trained online with the demos and corrected episodes in every batch. State-based, no cameras.

```bash
python3 tools/build_rlpd_buffer.py --out experiments/data/rlpd/corrected.npz --workers 3 \
    --source manual_b1=experiments/data/manual/batch_1 \
    --source manual_b2=experiments/data/manual/batch_2 \
    --source corrected=experiments/data/review/corrected

python3 runners/train_rlpd.py offline.path=experiments/data/rlpd/corrected.npz
# -> experiments/models/rl/rlpd/checkpoints/{best,last}.pt
```

**Failure collection.** Run the re-trained policy in the review window. Save the episodes where it fails, with your takeover. Successes in this folder are left out later.

```bash
python3 runners/review_policy.py \
    checkpoint=experiments/outputs/imitation/diffusion_n225_corrected/checkpoints/030000/pretrained_model \
    dataset_root=experiments/data/imitation_datasets/corrected run_name=failures
# -> experiments/data/review/failures/manual
```

**Residual RLPD.** A small SAC actor adds a correction of at most 1 cm to the frozen Diffusion Policy's hand goal. The offline buffer replays the RLPD buffer's episodes and the failures with camera frames.

```bash
python3 tools/build_residual_buffer.py \
    --dataset experiments/data/imitation_datasets/corrected \
    --checkpoint experiments/outputs/imitation/diffusion_n225_corrected/checkpoints/030000/pretrained_model \
    --rlpd-buffer experiments/data/rlpd/corrected.npz \
    --failures experiments/data/review/failures/manual \
    --out experiments/data/rlpd/residual.npz

python3 runners/train_residual_rlpd.py phase=all \
    base.checkpoint=experiments/outputs/imitation/diffusion_n225_corrected/checkpoints/030000/pretrained_model \
    base.dataset=experiments/data/imitation_datasets/corrected \
    offline.path=experiments/data/rlpd/residual.npz
# phases: seed_buffer -> warmup -> online; phase=<name> runs one, and each resumes from the run folder
# -> experiments/models/rl/residual_rlpd/checkpoints/{warmup,best,last}.pt
```

### Optional: RL with recurrent PPO (GRU)

```mermaid
flowchart LR
  T[GRU-PPO training<br/>scene curriculum] --> E[evaluation on held-out seeds]
```

A GRU actor-critic trained from scratch with PPO on the privileged state (nut pose included). Flat nuts first, then side-standing nuts, as the success rate rises.

```bash
python3 runners/train_rl.py
python3 runners/train_rl.py +resume_from=experiments/models/rl/gru_ppo/checkpoints/last.ckpt   # continue
python3 runners/infer_rl.py checkpoint=experiments/models/rl/gru_ppo/checkpoints/best.ckpt episodes=200
```

A trained GRU-PPO checkpoint can also help during manual collection: `policy_checkpoint=<best.ckpt>` lets `P` hand control to it.

## Configs (Hydra)

One config per runner in `configs/`, plus shared groups. Any key can be changed on the command line (`key=value`).

| Runner | Config | Groups it uses |
|---|---|---|
| `runners/manual_collection.py` | `manual_collection.yaml` | `randomization` |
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
