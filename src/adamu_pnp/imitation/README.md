# adamu_pnp.imitation

Imitation learning with LeRobot 0.7.1 (Diffusion Policy, ACT, SmolVLA): dataset writer, training, closed-loop sim evaluation and the review window.

## Setup

```bash
uv sync
source .venv/bin/activate
```

Training needs a CUDA GPU. Rendering uses EGL. Each env worker uses about 2.2 GB of RAM.

## Runners

```bash
python3 tools/build_libero_dataset.py --name manual --source experiments/data/manual/batch_1
python3 runners/train_imitation.py imitation=diffusion dataset_root=experiments/data/imitation_datasets/manual
python3 runners/train_imitation.py imitation=act preset=corrected dataset_root=experiments/data/imitation_datasets/corrected
python3 runners/eval_imitation.py checkpoint=<run>/checkpoints/<step>/pretrained_model dataset_root=<dataset>
python3 runners/review_policy.py checkpoint=<run>/checkpoints/<step>/pretrained_model dataset_root=<dataset>
```

Configs: `configs/train_imitation.yaml`, `configs/imitation/`, `configs/preset/`, `configs/eval_imitation.yaml`, `configs/review_policy.yaml`.

## What is it

```mermaid
flowchart LR
  shards[raw shards] --> ds[LeRobot dataset] --> tr[training.py]
  tr -->|checkpoint| ev[sim_eval.py: N envs, one batched forward]
  ev -->|best checkpoint| rv[review_policy.py: human takes over]
  rv --> shards
```

The policy sees two cameras and an 11-d state (arm joints, hand position, jaw) and predicts a chunk of absolute hand goals. It does not see the nut or target pose. During training, each checkpoint runs closed-loop episodes on held-out scenes, and the best one is kept.

In the review window the policy drives. `C` gives control to the keyboard and back; every step records who acted. A producer thread plays the policy ahead, so replans do not stall the window.

Review keys: `C` take over / hand back, `Space` pause, `Enter` save, `Backspace` discard, `N` new scene, `R` redo, `E` end, `Esc` quit. Driving: arrows x/y, `W`/`S` z, `G` gripper, `=`/`-` speed, `Shift` fine.

| Module | Content |
|---|---|
| `dataset.py`, `features.py`, `action_space.py`, `relabel.py` | Dataset writer, 11-d state, action meaning, hand-goal labels |
| `training.py` | LeRobot training loop with W&B logging and sim eval |
| `sim_eval.py`, `sim_workers.py`, `evaluation.py` | Batched sim evaluation, env workers, success rates with Wilson intervals |
| `policy.py`, `scene.py` | Chunked policy wrapper; dataset scene and task files |
| `review_policy.py`, `review_buffer.py`, `review_view.py`, `live_play.py` | Review window and its play-ahead buffer |
| `viewer.py`, `fit_checks.py` | Checkpoint viewer and open/closed-loop checks |
