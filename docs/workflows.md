# Workflows

Activate the environment and export `.env` first (see Setup in the [README](../README.md)). Run every command from the repo root.

Every step is one command. The output of a step is the input of the next one. The paths in the examples are suggestions; use any folder names you like.

Checkpoint paths: training prints `best_checkpoint` at the end (`.../checkpoints/<step>/pretrained_model`). Use that path wherever an example shows a step such as `100000` or `030000`; with early stopping, a given step may not exist.

## Main: hand demos, Diffusion Policy, human corrections, re-training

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

**Optional: clean the dataset.** `python3 runners/review_dataset.py dataset_root=<dataset>` shows every episode; `F` flags a bad one. Then add `remove_flagged=true` to take the flagged episodes out of `splits.json`. Rebuilding the dataset writes a new `splits.json`, so run the removal again.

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

## Optional: RLPD and residual RLPD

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

## Optional: RL with recurrent PPO (GRU)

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
