# Reproduction

Start from the published data and checkpoints on the Hugging Face Hub. You do not need to collect data by hand. Activate the environment first (see Setup in the [README](../README.md)). Run every command from the repo root.

| # | Result | Method | Data | Steps | Metric (n episodes) | W&B run id |
|---|---|---|---|---|---|---|
| 1 | Diffusion Policy | `imitation=diffusion` | 124 hand demos (+14 val) | 100k, batch 32, best = 100000 | success 10 mm 0.76 [0.63, 0.86], 5 mm 0.30, 15 mm 0.90 (n=50) | ygwklgxx |
| 2 | ACT | `imitation=act` | same 124 demos | 100k, batch 32, final = 100000 | success 10 mm 0.48, 5 mm 0.16, 15 mm 0.84 (n=50) | penkskup |
| 3 | SmolVLA | `imitation=smolvla` (from VLM weights) | same 124 demos | early stop at 60k, best = 20000 | success 10 mm 0.28, 5 mm 0.12, 15 mm 0.62 (n=50) | jenr4ll9 |
| 4 | Diffusion + corrections | `imitation=diffusion preset=corrected` | 225 demos (+22 val): 124 hand + 101 corrected | 70k run, best = 30000, batch 128 | success 10 mm 0.90 [0.83, 0.95], 5 mm 0.43 (n=100) | 19b6d4c9 |
| 5 | RLPD | `train_rlpd.py` | hand + corrected episodes | not run | no result found | none |
| 6 | Residual RLPD, no CQL | `train_residual_rlpd.py` | residual buffer, base = result 4 | 10k env steps, best = 10000 | success 10 mm 0.94 [0.875, 0.972] vs base 0.93 (n=100); 5 mm 0.47 vs 0.35: not checked | 8xajkejq |
| 7 | GRU-PPO | `train_rl.py` | none (from scratch) | ~8M env steps | success 5 mm 0.99 (n=200, `eval_new_scene`); mapping to the current code: not checked | kdsjbjzv |

Notes on the table:
- Results 1 to 3 use eval seeds 100000 to 100049 (50 scenes, flat nut). Result 4 uses seeds 100000 to 100049 in each of two scenes (flat, and half on a side face), pooled. Best checkpoints are chosen on these same seeds, so these numbers are validation numbers.
- ACT has no `success_10mm` key in its old episode JSON. The 10 mm value is `placed and xy_err_mm <= 10`, computed from the stored episodes. The new repo logs `success_10mm` directly.
- Result 6 uses the validation seeds 600000 to 600099, the original failure rules (no wrong-drop or empty-grasp failure) and the tanh(mean) actor. With the expanded rules: 0.85 vs 0.81. A re-render of the same seeds gave 5 mm 0.41 vs 0.35 (the 0.47 in the published residual model card is not confirmed). The gain over the base is far inside the interval of n=100 and one seed: it is a pilot, not a measured improvement.
- Result 7: numbers are from the last of six chained old runs. The old chain used stage ramps that the current `train_rl.yaml` does not have.
- The published checkpoints were trained by the old repo. Re-evaluating them here uses the current code and success rules, so the numbers can differ a little from the table. This was not compared run for run.

## Download

Two repos hold everything. Put your Hugging Face token in `.env` (`HF_TOKEN`) and export it (`set -a && source .env && set +a`). The token is needed only while the repos are private.

```bash
hf download redzhepdx/adamu-pnp-dataset --repo-type dataset \
    --local-dir experiments/data/imitation_datasets/adamu_pnp
hf download redzhepdx/adamu-pnp-policies --local-dir experiments/models/adamu_pnp_policies
```

| Repo | Size | Holds |
|---|---|---|
| [redzhepdx/adamu-pnp-dataset](https://huggingface.co/datasets/redzhepdx/adamu-pnp-dataset) | 2.9 GB | One LeRobot v3.0 dataset: the round 2 dataset, 247 episodes (225 train + 22 val; scene `toppled_no_edge` 138, `manual_side50` 109). Files: `data/`, `meta/`, `splits.json`, `source_episodes.json`, `selection.csv`, `scenes/<scene>/{scene,task}.json`, `scene.json`, `task.json`. Also `rlpd/residual_offline_v2.npz` (+ `.json`): the residual RLPD offline buffer (339 episodes). |
| [redzhepdx/adamu-pnp-policies](https://huggingface.co/redzhepdx/adamu-pnp-policies) | 4.7 GB | See the next table. |

| Policies folder | Result | Notes |
|---|---|---|
| `diffusion_hand_100k` | 1 | step 100000 |
| `act_hand_100k` | 2 | step 100000 |
| `smolvla_hand_60k` | 3 | the old run stopped at 60000, so this is not the best step (20000) |
| `diffusion_corrected_30k` | 4 and base of 6 | step 30000 |
| `diffusion_fixes_30k` | 4 | the same weights as `diffusion_corrected_30k` (checked: same SHA-256 of `model.safetensors`; `train_config.json` differs only in two path fields). Use either |
| `residual_rlpd/` | 6 | `best.pt` (env step 10000), `config.yaml`, `overrides.yaml`, `README.md`, `logs/` |
| `rl_robot/best_7M.ckpt` | 7 | GRU-PPO checkpoint |

Each LeRobot folder is a `pretrained_model` directory: pass it directly as `checkpoint=`. Below, `D` is the dataset folder and `P` the policies folder:

```bash
D=experiments/data/imitation_datasets/adamu_pnp
P=experiments/models/adamu_pnp_policies
```

## Round 1 subset (results 1 to 3)

The published dataset is the round 2 superset. The current code selects round 1 with `n_demos=124 n_val=14`: `n_demos` takes the first n ids of `splits.json["train"]`, `n_val` the first n of `["val"]`. Checked with `source_episodes.json`:

| Selection | Episodes | Content |
|---|---|---|
| `train[:124]` | 124 | all `manual`, scene `toppled_no_edge` (hand demos) |
| `train[124:]` | 101 | all `review_policy`, scene `manual_side50` (corrections) |
| `val[:14]` | 14 | all `manual`, scene `toppled_no_edge` |
| `val[14:]` | 8 | `review_policy`, scene `manual_side50` |

So the round 1 retraining sets are exactly the 124 + 14 hand episodes. One more override is needed. The dataset's `scene.json` names `manual_side50`, so the in-training eval needs an explicit single-scene mix. Use this in every round 1 command (results 1 to 3):

```bash
R1='eval.mix=[{name: manual, randomization: toppled_no_edge, scene: toppled_no_edge, n: 50, seed_first: 100000}]'
```

Round 1 evaluates one scene, flat nut, 50 episodes from seed 100000:

```bash
M1='mix=[{name: manual, randomization: toppled_no_edge, scene: toppled_no_edge, n: 50, seed_first: 100000}]'
```

Not checked: the round 1 numbers came from a dataset built with the old round 1 success rule. The published `toppled_no_edge/task.json` has `success_any_resting_pose=true`. A retrain here may differ from the table for that reason.

Round 1 runs use the defaults of `train_imitation.yaml` (steps 100000, batch 32, 6 workers, seed 1000, eval every 20000 steps on 50 episodes from seed 100000, early stop with patience 3). The run dir is `experiments/outputs/imitation/<model>_n124_manual`.

## 1. Diffusion Policy, 124 demos

Evaluate the published checkpoint:

```bash
python3 runners/eval_imitation.py checkpoint=$P/diffusion_hand_100k dataset_root=$D "$M1"
```

Retrain from the published data:

```bash
python3 runners/train_imitation.py imitation=diffusion dataset_root=$D n_demos=124 n_val=14 "$R1"
```

Old run success 10 mm by step (n=50): 20k 0.38, 40k 0.38, 60k 0.60, 80k 0.72, 100k 0.76.

## 2. ACT, 124 demos

```bash
python3 runners/eval_imitation.py checkpoint=$P/act_hand_100k dataset_root=$D "$M1"
python3 runners/train_imitation.py imitation=act dataset_root=$D n_demos=124 n_val=14 "$R1"
```

Old run success 10 mm by step (n=50): 20k 0.22, 40k 0.34, 60k 0.36, 80k 0.50, 100k 0.48.

## 3. SmolVLA, 124 demos

The published `smolvla_hand_60k` is the last checkpoint (step 60000) of an early-stopped run. The table result (10 mm 0.28) is for the best step, 20000. The step 20000 checkpoint is not published, so the eval of `smolvla_hand_60k` is not the table row. Old success 10 mm (n=50): 20k 0.28, 40k 0.16, 60k 0.24. SmolVLA downloads its base model from the Hub and needs `HF_TOKEN` or lower rate limits apply.

```bash
python3 runners/eval_imitation.py checkpoint=$P/smolvla_hand_60k dataset_root=$D "$M1"
```

The reported run uses pretrained VLM weights, a fresh action expert and a frozen VLM, with `scheduler_decay_steps=100000` and no camera renaming. The default `imitation=smolvla` is the stock fine-tune of `lerobot/smolvla_base` instead. These overrides switch it to the reported setup. The `configs/imitation/smolvla.yaml` comment "value used for the reported SmolVLA runs" does not match this run.

```bash
python3 runners/train_imitation.py imitation=smolvla dataset_root=$D n_demos=124 n_val=14 "$R1" \
    '~policy.path' +policy.type=smolvla +policy.load_vlm_weights=true \
    policy.empty_cameras=0 policy.scheduler_decay_steps=100000 \
    '~rename_map' '+rename_map={}'
```

## 4. Diffusion Policy + human corrections, 225 demos

Evaluate (two scenes, 50 each, seeds 100000 to 100049; the default `mix`):

```bash
python3 runners/eval_imitation.py checkpoint=$P/diffusion_corrected_30k dataset_root=$D
```

Retrain. `preset=corrected` sets steps 100000, batch 128, 3 workers, `n_val` 100, eval every 10000 steps on 50 + 50 episodes, and picks the best checkpoint by `success_10mm`. Batch 128 did not fit next to other jobs on a 32 GB GPU (out of memory at about 21 GB); lower `batch_size` for a smoke test. The old run reached 70000 steps (early stop) and the best was 30000.

```bash
python3 runners/train_imitation.py imitation=diffusion preset=corrected dataset_root=$D
```

Old success 10 mm by step (n=100): 10k 0.43, 20k 0.66, 30k 0.90, 40k 0.64, 50k 0.82, 60k 0.82, 70k 0.86. The 30k peak is a single noisy checkpoint on the selection seeds; the neighbours are lower. The old run was resumed after crashes under the same W&B id; the new repo resumes with `run_dir=<run dir> wandb_run_id=19b6d4c9`.

## 5. RLPD

No RLPD training run exists, so there is no result to reproduce. This step is optional. The RLPD buffer needs the raw hand and review shards (`tools/build_rlpd_buffer.py`). They are not published (the dataset repo has only the converted LeRobot data), so the RLPD buffer cannot be rebuilt from the Hub. `train_rlpd.py` runs once you have such a buffer; its defaults match the prepared setup (scene `manual_side50`, 1M env steps, 4 envs, eval metric `success_10mm`):

```bash
python3 runners/train_rlpd.py offline.path=<your rlpd buffer>.npz run_name=rlpd_corrected
```

## 6. Residual RLPD, no CQL

Base policy: `diffusion_corrected_30k`. The published offline buffer `rlpd/residual_offline_v2.npz` replaces the manual steps (hand collection, review failures, `tools/build_residual_buffer.py`). The old buffer had 339 episodes: 166 hand, 117 corrected, 56 failures.

Evaluate the published `best.pt`: the current repo has no eval-only path for a residual checkpoint. Evaluation runs only inside training. Two options:
- Read the numbers stored in the run files: `residual_rlpd/README.md` and `logs/train_online.log` (n=100, seeds 600000 to 600099: residual 0.94, base 0.93). Not re-measured here.
- Retrain (below). The eval inside training scores the residual and the base on the same 100 seeds.

Retrain. The published `overrides.yaml` sets `run_name=residual_rlpd_v2_nocql`, `phase=online` and `residual.cql_alpha=0`. CQL no longer exists in the code. The other keys of the published `config.yaml` equal the current defaults of `configs/train_residual_rlpd.yaml` (scale 0.01, `utd` 20, `offline_ratio` 0.25, 4000 warm-up steps, seed 0, eval every 10000 steps on 100 episodes). The old run was stopped at about 11500 env steps and its best checkpoint is the step 10000 eval, so pass `total_steps=10000`. Use `phase=all` here: it also runs the base-only seed phase and the warm-up that the old run did in earlier runs.

```bash
python3 runners/train_residual_rlpd.py phase=all run_name=residual_rlpd_v2_nocql total_steps=10000 \
    base.checkpoint=$P/diffusion_corrected_30k \
    base.dataset=$D \
    offline.path=$D/rlpd/residual_offline_v2.npz
# -> experiments/models/rl/residual_rlpd_v2_nocql/checkpoints/{warmup,best,last}.pt
```

Old W&B runs: online 8xajkejq, warm-up vz02yf68, seed phase vixg3xpj. Eval at step 10000, n=100: residual 0.94 [0.875, 0.972], base 0.93 (original rules); expanded rules 0.85 vs 0.81. The published README says one training seed and no repeat run.

## 7. GRU-PPO

Evaluate the published checkpoint. `infer_rl` defaults to the `manual_side50` scene, 100 episodes, seeds from 100000:

```bash
python3 runners/infer_rl.py checkpoint=$P/rl_robot/best_7M.ckpt episodes=200
```

Retrain. The old reported run (`big_target_pnp`, W&B kdsjbjzv, 7997440 env steps) was a chain of six resumed parts with changed settings (5 then 16 envs, lift gate, stage ramp). The last part ran with `n_envs=16 ppo.rollout_len=320 total_steps=8000000 eval.every_steps=500000`. The experiment config was removed, so the chain cannot be expressed. This command is the closest single run and is not checked to reach 0.99.

```bash
python3 runners/train_rl.py total_steps=8000000
python3 runners/infer_rl.py checkpoint=experiments/models/rl/gru_ppo/checkpoints/best.ckpt episodes=200
```

Old eval (`eval_new_scene`, n=200): success 5 mm 0.99, placed 0.99.

## Media clips

Each clip is episode seed `first_seed + k` of an eval. `eval_imitation.py` writes one `video.mp4` of the first episode in `mix`, so set `seed_first` to the clip seed and `n: 1`.

| Clip | Checkpoint | Seed | Regenerate |
|---|---|---|---|
| `diffusion_fixes_success_seed100000.gif` | `diffusion_corrected_30k` (same weights as `diffusion_fixes_30k`) | 100000, scene `toppled_no_edge` | yes, command below |
| `diffusion_success_seed100001.gif` | `diffusion_hand_100k` | 100001 | yes, command below |
| `act_success_seed100001.gif` | step 60000 of the ACT run | 100001 | no: only step 100000 is published, and seed 100001 fails there |
| `residual_rlpd_vs_diffusion_seed600040.gif` | `residual_rlpd/best.pt` vs `diffusion_corrected_30k` | 600040 | no: no eval-only path, and the clip builder is not in this repo |

```bash
python3 runners/eval_imitation.py checkpoint=$P/diffusion_hand_100k dataset_root=$D name=clip_diffusion_100001 \
    'mix=[{name: manual, randomization: toppled_no_edge, scene: toppled_no_edge, n: 1, seed_first: 100001}]'
python3 runners/eval_imitation.py checkpoint=$P/diffusion_corrected_30k dataset_root=$D name=clip_fixes_100000 \
    'mix=[{name: manual, randomization: toppled_no_edge, scene: toppled_no_edge, n: 1, seed_first: 100000}]'
```

The residual clip is seed 600040 of the residual validation seeds (base: fail, 12.0 mm; residual: success, 2.7 mm). The seed was picked because the base policy misses on it.

## Collect new data

To record your own demos, corrections and RL runs, follow the main workflow in [workflows.md](workflows.md). Counts and seeds of the original data are in `source_episodes.json` and `selection.csv` of the dataset repo.
