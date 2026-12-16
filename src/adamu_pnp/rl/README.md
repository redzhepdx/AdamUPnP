# adamu_pnp.rl

Recurrent (GRU) PPO in PyTorch Lightning for the pick-and-place env.

## Setup

```bash
uv sync
source .venv/bin/activate
```

## Runners

```bash
python3 runners/train_rl.py
python3 runners/infer_rl.py checkpoint=experiments/models/rl/gru_ppo/checkpoints/best.ckpt episodes=200
```

Configs: `configs/train_rl.yaml`, `configs/infer_rl.yaml`.

## What is it

```mermaid
flowchart LR
  env[vector envs] --> roll[rollout] --> gae[GAE] --> upd[PPO update] --> pol[GRU actor-critic]
  pol --> roll
  pol --> ev[eval on held-out seeds] --> ck[best.ckpt]
```

The policy reads the privileged state (nut pose included). The training envs use a scene curriculum: flat nuts first, then side-standing nuts, as the success rate rises. The rate limiter starts off and tightens to the eval value.

| Module | Content |
|---|---|
| `module.py` | Lightning module: one epoch = one rollout + PPO update |
| `policy.py` | GRU actor-critic, running observation normalisation |
| `ppo.py` | Rollout collector, GAE, PPO loss |
| `envs.py` | Vector envs with auto-reset, episode summaries |
| `evaluation.py` | Eval on held-out seeds, W&B video |
| `reachability.py` | Filters stored snapshots by reach |
| `training.py` | Hydra config to trainer |
