# adamu_pnp.rlpd

RLPD (Ball et al. 2023): SAC trained online with offline data in every batch. Also a residual variant: a small SAC correction on top of a frozen Diffusion Policy.

## Setup

```bash
uv sync
source .venv/bin/activate
```

## Runners

```bash
python3 tools/build_rlpd_buffer.py --out experiments/data/rlpd/corrected.npz --source manual=experiments/data/manual/batch_1
python3 runners/train_rlpd.py offline.path=experiments/data/rlpd/corrected.npz

python3 tools/build_residual_buffer.py --dataset <imitation dataset> --checkpoint <pretrained_model> \
    --rlpd-buffer experiments/data/rlpd/corrected.npz --failures <review folder> --out experiments/data/rlpd/residual.npz
python3 runners/train_residual_rlpd.py phase=all base.checkpoint=<pretrained_model> base.dataset=<imitation dataset> offline.path=experiments/data/rlpd/residual.npz
```

Configs: `configs/train_rlpd.yaml`, `configs/train_residual_rlpd.yaml`.

## What is it

```mermaid
flowchart LR
  demos[raw shards] --> rep[replay in the target env] --> off[offline buffer]
  env[vector envs] --> on[online buffer]
  off -- 50 % --> batch[batch]
  on -- 50 % --> batch
  batch --> sac[SAC: 10 critics, 20 critic updates per env step] --> env
```

**RLPD.** Every stored episode, failures included, is replayed from its start snapshot in the target task. This gives the observations, rewards and end flags under the target rules. Each batch is half offline, half online. Observation: 31-d state. Action: `[dx, dy, dz, jaw]` in [-1, 1].

**Residual RLPD.** `a_final = a_base + scale * tanh(sample)`, with a reach of 1 cm on x, y, z and none on the jaw. The actor sees the frozen policy's image features and its action; its last layer starts at zero, so training starts from the base policy. Reward is 1 on a successful episode end, else 0. The run has three phases: base-only rollouts, critic warm-up, online training.

| Module | Content |
|---|---|
| `networks.py`, `agent.py` | Actor, critic ensemble, SAC agent |
| `buffers.py`, `collector.py` | Replay buffers, symmetric sampler, vector collector |
| `replay.py`, `offline.py` | Exact replay and relabelling of stored episodes; offline buffer build |
| `training.py`, `evaluation.py` | RLPD trainer and eval |
| `residual_*.py` | Residual agent, frozen base, workers, buffers, offline build, trainer, metrics |
