# adamu_pnp.data

Demo data: hand-driven collection, the raw shard format, replay with cameras, and the merge of review sessions.

## Setup

```bash
uv sync
source .venv/bin/activate
```

Manual collection needs a display. A gamepad is optional.

## Runners

```bash
python3 runners/manual_collection.py out_root=experiments/data/manual/batch_1 n_episodes=50
python3 runners/manual_collection.py input=keyboard
python3 tools/merge_review_batches.py --batch round1=experiments/data/review/round1/manual --out experiments/data/review/corrected
```

Config: `configs/manual_collection.yaml`.

## What is it

`dataset_review.py` and `dataset_review_view.py` back `runners/review_dataset.py`: they play a built dataset's episodes, record flags and remove flagged episodes from `splits.json`.


```mermaid
flowchart LR
  hand[mouse / keyboard / gamepad] --> manual[manual.py + manual_view.py] --> shards[(raw shards)]
  review[review sessions] --> merge[review_merge.py] --> shards
  shards --> render[render.py: replay with cameras]
```

A raw shard (`shard_*.npz`) holds whole episodes: the start snapshot, the actions, the states and a meta dict. An episode replays bit-exactly from its start snapshot, so cameras are added later, at conversion time.

In manual mode the hand follows a goal point that you drag or nudge. The env's rate limiter, 4-d action and success check are the same as for a policy. `E` ends an episode, `Enter` saves, `Backspace` drops, `R` redoes.

| Module | Content |
|---|---|
| `manual.py`, `manual_view.py` | Manual collection: input devices, session, pygame window |
| `collection.py` | Shard writer and reader, collection helpers |
| `episodes.py` | Episode recorder and static episode checks |
| `render.py` | Replay of an episode with cameras |
| `review_merge.py` | Merge review sessions and replay them under one success rule |
| `agents.py`, `workers.py` | Load a GRU-PPO checkpoint as an agent; subprocess pool |
| `failure_states.py`, `perturbations.py` | Failure detector and snapshot ring (used by the sim eval of stored failure starts) |
