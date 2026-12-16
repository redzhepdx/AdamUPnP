"""Rewrite a LeRobotDataset's action column from env deltas to absolute hand goals.

A delta action only means something at the hand position it was recorded at (see `action_space`).
The label here is the hand goal of the executed action at that step, so a policy that predicts it
and is converted back at execution time reaches the same goal whatever the hand did in between.
Images and videos are not touched: the new dataset links to the source's video files.
"""

import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats

from adamu_pnp.data.collection import list_shards, read_shard
from adamu_pnp.data.render import load_usable_episodes
from adamu_pnp.imitation.action_space import ABSOLUTE_HAND_GOAL
from adamu_pnp.imitation.dataset import TASK_FILE, read_task
from adamu_pnp.imitation.sim_workers import make_eval_env, noise_free
from adamu_pnp.paths import resolve_data_path
from adamu_pnp.sim.env import STATE_LAYOUT, AdamUPickPlaceEnv
from adamu_pnp.sim.task import ACTION_SPACE_KEY, task_from_stored

GOALS_FILE = "goals_f64.npz"  # exact float64 goals; the action column holds their float32 rounding
SOURCE_MAP_FILE = "source_episodes.json"  # written by tools/build_libero_dataset.py
REPLAY_TOLERANCE = 1e-6  # float32 state entries match to this or better while the replay is exact
PREV_ACTION_START = (
    27  # state[27:] is the executed action, which differs from the applied one by the noise
)
LINKED_DIRS = ("videos", "images")  # large or empty media folders: symlinked, never copied


def goal_from_executed(ee_pos: np.ndarray, executed: np.ndarray, max_delta: float) -> np.ndarray:
    """Hand goal of an executed action before the workspace clamp, float64.

    The label is the executed action (before the env's action noise), and it is left unclamped.
    The sim eval env draws its own action noise on top of what it is sent, and clamps the goal
    only after adding it; a label clamped here would lose the part of the executed action beyond
    the clamp, and the noise would then no longer land where it did in the demo.

    Args:
        ee_pos: (T, 3) hand position measured at each step, before the action [m].
        executed: (T, 4) executed action: after the rate limiter, before the env's noise.
        max_delta: Hand travel per unit action [m].
    """
    return ee_pos + executed[:, :3].astype(np.float64) * max_delta


def episode_goals(env: AdamUPickPlaceEnv, episode: dict[str, Any]) -> np.ndarray:
    """(T, 3) float64 unclamped hand goals of one raw episode, from an exact replay.

    The replay uses the env's own float64 hand position, not the float32 one stored in the state,
    and asserts that every replayed state equals the stored one.

    Args:
        env: Camera-less env with the collection's TaskConfig.
        episode: Raw episode (start_snapshot, action, state, meta).
    """
    env.task.max_steps = int(episode["meta"]["max_steps"])
    observation, _ = env.reset_to_snapshot(episode["start_snapshot"], fresh_budget=True)
    hands = []

    for t, action in enumerate(episode["action"]):
        assert np.array_equal(observation, episode["state"][t]), f"state mismatch at step {t}"
        hands.append(env.ee_pos())
        observation, *_ = env.step(action)

    return goal_from_executed(np.stack(hands), episode["action"], env.task.max_delta)


def check_against_dataset(
    frames: pd.DataFrame, episodes: Sequence[dict[str, Any]], modes_order: Sequence[str]
) -> None:
    """Assert the raw episodes are exactly the dataset's episodes, in order.

    Args:
        frames: The dataset's data parquet.
        episodes: Raw episodes in dataset order.
        modes_order: Mode of each episode, for the error message.
    """
    lengths = frames.groupby("episode_index").size().to_numpy()
    assert len(lengths) == len(episodes), f"{len(lengths)} dataset vs {len(episodes)} raw episodes"

    for index, episode in enumerate(episodes):
        rows = frames[frames["episode_index"] == index]
        action = np.stack(rows["action"].to_numpy())
        privileged = np.stack(rows["privileged_state"].to_numpy())
        assert np.array_equal(action, episode["action"]), f"action mismatch, episode {index}"
        assert np.array_equal(privileged, episode["state"]), (
            f"state mismatch, episode {index} ({modes_order[index]})"
        )


def relabel_dataset(
    source: Path, raw_root: Path, target: Path, modes: Sequence[str], require_success: bool
) -> dict[str, Any]:
    """Write `target`: `source` with action[:3] replaced by the absolute hand goal.

    Args:
        source: Existing LeRobotDataset root (delta actions).
        raw_root: Raw collection the source was rendered from (holds the executed actions and start snapshots).
        target: New dataset root; must not exist.
        modes: Modes the source was built from, in its order.
        require_success: The source's `require_success` (decides which raw episodes it kept).

    Returns:
        Report: n_episodes, n_frames, max |goal - old hand + delta| style checks and action ranges.
    """
    source, target = Path(source), Path(target)
    assert not target.exists(), f"{target} exists"
    raw, task = load_usable_episodes(Path(raw_root), modes, require_success)
    episodes = [e for mode in modes for e in raw[mode]]
    mode_of = [mode for mode in modes for _ in raw[mode]]
    frames = pd.concat([pd.read_parquet(f) for f in sorted(source.glob("data/*/*.parquet"))])
    check_against_dataset(frames, episodes, mode_of)
    env = AdamUPickPlaceEnv(task_from_stored(task))
    goals64 = [episode_goals(env, e) for e in episodes]
    env.close()
    return write_goal_dataset(source, target, goals64, [e["action"][:, 3:4] for e in episodes])


def applied_goals(
    env: AdamUPickPlaceEnv, episode: dict[str, Any], max_delta: float
) -> tuple[np.ndarray, int]:
    """(T, 3) float64 hand goals of one episode whose labels are executed (applied) actions.

    Replays `applied_action` in the eval env (limiter and noise off, as `eval_overrides` asks) and
    reads the float64 hand position before every step: goal = hand + applied[:3] * max_delta.
    The replay matches the stored states to float32 precision until the scripted retreat starts;
    the retreat ignores the action and runs on the eval env's own ramp, so its hand differs from
    the demo's. From the first such step on, the demo's stored (float32) hand is used instead.

    Args:
        env: Eval env of the dataset (`sim_workers.make_eval_env`, no cameras).
        episode: Raw episode (start_snapshot, state, applied_action, meta).
        max_delta: Hand travel per unit action [m].

    Returns:
        (goals, number of steps whose hand came from the stored state).
    """
    env.task.max_steps = int(episode["meta"]["max_steps"])
    observation, _ = env.reset_to_snapshot(noise_free(episode["start_snapshot"]), fresh_budget=True)
    hands, diverged, n_stored = [], False, 0

    for t, action in enumerate(episode["applied_action"]):
        error = np.abs(observation - episode["state"][t])[:PREV_ACTION_START].max()
        diverged |= bool(error > REPLAY_TOLERANCE)
        n_stored += int(diverged)
        hands.append(
            episode["state"][t][STATE_LAYOUT["ee_pos"]].astype(np.float64)
            if diverged
            else env.ee_pos()
        )
        observation, *_ = env.step(action)

    goals = np.stack(hands) + episode["applied_action"][:, :3].astype(np.float64) * max_delta
    return goals, n_stored


def relabel_executed_dataset(source: Path, target: Path) -> dict[str, Any]:
    """Write `target`: a `tools/build_libero_dataset.py` dataset with action[:3] as absolute hand goals.

    The source labels are the executed (applied) actions and its task.json carries the
    `eval_overrides`; both stay. Episodes are matched through `source_episodes.json`.

    Args:
        source: Dataset root built by `tools/build_libero_dataset.py`.
        target: New dataset root; must not exist.

    Returns:
        Report of `write_goal_dataset` plus "stored_hand_steps" (per episode, see `applied_goals`).
    """
    source = Path(source)
    task = read_task(source)
    with open(source / SOURCE_MAP_FILE) as handle:
        source_map = json.load(handle)
    shards: dict[str, list[dict[str, Any]]] = {}
    env = make_eval_env("none", [], 256, task)
    goals64, jaws, retreat_steps = [], [], []

    try:
        for index in range(len(source_map)):
            entry = source_map[str(index)]

            if entry["raw_dir"] not in shards:
                shards[entry["raw_dir"]] = [
                    e
                    for s in list_shards(resolve_data_path(entry["raw_dir"]))
                    for e in read_shard(s)[0]
                ]

            episode = shards[entry["raw_dir"]][entry["raw_index"]]
            assert int(episode["meta"]["seed"]) == int(entry["seed"]), f"episode {index}: seed"
            goals, n_stored = applied_goals(env, episode, env.task.max_delta)
            goals64.append(goals)
            jaws.append(episode["applied_action"][:, 3:4])
            retreat_steps.append(n_stored)
    finally:
        env.close()

    report = write_goal_dataset(source, target, goals64, jaws)
    report["stored_hand_steps"] = retreat_steps
    return report


def write_goal_dataset(
    source: Path, target: Path, goals64: Sequence[np.ndarray], jaws: Sequence[np.ndarray]
) -> dict[str, Any]:
    """Write `target` from `source` with action[:3] replaced by the given hand goals.

    The goals are stored twice: float32 in the action column (what the policy trains on) and
    float64 in `goals_f64.npz` (what the replay control uses).

    Args:
        source: LeRobotDataset root; its images and videos are linked, not copied.
        target: New dataset root; must not exist.
        goals64: Per episode (T, 3) float64 hand goals [m], in dataset order.
        jaws: Per episode (T, 1) jaw command, kept as it is.

    Returns:
        Report: n_episodes, n_frames, goal range, max_delta.
    """
    source, target = Path(source), Path(target)
    assert not target.exists(), f"{target} exists"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*LINKED_DIRS))

    for name in LINKED_DIRS:
        if (source / name).exists():
            os.symlink((source / name).resolve(), target / name)

    data_files = sorted(target.glob("data/*/*.parquet"))
    frames = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)
    np.savez(target / GOALS_FILE, **{f"episode_{i}": g for i, g in enumerate(goals64)})
    goals = [np.concatenate([g, j], axis=1).astype(np.float32) for g, j in zip(goals64, jaws)]
    assert (frames["episode_index"].diff().dropna() >= 0).all(), "frames not in episode order"
    frames["action"] = list(np.concatenate(goals))
    start = 0

    for path in data_files:  # each file keeps its own rows; files are consecutive episode blocks
        rows = len(pd.read_parquet(path, columns=["episode_index"]))
        frames.iloc[start : start + rows].to_parquet(path)
        start += rows

    per_episode = []

    for labels in goals:
        stats = get_feature_stats(labels, axis=0, keepdims=True)
        per_episode.append({"action": stats})

    meta_files = sorted(target.glob("meta/episodes/*/*.parquet"))
    assert len(meta_files) == 1, "relabel assumes one episodes file"
    meta = pd.read_parquet(meta_files[0]).sort_values("episode_index").reset_index(drop=True)

    for key in per_episode[0]["action"]:
        meta[f"stats/action/{key}"] = [p["action"][key].reshape(-1) for p in per_episode]

    meta.to_parquet(meta_files[0])

    with open(target / "meta" / "stats.json") as handle:
        stats = json.load(handle)
    stats["action"] = {
        k: np.asarray(v).reshape(-1).tolist()
        for k, v in aggregate_stats(per_episode)["action"].items()
    }
    with open(target / "meta" / "stats.json", "w") as handle:
        json.dump(stats, handle, indent=4)

    stored = read_task(source)
    stored[ACTION_SPACE_KEY] = ABSOLUTE_HAND_GOAL
    with open(target / TASK_FILE, "w") as handle:
        json.dump(stored, handle)
    all_goals = np.concatenate(goals)
    return {
        "n_episodes": len(goals),
        "n_frames": len(all_goals),
        "goal_min": all_goals.min(0).tolist(),
        "goal_max": all_goals.max(0).tolist(),
        "max_delta": stored["max_delta"],
    }
