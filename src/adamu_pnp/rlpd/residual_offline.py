"""Offline image buffer for the residual agent: stored episodes replayed with raw camera frames.

Every kept episode is replayed exactly from its start snapshot in the eval env (the one sim eval uses,
three cameras at the dataset size, no video codec). Per policy step the buffer stores the privileged
state, the frozen base's conditioning features, the base action of the step (queried every 16 steps
from the episode start, seeded per (episode seed, query index)), the demo's action as an absolute
hand goal, the sparse reward and the terminal flag. A scripted retreat the demo triggers is folded
into the step that starts it, exactly as the online workers do.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adamu_pnp.data.collection import list_shards, read_shard
from adamu_pnp.imitation.action_space import to_delta_action
from adamu_pnp.imitation.scene import split_scene
from adamu_pnp.imitation.sim_workers import make_eval_env, reset_episode
from adamu_pnp.rlpd.residual_base import FrozenBase
from adamu_pnp.rlpd.residual_collector import ResidualCollector
from adamu_pnp.rlpd.residual_workers import SUCCESS_REWARD, ResidualEnvWorkers, step_collapsed
from adamu_pnp.sim.env import STATE_LAYOUT, AdamUPickPlaceEnv

REVIEW_SOURCE = "review_failures"  # source name of the failures recorded with a human takeover
OUTCOMES = (
    "success",
    "empty_grasp",
    "wrong_drop",
    "fell",
    "edge",
    "script_ended",
    "other_failure",
    "truncated",
)
ACTOR_CODES = {"policy": 0, "human": 1, "demo": 2}  # demo = a manual demonstration, no policy
STATE_TOLERANCE = 1e-5  # largest replayed-vs-stored state difference accepted for review shards
REACH_TOLERANCE_JAW = 0.05  # |jaw diff| above this counts as outside the (zero) jaw reach
EE_SLICE = STATE_LAYOUT["ee_pos"]


@dataclass
class ReplayedEpisode:
    """One demo replayed in the eval env."""

    observations: list[dict[str, np.ndarray]]  # T + 1 frames (state + image keys), start to end
    delta: np.ndarray  # (T, 4) env actions fed to the env
    goal: np.ndarray  # (T, 4) float64 absolute hand goal and jaw
    reward: np.ndarray  # (T,) sparse reward
    terminated: bool
    truncated: bool
    success: bool
    cause: str  # env termination cause at the last step ("" = still running or no rule on)
    data_ended: bool  # the stored actions ran out before the env ended the episode
    max_state_dev: float  # replayed vs stored state, over the steps before the retreat
    goal_roundtrip_dev: float  # |to_delta_action(goal) - delta|, the largest entry


def replay_demo(
    env: AdamUPickPlaceEnv, episode: dict[str, Any], camera_map: dict[str, str], keys: list[str]
) -> ReplayedEpisode:
    """Replay a stored episode from its start snapshot and keep every frame.

    The stored executed action is the env input (limiter and action noise are off in the eval env),
    and its absolute goal is `ee + delta * max_delta` from the float64 hand position, unclamped.

    Args:
        env: Env from `make_eval_env` with all cameras of `camera_map`.
        episode: Raw episode from `read_shard`.
        camera_map: Env camera name to dataset image key.
        keys: Dataset image keys, in observation order.
    """
    env.task.max_steps = max(env.task.max_steps, int(episode["meta"]["max_steps"]))
    observation = reset_episode(env, 0, episode["start_snapshot"], camera_map, keys, True)
    observations = [observation]
    deltas, goals, rewards = [], [], []
    max_dev, roundtrip, terminated, truncated, success = 0.0, 0.0, False, False, False
    cause = ""
    stored = np.clip(episode["action"], -1.0, 1.0).astype(np.float32)

    for t, delta in enumerate(stored):
        max_dev = max(max_dev, float(np.abs(observation["state"] - episode["state"][t]).max()))
        hand = env.ee_pos().copy()
        goal_xyz = hand + delta[:3].astype(np.float64) * env.task.max_delta
        full_goal = np.concatenate([goal_xyz, delta[3:].astype(np.float64)])
        rebuilt = to_delta_action(full_goal, hand, env.task.max_delta)
        roundtrip = max(roundtrip, float(np.abs(rebuilt - delta).max()))
        result = step_collapsed(env, delta, camera_map)
        observation = result["observation"]
        observations.append(observation)
        deltas.append(delta)
        goals.append(full_goal)
        terminated, truncated, success = (
            result["terminated"],
            result["truncated"],
            result["success"],
        )
        cause = result["termination_cause"]
        rewards.append(SUCCESS_REWARD if success else 0.0)

        if terminated or truncated:
            break

    return ReplayedEpisode(
        observations,
        np.stack(deltas),
        np.stack(goals),
        np.asarray(rewards, dtype=np.float32),
        terminated,
        truncated,
        success,
        cause,
        not (terminated or truncated),
        max_dev,
        roundtrip,
    )


def episode_features(
    base: FrozenBase, observations: list[dict[str, np.ndarray]], seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    """Conditioning vectors and base actions of every frame of an episode.

    This is the offline path of the two things the collector computes online. Frame t is
    conditioned on [frame(t-1), frame(t)] (the first frame twice); the base is queried at frames
    0, 16, 32, ... with sampling noise seeded by (seed, query index), and the base action of frame
    t is entry t mod 16 of the latest chunk.

    Args:
        base: The frozen base policy.
        observations: Frames of the episode under the dataset image keys (state + image keys).
        seed: Episode seed (the scene seed the demo was recorded with).

    Returns:
        (cond (N, cond_dim) float32 on the policy device, a_base (N, 4) float32).
    """
    frames = base.encode_frames(observations)
    previous = torch.cat([frames[:1], frames[:-1]])
    cond = torch.cat([previous, frames], dim=1)
    length = base.chunk_length
    starts = range(0, len(observations), length)
    queries = [(observations[max(t - 1, 0)], observations[t], seed, t // length) for t in starts]
    chunks = base.query_chunks(queries)
    a_base = np.stack([chunks[t // length][t % length] for t in range(len(observations))])
    return cond, a_base


def reach_statistics(
    a_final: np.ndarray, a_base: np.ndarray, obs: np.ndarray, scale: np.ndarray, max_delta: float
) -> dict[str, Any]:
    """How much of the demo's correction a residual of `scale` could express.

    Args:
        a_final: (N, 4) demo action as an absolute hand goal [m] and jaw.
        a_base: (N, 4) base action of the same steps.
        obs: (N, 31) privileged states (hand position for the saturation share).
        scale: (4,) residual reach per dim (a zero entry means no reach).
        max_delta: Hand travel per unit env action [m].
    """
    gap = a_final - a_base
    outside = np.abs(gap) > np.where(scale > 0, scale, REACH_TOLERANCE_JAW)
    base_far = np.abs(a_base[:, :3] - obs[:, EE_SLICE]) > max_delta
    names = ("x", "y", "z", "jaw")
    return {
        "outside_reach_share": {n: float(outside[:, i].mean()) for i, n in enumerate(names)},
        "xyz_all_inside_reach_share": float((~outside[:, :3]).all(axis=1).mean()),
        "gap_abs_median_mm": {
            n: float(1000 * np.median(np.abs(gap[:, i]))) for i, n in enumerate(names[:3])
        },
        "gap_abs_p90_mm": {
            n: float(1000 * np.quantile(np.abs(gap[:, i]), 0.9)) for i, n in enumerate(names[:3])
        },
        "jaw_gap_abs_mean": float(np.abs(gap[:, 3]).mean()),
        "base_goal_beyond_one_step_share": {
            n: float(base_far[:, i].mean()) for i, n in enumerate(names[:3])
        },
        "base_goal_beyond_one_step_any_xyz": float(base_far.any(axis=1).mean()),
    }


def _npz_episodes(stored: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Row range, source and terminal flag of every episode in the old RLPD buffer.

    Args:
        stored: Open npz of `corrected_manual_diffusion.npz`.
    """
    episode_id, terminals = stored["episode_id"], stored["terminals"]
    out = []

    for index in np.unique(episode_id):
        rows = np.flatnonzero(episode_id == index)
        out.append(
            {
                "rows": rows,
                "source": int(stored["source_tag"][rows[0]]),
                "terminal": bool(terminals[rows[-1]]),
            }
        )

    return out


def replay_under_rules(
    env: AdamUPickPlaceEnv,
    episode: dict[str, Any],
    rules: dict[str, Any],
    camera_map: dict[str, str],
    keys: list[str],
) -> ReplayedEpisode:
    """`replay_demo` with the env's failure-rule fields replaced for this replay only.

    Args:
        env: Env from `make_eval_env`.
        episode: Raw episode from `read_shard`.
        rules: TaskConfig failure-rule fields to set (see `FAILURE_RULE_OVERRIDES`).
        camera_map: Env camera name to dataset image key.
        keys: Dataset image keys, in observation order.
    """
    original = env.task
    env.task = replace(original, **rules)

    try:
        return replay_demo(env, episode, camera_map, keys)
    finally:
        env.task = original


def outcome_of(replayed: ReplayedEpisode) -> str:
    """Outcome label of a replayed episode, one of `OUTCOMES`.

    A failure needs the env to end the episode: stored actions that simply run out (or the time
    limit) give "truncated", which the critic bootstraps through and which earns no reward.

    Args:
        replayed: The episode replayed under the rules that define the outcome.
    """

    if replayed.success:
        return "success"

    if replayed.terminated:
        return replayed.cause if replayed.cause in OUTCOMES else "other_failure"

    return "truncated"


def _episode_sources(
    legacy_npz: Path, legacy_sources: dict[str, list[Path]], review_dir: Path
) -> list[tuple[str, int, list[Path], list[dict[str, Any]] | None]]:
    """Source groups in buffer order: name, tag, shard files and, for legacy sources, their entries.

    Args:
        legacy_npz: State-only RLPD buffer; it names the episodes of the legacy sources in order.
        legacy_sources: Source name -> shard files, in the order the RLPD buffer was built.
        review_dir: Directory of the extra review shards (failures recorded with a human takeover).
    """
    stored = np.load(legacy_npz, allow_pickle=False)
    names = [str(n) for n in stored["source_names"]]
    assert names == list(legacy_sources), f"buffer sources {names} != {list(legacy_sources)}"
    legacy = _npz_episodes(stored)
    groups: list[tuple[str, int, list[Path], list[dict[str, Any]] | None]] = []
    cursor = 0

    for tag, name in enumerate(names):
        shards = legacy_sources[name]
        count = sum(len(read_shard(shard)[0]) for shard in shards)
        groups.append((name, tag, shards, legacy[cursor : cursor + count]))
        cursor += count

    assert cursor == len(legacy), f"{cursor} raw episodes vs {len(legacy)} legacy episodes"
    groups.append((REVIEW_SOURCE, len(names), list_shards(review_dir), None))
    return groups


def _actor_columns(episode: dict[str, Any], length: int) -> dict[str, np.ndarray]:
    """Per-transition actor code and intervention flag of the first `length` stored steps.

    Args:
        episode: Raw episode; review episodes carry `meta["actor"]` ("policy" / "human") and
            `meta["intervention"]`, demos carry neither (actor `ACTOR_DEMO`, no intervention).
        length: Transitions the replay produced.
    """
    meta = episode["meta"]

    if "actor" not in meta:
        return {
            "actor": np.full(length, ACTOR_CODES["demo"], np.int8),
            "intervention": np.zeros(length, bool),
        }

    actor = np.array([ACTOR_CODES[a] for a in meta["actor"]], np.int8)[:length]
    intervention = np.asarray(meta["intervention"], bool)[:length]
    return {"actor": actor, "intervention": intervention}


def build_residual_offline(
    base: FrozenBase,
    legacy_npz: Path,
    review_dir: Path,
    task: dict[str, Any],
    legacy_sources: dict[str, list[Path]],
    out_path: Path,
    randomization: str,
    image_size: int,
    scale: np.ndarray,
    original_rules: dict[str, Any],
    exclude_seeds: tuple[int, ...] = (),
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Replay every episode under the training failure rules with images and write the npz.

    Sources: the episodes of the legacy RLPD buffer (successes and the ones it dropped) and the
    review shards of failures with human takeover. Every episode is replayed from its start
    snapshot in the eval env, which runs the rules of `task`; the replay stops at the step where
    the env ends the episode (success or failure rule), so the stored row count is the replayed
    length. An episode that is only cut at the end of its data is `truncated`: reward 0 and the
    critic bootstraps. A review episode is excluded when it is in `exclude_seeds` or when it
    replays as a success under `original_rules`.

    Args:
        base: The frozen base policy.
        legacy_npz: Old state-only buffer; it names the legacy episodes and their terminal flags.
        review_dir: Directory of the review shards.
        task: Eval task dict with the training rules and render setting in its eval_overrides.
        legacy_sources: Source name -> shard files of the RLPD buffer, in its order.
        out_path: Output .npz; the manifest goes next to it as .json.
        randomization: Randomization preset of the eval env.
        image_size: Square camera side [px].
        scale: (4,) residual reach per action dim, for the reach statistics.
        original_rules: Failure-rule fields that restore the original success rule.
        exclude_seeds: Review episode seeds to leave out.
        max_episodes: Stop after this many episodes per source (smoke builds); None keeps all.

    Returns:
        The manifest (counts per source and outcome, checks, reach statistics).
    """
    fields, scene = split_scene(task)
    camera_map = scene["camera_to_dataset_key"]
    keys = list(camera_map.values())
    env = make_eval_env(randomization, list(camera_map), image_size, fields)
    stored = np.load(legacy_npz, allow_pickle=False)
    groups = _episode_sources(legacy_npz, legacy_sources, review_dir)
    columns: dict[str, list[np.ndarray]] = {}
    manifest: dict[str, Any] = {"sources": {}, "checks": {}, "excluded": [], "relabelled": []}
    worst = {"vs_raw_state": 0.0, "vs_legacy_obs": 0.0, "goal_roundtrip": 0.0}
    episode_index = 0

    for name, tag, shards, legacy in groups:
        counts: dict[str, Any] = {"episodes": 0, "excluded": 0, "transitions": 0, "outcomes": {}}
        position = 0

        for shard in shards:
            for episode in read_shard(shard)[0]:
                entry = legacy[position] if legacy is not None else None
                position += 1
                seed = int(episode["meta"]["seed"])
                ident = {"source": name, "shard": shard.name, "seed": seed}
                counts["episodes"] += 1

                if max_episodes is not None and counts["episodes"] > max_episodes:
                    continue

                if entry is not None:
                    start_dev = float(
                        np.abs(stored["obs"][entry["rows"][0]] - episode["state"][0]).max()
                    )
                    assert start_dev == 0.0, f"legacy episode of {shard} differs from the raw shard"

                replayed = replay_demo(env, episode, camera_map, keys)
                outcome = outcome_of(replayed)

                if entry is None:
                    original = replay_under_rules(env, episode, original_rules, camera_map, keys)
                    assert replayed.max_state_dev <= STATE_TOLERANCE, f"{ident}: replay != stored"

                    if seed in exclude_seeds or original.success:
                        counts["excluded"] += 1
                        manifest["excluded"].append(
                            {**ident, "replays_as_success_original_rules": original.success,
                             "expanded_rules_outcome": outcome}
                        )  # fmt: skip
                        continue

                if entry is not None and entry["terminal"] and outcome != "success":
                    manifest["relabelled"].append(
                        {**ident, "now": outcome, "cut_at": len(replayed.delta)}
                    )

                n = len(replayed.delta)

                if entry is not None:
                    legacy_obs = stored["obs"][entry["rows"]][:n]
                    replay_obs = np.stack([o["state"] for o in replayed.observations[:-1]])
                    worst["vs_legacy_obs"] = max(
                        worst["vs_legacy_obs"], float(np.abs(replay_obs - legacy_obs).max())
                    )

                worst["vs_raw_state"] = max(worst["vs_raw_state"], replayed.max_state_dev)
                worst["goal_roundtrip"] = max(worst["goal_roundtrip"], replayed.goal_roundtrip_dev)
                rows = _episode_rows(base, replayed, seed)
                rows.update(_actor_columns(episode, n))
                rows["source_tag"] = np.full(n, tag, np.int8)
                rows["outcome"] = np.full(n, OUTCOMES.index(outcome), np.int8)
                rows["episode_id"] = np.full(n, episode_index, np.int32)

                for key, value in rows.items():
                    columns.setdefault(key, []).append(value)

                episode_index += 1
                counts["transitions"] += n
                bucket = counts["outcomes"].setdefault(outcome, {"episodes": 0, "transitions": 0})
                bucket["episodes"] += 1
                bucket["transitions"] += n

        manifest["sources"][name] = counts

    env.close()
    arrays = {key: np.concatenate(value) for key, value in columns.items()}
    arrays["source_names"] = np.array([g[0] for g in groups])
    arrays["outcome_names"] = np.array(OUTCOMES)
    arrays["actor_names"] = np.array(list(ACTOR_CODES))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    manifest["checks"] = {
        "max_state_dev_vs_raw_shard_state": worst["vs_raw_state"],
        "max_state_dev_vs_legacy_buffer_obs": worst["vs_legacy_obs"],
        "max_goal_roundtrip_dev": worst["goal_roundtrip"],
    }
    manifest["outcome_totals"] = _outcome_totals(manifest["sources"])
    manifest["totals"] = {
        "episodes_kept": episode_index,
        "transitions": int(len(arrays["reward"])),
        "success_rewards": int((arrays["reward"] > 0).sum()),
        "terminals": int(arrays["terminal"].sum()),
        "truncated_rows": int(arrays["truncated"].sum()),
        "human_steps": int((arrays["actor"] == ACTOR_CODES["human"]).sum()),
        "feature_dim": int(arrays["feat"].shape[1]),
    }
    manifest["reach"] = reach_statistics(
        arrays["action"], arrays["a_base"], arrays["obs"], scale, 0.015
    )
    manifest["output"] = str(out_path)
    return manifest


def _outcome_totals(sources: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Episodes and transitions per outcome over every source.

    Args:
        sources: `manifest["sources"]`.
    """
    totals: dict[str, dict[str, int]] = {}

    for counts in sources.values():
        for outcome, bucket in counts["outcomes"].items():
            total = totals.setdefault(outcome, {"episodes": 0, "transitions": 0})
            total["episodes"] += bucket["episodes"]
            total["transitions"] += bucket["transitions"]

    return totals


def _episode_rows(base: FrozenBase, replayed: ReplayedEpisode, seed: int) -> dict[str, np.ndarray]:
    """Transition arrays of one replayed demo, in the layout the online collector stores.

    A terminal row repeats its own features as the next ones, as the collector does (the critic
    target drops them). A row that only ends the stored data is `truncated`, not terminal: its next
    features are the real next frame and the critic bootstraps.

    Args:
        base: The frozen base policy.
        replayed: The replayed episode.
        seed: Episode seed for the base queries.
    """
    cond, a_base_all = episode_features(base, replayed.observations, seed)
    n = len(replayed.delta)
    length = base.chunk_length
    position = np.arange(n + 1) % length
    states = np.stack([o["state"] for o in replayed.observations])
    cond = cond.half().cpu().numpy()
    terminal = np.zeros(n, np.float32)
    terminal[-1] = float(replayed.terminated)
    ends = terminal.astype(bool)
    next_feat = np.where(ends[:, None], cond[:n], cond[1:])
    next_a_base = np.where(ends[:, None], a_base_all[:n], a_base_all[1:])
    next_chunk = np.where(ends, position[:n], position[1:])
    return {
        "obs": states[:-1],
        "feat": cond[:n],
        "a_base": a_base_all[:n],
        "chunk": position[:n].astype(np.int64),
        "action": replayed.goal.astype(np.float32),
        "delta_action": replayed.delta,
        "reward": replayed.reward,
        "terminal": terminal,
        "truncated": np.array([False] * (n - 1) + [replayed.truncated or replayed.data_ended]),
        "next_obs": states[1:],
        "next_feat": next_feat,
        "next_a_base": next_a_base.astype(np.float32),
        "next_chunk": next_chunk.astype(np.int64),
        "step_in_episode": np.arange(n, dtype=np.int32),
        "seed": np.full(n, seed, np.int64),
    }


def verify_online_equals_offline(
    base: FrozenBase, workers: ResidualEnvWorkers, seed: int, n_steps: int
) -> dict[str, float]:
    """Feature and base-action agreement of the online collector path and the offline path.

    The collector runs the base alone for `n_steps` policy steps from the reset of `seed` through
    the worker process; its recorded frames then go through `episode_features` (batched encode,
    chunk queries from the whole frame list). Both paths round the features to float16, as stored.

    Args:
        base: The frozen base policy.
        workers: Started residual env workers (slot 0 is used).
        seed: Reset seed of the checked episode.
        n_steps: Policy steps to run; the check covers 1 + n_steps frames.
    """
    collector = ResidualCollector(
        workers, base, None, None, iter([seed]), residual=False, record_trace=True
    )
    collector.start()

    for _ in range(n_steps):
        if collector.slots[0] is None:
            break

        collector.step()

    trace = collector.slots[0].trace if collector.slots[0] is not None else []
    observations = [t["observation"] for t in trace]
    cond, a_base = episode_features(base, observations, seed)
    online_cond = np.stack([t["cond"] for t in trace])
    online_base = np.stack([t["a_base"] for t in trace])
    offline_cond = cond.half().float().cpu().numpy()
    return {
        "frames_compared": len(trace),
        "max_abs_cond_diff_fp16": float(np.abs(online_cond - offline_cond).max()),
        "share_cond_entries_differing": float((online_cond != offline_cond).mean()),
        "max_abs_a_base_diff": float(np.abs(online_base - a_base).max()),
    }


def verify_worker_replay(
    workers: ResidualEnvWorkers,
    episode: dict[str, Any],
    replayed: ReplayedEpisode,
    n_steps: int,
) -> dict[str, float]:
    """The online worker, fed the demo's absolute goals, reproduces the offline replay frames.

    Args:
        workers: Started residual env workers (slot 0 is used).
        episode: The raw episode that `replayed` came from.
        replayed: Its offline replay.
        n_steps: Policy steps to compare.
    """
    observation = workers.reset({0: (0, episode["start_snapshot"], False)})[0]
    worst_pixel = 0.0
    worst_state = float(np.abs(replayed.observations[0]["state"] - observation["state"]).max())

    for t in range(min(n_steps, len(replayed.goal))):
        result = workers.step({0: replayed.goal[t]})[0]
        expected, got = replayed.observations[t + 1], result["observation"]
        worst_state = max(worst_state, float(np.abs(expected["state"] - got["state"]).max()))

        for key in got:
            if key == "state":
                continue

            diff = np.abs(expected[key].astype(np.int16) - got[key].astype(np.int16)).max()
            worst_pixel = max(worst_pixel, float(diff))

        if result["terminated"] or result["truncated"]:
            break

    return {"max_state_dev": worst_state, "max_pixel_dev": worst_pixel}


def write_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Write the manifest JSON.

    Args:
        manifest: Output of `build_residual_offline` plus any extra checks.
        path: Output .json.
    """
    path.write_text(json.dumps(manifest, indent=2, default=str))
