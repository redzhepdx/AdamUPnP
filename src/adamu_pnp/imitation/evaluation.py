"""Closed-loop evaluation of an IL policy: the 5 episode metrics, success at 2/3/5 mm, latency."""

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from adamu_pnp.imitation.action_space import to_delta_action
from adamu_pnp.imitation.policy import ImitationPolicy
from adamu_pnp.lazy import lazy_import
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.stats import wilson_interval

imageio = lazy_import("imageio.v2")

SUCCESS_TOLERANCES_MM = (2, 3, 5, 10, 15)
FLAG_METRICS = ("grasped", "carried", "dropped", "placed", "left_flipped")


def load_snapshot_buffer(path: Path) -> list[dict[str, Any]]:
    """Read a pickled list of `env.get_snapshot()` dicts.

    Args:
        path: File written with pickle.dump(list_of_snapshots, file).
    """
    with open(path, "rb") as handle:
        return pickle.load(handle)


def success_at_tolerances(env: AdamUPickPlaceEnv, final_info: dict[str, Any]) -> dict[int, bool]:
    """Success under each xy tolerance, graded from how the episode ended.

    When task.success_needs_episode_end is set (autoretreat): the episode ended placed (latched at the end
    of the retreat, or after the hold) and the final xy error is within the tolerance and the nut
    flat. The retreat starts at the env's own success_xy_tol, so tolerances wider than that grade
    the same episodes; set success_xy_tol to the widest tolerance to grade those on their own.
    Otherwise: the final state is placed now with the tolerance swapped in.

    Args:
        env: Env at the end of an episode; its task's `success_xy_tol` is restored afterwards.
        final_info: Info of the episode's last step.
    """
    task = env.task
    result = {}

    if task.success_needs_episode_end:
        flat = final_info["tilt_deg"] <= task.success_tilt_limit_deg

        for tolerance_mm in SUCCESS_TOLERANCES_MM:
            within = final_info["xy_err_mm"] <= tolerance_mm
            result[tolerance_mm] = bool(final_info["placed"] and within and flat)

        return result

    original = task.success_xy_tol

    for tolerance_mm in SUCCESS_TOLERANCES_MM:
        task.success_xy_tol = tolerance_mm / 1000.0
        result[tolerance_mm] = env.is_placed_now()

    task.success_xy_tol = original
    return result


def rollout_imitation_episode(
    env: AdamUPickPlaceEnv,
    policy: ImitationPolicy,
    seed: int,
    snapshot: dict[str, Any] | None = None,
    record_video: bool = False,
    absolute_goal: bool = False,
) -> dict[str, Any]:
    """Run one episode with the IL policy.

    Args:
        env: Env built with the cameras the policy was trained on.
        policy: The policy under test.
        seed: Reset seed; ignored when `snapshot` is given.
        snapshot: Start from this `env.get_snapshot()` state instead of a fresh reset.
        record_video: Keep the camera frames, cameras side by side, as (T, H, W * n_cameras, 3).
        absolute_goal: The policy outputs a world hand goal in `action[:3]` (the dataset's
            `action_space`); each step converts it with the hand position measured at that step.

    Returns:
        episode_metrics dict plus "success_at_mm" ({2: bool, 3: bool, 5: bool}) and "frames".
    """

    if snapshot is None:
        observation, _ = env.reset(seed=seed)
    else:
        observation, _ = env.reset_to_snapshot(snapshot, fresh_budget=True)

    policy.reset()
    frames = []
    info: dict[str, Any] = {}

    for _ in range(env.task.max_steps):
        if record_video:
            frames.append(np.concatenate([observation[c] for c in env.cameras], axis=1))

        action = policy(observation)

        if absolute_goal:
            action = to_delta_action(action, env.ee_pos(), env.task.max_delta)

        observation, _, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    metrics = dict(info["episode_metrics"])
    metrics["success_at_mm"] = success_at_tolerances(env, info)
    metrics["frames"] = np.stack(frames) if frames else None
    return metrics


def summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-episode metrics; every rate carries its n and a Wilson 95 % interval.

    Args:
        episodes: Outputs of `rollout_imitation_episode`.
    """
    n = len(episodes)
    summary: dict[str, float] = {"n_episodes": n}

    for name in FLAG_METRICS:
        summary[f"{name}_rate"] = float(np.mean([e[name] for e in episodes]))

    for tolerance_mm in SUCCESS_TOLERANCES_MM:
        successes = sum(e["success_at_mm"][tolerance_mm] for e in episodes)
        low, high = wilson_interval(successes, n)
        summary[f"success_{tolerance_mm}mm"] = successes / n
        summary[f"success_{tolerance_mm}mm_ci_low"] = low
        summary[f"success_{tolerance_mm}mm_ci_high"] = high

    for name in ("xy_err_mm", "tilt_deg", "episode_len"):
        summary[f"mean_{name}"] = float(np.mean([e[name] for e in episodes]))

    # The env reports this one already averaged per episode, under its own name.
    summary["mean_action_change"] = float(np.mean([e["mean_action_change"] for e in episodes]))
    summary["median_xy_err_mm"] = float(np.median([e["xy_err_mm"] for e in episodes]))
    return summary


def save_video(frames: np.ndarray, path: Path, fps: int = 20) -> None:
    """Write (T, H, W, 3) uint8 frames as an mp4.

    Args:
        frames: Camera frames of one episode.
        path: Destination file; parent directories are created.
        fps: Frame rate [Hz].
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, list(frames), fps=fps)
