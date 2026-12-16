"""Deterministic held-out evaluation of a recurrent policy, with Wilson intervals and one short video."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from adamu_pnp.lazy import lazy_import
from adamu_pnp.rl.envs import (
    EPISODE_KEYS,
    OUTCOME_KEYS,
    episode_summary,
    make_vector_env,
    success_flags,
)
from adamu_pnp.rl.policy import GruActorCritic
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig
from adamu_pnp.stats import wilson_interval

imageio = lazy_import("imageio.v2")


@torch.no_grad()
def evaluate_gru_policy(
    model: GruActorCritic,
    task: TaskConfig,
    randomization: Randomization,
    n_episodes: int,
    seed_start: int,
    n_envs: int,
) -> np.ndarray:
    """Run the deterministic policy on seeds seed_start .. seed_start + n_episodes - 1.

    Args:
        model: Policy to test.
        task: Task for the episodes; the curriculum start (`p_start_held`) and the edge rule (early end,
            penalty, bonus) are switched off; edge lifts are still counted.
        randomization: Perturbation ranges (held-out seeds, same ranges as training).
        n_episodes: Number of episodes, one per seed.
        seed_start: First reset seed; training must never use seeds in this range.
        n_envs: Parallel worker processes.

    Returns:
        (n_episodes, len(EPISODE_KEYS)) per-episode summaries.
    """
    device = next(model.parameters()).device
    n_envs = min(n_envs, n_episodes)
    quota = np.array([n_episodes // n_envs + (i < n_episodes % n_envs) for i in range(n_envs)])
    done_count = np.zeros(n_envs, dtype=int)
    envs = make_vector_env(
        replace(task, p_start_held=0.0, edge_rule=False), randomization, n_envs, seed_start
    )
    results: list[np.ndarray] = []

    try:
        obs, _ = envs.reset()
        hidden = model.initial_state(n_envs, device)

        while (done_count < quota).any():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            out = model.act(obs_t, hidden, deterministic=True)
            obs, _, terminated, truncated, info = envs.step(out.action.cpu().numpy())
            done = np.logical_or(terminated, truncated)

            for i in np.flatnonzero(done):
                if done_count[i] < quota[i]:
                    results.append(info["ep_vec"][i])
                    done_count[i] += 1

            hidden = out.hidden * torch.as_tensor(
                1.0 - done, dtype=torch.float32, device=device
            ).unsqueeze(-1)
    finally:
        envs.close()

    return np.stack(results)


def metrics_with_intervals(
    ep_vecs: np.ndarray, max_tilt_deg: float, require_placed: bool = False
) -> dict[str, float]:
    """Means plus Wilson 95 % bounds for every rate.

    Args:
        ep_vecs: (E, len(EPISODE_KEYS)) from `evaluate_gru_policy`.
        max_tilt_deg: Flatness limit for the success@mm rates.
        require_placed: Success v2: success@mm also needs the episode to have ended placed.

    Returns:
        Flat dict: each metric, `<rate>_ci_low` / `<rate>_ci_high` for the 0/1 rates, and n_episodes.
    """
    metrics = episode_summary(ep_vecs, max_tilt_deg, require_placed)
    columns = {key: ep_vecs[:, i] for i, key in enumerate(EPISODE_KEYS)}
    flags = {key: columns[key] > 0.5 for key in OUTCOME_KEYS}
    flags.update(success_flags(columns, max_tilt_deg, require_placed))

    for key, flag in flags.items():
        low, high = wilson_interval(int(flag.sum()), len(flag))
        metrics[f"{key}_ci_low"], metrics[f"{key}_ci_high"] = max(low, 0.0), min(high, 1.0)

    return metrics


@torch.no_grad()
def record_video(
    model: GruActorCritic,
    task: TaskConfig,
    randomization: Randomization,
    seed: int,
    path: Path,
    size: tuple[int, int] = (128, 160),
    frame_stride: int = 2,
) -> Path:
    """One deterministic episode as a short low-resolution mp4 (front camera, 10 fps at stride 2).

    Args:
        model: Policy to show.
        task: Task for the episode (curriculum start off).
        randomization: Perturbation ranges.
        seed: Reset seed of the shown episode.
        path: Output .mp4 (overwritten).
        size: (height, width) in pixels.
        frame_stride: Keep every this-many-th control step.
    """
    device = next(model.parameters()).device
    env = AdamUPickPlaceEnv(replace(task, p_start_held=0.0, edge_rule=False), randomization)
    frames = []

    try:
        obs, _ = env.reset(seed=seed)
        hidden = model.initial_state(1, device)

        for t in range(task.max_steps):
            out = model.act(torch.as_tensor(obs, dtype=torch.float32, device=device)[None], hidden)
            hidden = out.hidden
            obs, _, terminated, truncated, _ = env.step(out.action[0].cpu().numpy())

            if t % frame_stride == 0:
                frames.append(env.render("front", size))

            if terminated or truncated:
                break

        frames.append(env.render("front", size))
    finally:
        env.close()

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=int(task.ctrl_hz / frame_stride))
    return path
