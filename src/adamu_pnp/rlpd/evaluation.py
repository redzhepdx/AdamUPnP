"""Deterministic held-out evaluation of the RLPD actor, plus one short video."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from adamu_pnp.lazy import lazy_import
from adamu_pnp.rl.envs import make_vector_env
from adamu_pnp.rlpd.agent import SacAgent
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

imageio = lazy_import("imageio.v2")


def eval_task(task: TaskConfig) -> TaskConfig:
    """The task as eval runs it: no curriculum start, edge rule off.

    Args:
        task: Training task.
    """
    return replace(task, p_start_held=0.0, edge_rule=False)


@torch.no_grad()
def evaluate_actor(
    agent: SacAgent,
    task: TaskConfig,
    randomization: Randomization,
    n_episodes: int,
    seed_start: int,
    n_envs: int,
) -> np.ndarray:
    """Run tanh(mean) on seeds seed_start .. seed_start + n_episodes - 1.

    Args:
        agent: Agent whose actor is tested.
        task: Task of the episodes (see `eval_task`).
        randomization: Perturbation ranges; the seeds are held out from training.
        n_episodes: Number of episodes, one per seed.
        seed_start: First reset seed.
        n_envs: Parallel worker processes.

    Returns:
        (n_episodes, len(EPISODE_KEYS)) per-episode summaries.
    """
    device = next(agent.parameters()).device
    n_envs = min(n_envs, n_episodes)
    quota = np.array([n_episodes // n_envs + (i < n_episodes % n_envs) for i in range(n_envs)])
    done_count = np.zeros(n_envs, dtype=int)
    envs = make_vector_env(eval_task(task), randomization, n_envs, seed_start)
    results: list[np.ndarray] = []

    try:
        obs, _ = envs.reset()

        while (done_count < quota).any():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            action = agent.act(obs_t, deterministic=True).cpu().numpy()
            obs, _, terminated, truncated, info = envs.step(action)

            for i in np.flatnonzero(np.logical_or(terminated, truncated)):
                if done_count[i] < quota[i]:
                    results.append(info["ep_vec"][i])
                    done_count[i] += 1
    finally:
        envs.close()

    return np.stack(results)


@torch.no_grad()
def record_actor_video(
    agent: SacAgent,
    task: TaskConfig,
    randomization: Randomization,
    seed: int,
    path: Path,
    size: tuple[int, int] = (128, 160),
    frame_stride: int = 2,
) -> Path:
    """One deterministic episode as a short low-resolution mp4 (front camera).

    Args:
        agent: Agent whose actor is shown.
        task: Task of the episode (see `eval_task`).
        randomization: Perturbation ranges.
        seed: Reset seed of the shown episode.
        path: Output .mp4 (overwritten).
        size: (height, width) in pixels.
        frame_stride: Keep every this-many-th control step.
    """
    device = next(agent.parameters()).device
    env = AdamUPickPlaceEnv(eval_task(task), randomization)
    frames = []

    try:
        obs, _ = env.reset(seed=seed)

        for t in range(task.max_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)[None]
            action = agent.act(obs_t, deterministic=True)[0].cpu().numpy()
            obs, _, terminated, truncated, _ = env.step(action)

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
