"""Environment plumbing for recurrent PPO: in-env auto-reset, vector env builder, episode summaries."""

from dataclasses import replace
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

from adamu_pnp.sim.env import REWARD_TERMS, AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

# Order of the per-episode vector the auto-reset wrapper puts in `info["ep_vec"]`.
EPISODE_KEYS = (
    "grasped",
    "carried",
    "dropped",
    "placed",
    "left_flipped",
    "xy_err_mm",
    "tilt_deg",
    "episode_len",
    "mean_action_change",
    "hand_move_change",
    "largest_move_change",
    "gripper_open_close_count",
    "hand_lift_started",
    "speed_capped_share",
    "return",
    "terminated",
    "edge_start",
    "became_flat",
    "steps_to_flat",
    "lifted_while_on_edge",
    "stopped_for_edge_lift",
    "toppled",
    "closed_on_edge",
    "push_distance_mm",
    *(f"reward_{term}" for term in REWARD_TERMS),
)
EDGE_RULE_KEYS = ("lifted_while_on_edge", "stopped_for_edge_lift", "toppled", "closed_on_edge")
OUTCOME_KEYS = ("grasped", "carried", "dropped", "placed", "left_flipped", "hand_lift_started")
SUCCESS_TOLERANCES_MM = (2.0, 3.0, 5.0, 10.0, 15.0)


class EpisodeAutoResetWrapper(gym.Wrapper):
    """Resets inside the env when an episode ends, and reports the finished episode in `info`.

    Scripted steps (the env's autoretreat) are stepped through inside the step that started
    them, since the policy's actions are ignored there: the policy sees one transition whose
    reward is the sum over the script (its success bonus included). On the last step of an
    episode the returned observation is already the next episode's first one. `info["final_obs"]` holds the true last observation (needed to bootstrap a time-limit cut),
    and `info["ep_vec"]` the episode summary in `EPISODE_KEYS` order. Use it under a vector env
    built with AutoresetMode.DISABLED so nothing resets twice.
    """

    def __init__(self, env: gym.Env, episode_seeds: tuple[int, int] | None = None) -> None:
        """Wrap the env.

        Args:
            env: Env whose `info["episode_metrics"]` appears at episode end.
            episode_seeds: (start, stride): the k-th episode of this env is reset with seed
                start + stride * k, for exact held-out evaluation. None keeps the env's own stream.
        """
        super().__init__(env)
        self.episode_seeds = episode_seeds
        self.episode_index = 0
        self.episode_return = 0.0
        self.episode_terms = dict.fromkeys(REWARD_TERMS, 0.0)

    def set_action_rate_limit(self, limit: float) -> None:
        """Set the rate limiter on the executed xyz action of the wrapped env.

        Args:
            limit: Largest |change| per xyz dim and control step of the executed action, in action
                units ([-1, 1] scale); <= 0 = no limit. Takes effect from the next step on.
        """
        self.env.unwrapped.task.action_rate_limit = float(limit)

    def set_scene(self, randomization: dict[str, Any], task: dict[str, Any]) -> None:
        """Replace fields of the wrapped env's randomization and task, from the next reset on.

        Args:
            randomization: Randomization field -> value (e.g. {"p_nut_on_side": 0.25}); lists are
                turned into tuples.
            task: TaskConfig field -> value (e.g. {"p_start_held": 0.3}).
        """
        inner = self.env.unwrapped
        fields = {k: tuple(v) if isinstance(v, list) else v for k, v in randomization.items()}
        inner.randomization = replace(inner.randomization, **fields)

        for key, value in task.items():
            setattr(inner.task, key, value)

    def _add_terms(self, info: dict[str, Any]) -> None:
        """Add one step's named reward terms to the episode sums and drop them from `info`.

        Args:
            info: Step info with a `reward_terms` dict (term name -> value).
        """

        for key, value in info.pop("reward_terms", {}).items():
            self.episode_terms[key] += float(value)

    def _next_seed(self, seed: int | None) -> int | None:
        """Pick the reset seed: the caller's, else the next stored episode seed.

        Args:
            seed: Seed the caller passed to reset; None = take the next from `episode_seeds`.
        """

        if seed is not None or self.episode_seeds is None:
            return seed

        start, stride = self.episode_seeds
        self.episode_index += 1
        return start + stride * (self.episode_index - 1)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        """Reset and clear the episode accumulators.

        Args:
            seed: Reset seed; None uses `episode_seeds` if set, else the env's generator.
            options: Forwarded to the env.
        """
        obs, info = self.env.reset(seed=self._next_seed(seed), options=options)
        self.episode_return = 0.0
        self.episode_terms = dict.fromkeys(REWARD_TERMS, 0.0)
        return obs, info

    def step(self, action: np.ndarray) -> tuple:
        """Step; at episode end attach `final_obs` and `ep_vec`, then reset in place.

        Args:
            action: (4,) action in [-1, 1].
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        self._add_terms(info)

        while info.get("script_next") and not (terminated or truncated):
            obs, script_reward, terminated, truncated, info = self.env.step(np.zeros(4))
            reward += float(script_reward)
            self._add_terms(info)

        self.episode_return += reward

        if terminated or truncated:
            metrics = info.get("episode_metrics", {})
            values = dict(metrics)
            values.update(
                {
                    "return": self.episode_return,
                    "terminated": float(terminated),
                    **{f"reward_{k}": v for k, v in self.episode_terms.items()},
                }
            )
            info["ep_vec"] = np.array(
                [float(values.get(key, 0.0)) for key in EPISODE_KEYS], dtype=np.float32
            )
            info["final_obs"] = obs
            info.pop("episode_metrics", None)
            obs, _ = self.reset()

        return obs, reward, terminated, truncated, info


def make_env(
    task: TaskConfig,
    randomization: Randomization,
    episode_seeds: tuple[int, int] | None,
) -> gym.Env:
    """Build one wrapped training/eval env (runs inside a worker process).

    Args:
        task: Task definition.
        randomization: Perturbation ranges.
        episode_seeds: See `EpisodeAutoResetWrapper`.
    """
    return EpisodeAutoResetWrapper(AdamUPickPlaceEnv(task, randomization), episode_seeds)


def make_vector_env(
    task: TaskConfig,
    randomization: Randomization,
    n_envs: int,
    eval_seed_start: int | None = None,
) -> AsyncVectorEnv:
    """N subprocess envs with in-env auto-reset.

    Args:
        task: Task definition.
        randomization: Perturbation ranges.
        n_envs: Number of worker processes (one CPU core each).
        eval_seed_start: If set, env i runs episodes with seeds start + i + k * n_envs, so the
            first `n` episodes finished across envs cover exactly the seeds start .. start + n - 1.
    """
    factories = []

    for i in range(n_envs):
        episode_seeds = None if eval_seed_start is None else (eval_seed_start + i, n_envs)
        factories.append(partial(make_env, task, randomization, episode_seeds))

    return AsyncVectorEnv(factories, autoreset_mode=AutoresetMode.DISABLED)


def success_flags(
    columns: dict[str, np.ndarray], max_tilt_deg: float, require_placed: bool
) -> dict[str, np.ndarray]:
    """Per-episode success@k mm booleans from the final xy error and tilt.

    Args:
        columns: EPISODE_KEYS name -> (E,) values.
        max_tilt_deg: Flatness limit (task.success_max_tilt_deg).
        require_placed: Success v2: the episode must also have ended placed (hold and retreat
            done), so a nut that merely sits near the target at the time limit does not count.
    """
    ok = columns["tilt_deg"] <= max_tilt_deg

    if require_placed:
        ok = ok & (columns["placed"] > 0.5)

    return {
        f"success_{tolerance:g}mm": ok & (columns["xy_err_mm"] <= tolerance)
        for tolerance in SUCCESS_TOLERANCES_MM
    }


def edge_summary(
    ep_vecs: np.ndarray, max_tilt_deg: float, require_placed: bool = False, edge: bool = True
) -> dict[str, float]:
    """Metrics of the episodes that started standing on a side face .

    Args:
        ep_vecs: (E, len(EPISODE_KEYS)) rows from `info["ep_vec"]`.
        max_tilt_deg: Flatness limit for the success@mm rates.
        require_placed: Count success@mm only for episodes that ended placed (success v2).
        edge: False selects the flat starts (nut lying on a hex face) instead of the edge starts.

    Returns:
        {"n_episodes": n} and, when n > 0, placed, success_<k>mm, grasped, dropped, became_flat
        (tilt <= limit at some step) and steps_to_flat (mean over the episodes that became flat;
        NaN if none did).
    """
    on_edge = ep_vecs[:, EPISODE_KEYS.index("edge_start")] > 0.5
    selected = on_edge if edge else ~on_edge
    summary = {"n_episodes": float(selected.sum())}

    if not selected.any():
        return summary

    rows = ep_vecs[selected]
    base = episode_summary(rows, max_tilt_deg, require_placed)

    for key in (
        "placed",
        "grasped",
        "carried",
        "dropped",
        "success_2mm",
        "success_3mm",
        "success_5mm",
        "success_10mm",
        "success_15mm",
    ):
        summary[key] = base[key]

    for key in EDGE_RULE_KEYS:
        summary[key] = base[key]

    flat = rows[:, EPISODE_KEYS.index("became_flat")]
    steps = rows[:, EPISODE_KEYS.index("steps_to_flat")]
    summary["became_flat"] = float(flat.mean())
    summary["push_distance_mm"] = float(rows[:, EPISODE_KEYS.index("push_distance_mm")].mean())
    summary["steps_to_flat"] = (
        float(steps[flat > 0.5].mean()) if (flat > 0.5).any() else float("nan")
    )
    return summary


def episode_summary(
    ep_vecs: np.ndarray, max_tilt_deg: float, require_placed: bool = False
) -> dict[str, float]:
    """Mean metrics over finished episodes.

    Args:
        ep_vecs: (E, len(EPISODE_KEYS)) rows from `info["ep_vec"]`; E > 0.
        max_tilt_deg: Flatness limit for the success@mm rates (task.success_max_tilt_deg).
        require_placed: Count success@mm only for episodes that ended placed (success v2).

    Returns:
        Means of the outcome flags, return, length, action rate, xy error and tilt, plus
        success_<k>mm, nut_stayed_during_lift (placed / hand_lift_started; NaN if no retreat started),
        and the smoothness keys smooth/hand_move_change, smooth/largest_move_change (95th percentile
        over episodes of the per-episode max |da| per xyz dim), smooth/gripper_open_close_count and
        smooth/speed_capped_share.
    """
    columns = {key: ep_vecs[:, i] for i, key in enumerate(EPISODE_KEYS)}
    summary = {key: float(columns[key].mean()) for key in OUTCOME_KEYS}
    summary["return"] = float(columns["return"].mean())
    summary["episode_len"] = float(columns["episode_len"].mean())
    summary["mean_action_change"] = float(columns["mean_action_change"].mean())

    for key in EDGE_RULE_KEYS:
        summary[key] = float(columns[key].mean())

    summary["became_flat"] = float(columns["became_flat"].mean())
    summary["push_distance_mm"] = float(columns["push_distance_mm"].mean())
    summary["xy_err_mm"] = float(columns["xy_err_mm"].mean())
    summary["tilt_deg"] = float(columns["tilt_deg"].mean())

    for key, flag in success_flags(columns, max_tilt_deg, require_placed).items():
        summary[key] = float(flag.mean())

    summary["smooth/hand_move_change"] = float(columns["hand_move_change"].mean())
    summary["smooth/largest_move_change"] = float(np.percentile(columns["largest_move_change"], 95))
    summary["smooth/gripper_open_close_count"] = float(columns["gripper_open_close_count"].mean())
    summary["smooth/speed_capped_share"] = float(columns["speed_capped_share"].mean())
    started = columns["hand_lift_started"] > 0.5
    survived = np.logical_and(started, columns["placed"] > 0.5)
    summary["nut_stayed_during_lift"] = (
        float(survived.sum() / started.sum()) if started.any() else float("nan")
    )
    summary["n_episodes"] = float(len(ep_vecs))
    return summary
