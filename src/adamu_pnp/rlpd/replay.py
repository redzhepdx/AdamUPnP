"""Replay stored episodes in the target env: exactness check and relabelled transitions.

An episode is stored as its start snapshot plus the executed actions. Two passes use it:

* exactness: step the episode's own task from the snapshot and compare every observation with the
  stored `state` and the end state with `final_mj_state`;
* relabel: step the target task from the same snapshot with the same actions. The physics are the
  same until the target's scripted retreat starts, so the observations stay equal; the reward, the
  terminal flag and the success flags come from the target task's rules.
"""

from typing import Any

import numpy as np

from adamu_pnp.data.episodes import SCRIPT_ID
from adamu_pnp.rl.envs import SUCCESS_TOLERANCES_MM, success_flags
from adamu_pnp.sim.env import AdamUPickPlaceEnv

ACTION_FIELDS = ("action", "command", "applied_action")


def step_collapsing_script(
    env: AdamUPickPlaceEnv, action: np.ndarray
) -> tuple[np.ndarray, float, bool, bool, dict[str, Any], int]:
    """One policy step; a scripted retreat it starts runs to its end inside the same transition.

    Mirrors `EpisodeAutoResetWrapper.step`: the reward is summed over the script and the returned
    observation is the one after its last step.

    Args:
        env: Env to step; the autoretreat script ignores the actions it is given.
        action: (4,) action in [-1, 1].

    Returns:
        (obs, summed reward, terminated, truncated, last info, number of scripted steps).
    """
    obs, reward, terminated, truncated, info = env.step(action)
    reward = float(reward)
    n_script = 0

    while info.get("script_next") and not (terminated or truncated):
        obs, script_reward, terminated, truncated, info = env.step(np.zeros(4))
        reward += float(script_reward)
        n_script += 1

    return obs, reward, bool(terminated), bool(truncated), info, n_script


def check_exact_replay(
    env: AdamUPickPlaceEnv, episode: dict[str, Any], action_field: str = "action"
) -> dict[str, float]:
    """Step the episode in an env with its own task and measure the deviation from storage.

    Args:
        env: Env built from the episode's stored task (see `task_from_stored`).
        episode: Episode dict from `read_shard`.
        action_field: Stored array fed to `env.step`: action, command or applied_action.

    Returns:
        max_state_dev (obs vs stored state over all rows), final_state_dev (mj state vs
        final_mj_state), max_reward_dev (reward vs stored reward), ended (the env ended at the last
        row), n_steps.
    """
    env.task.max_steps = int(episode["meta"]["max_steps"])
    obs, _ = env.reset_to_snapshot(episode["start_snapshot"], fresh_budget=True)
    max_state_dev, max_reward_dev = 0.0, 0.0
    ended = False

    for t, action in enumerate(episode[action_field]):
        max_state_dev = max(max_state_dev, float(np.abs(obs - episode["state"][t]).max()))
        obs, reward, terminated, truncated, _ = env.step(action)
        max_reward_dev = max(max_reward_dev, abs(float(reward) - float(episode["reward"][t])))
        ended = bool(terminated or truncated)

    final = env.get_snapshot()["mj_state"]
    return {
        "max_state_dev": max_state_dev,
        "final_state_dev": float(np.abs(final - episode["final_mj_state"]).max()),
        "max_reward_dev": max_reward_dev,
        "ended": float(ended),
        "n_steps": float(len(episode[action_field])),
    }


def relabel_episode(
    env: AdamUPickPlaceEnv, episode: dict[str, Any], action_field: str = "action"
) -> dict[str, Any]:
    """Replay the stored actions in the target env and collect its transitions.

    The target env's own time limit applies. If the target's scripted retreat starts, it runs to its
    end inside one transition (the stored actions after it are not used). If the stored actions run
    out before the target env ends, the last transition is a truncation (the critic bootstraps).

    Args:
        env: Env built from the target task (`p_start_held` 0, `edge_rule` off).
        episode: Episode dict from `read_shard`.
        action_field: Stored array used as the env input.

    Returns:
        Dict with arrays obs, action, reward, next_obs, terminal, truncated (one row per transition)
        and scalars: max_aligned_dev (obs vs stored state before the target script starts),
        target_script (the target env's retreat started), data_end_truncated, success_<k>mm flags
        and final_xy_err_mm of the replayed episode.
    """
    obs, _ = env.reset_to_snapshot(episode["start_snapshot"], fresh_budget=True)
    rows = {key: [] for key in ("obs", "action", "reward", "next_obs", "terminal", "truncated")}
    max_aligned_dev, target_script = 0.0, False
    terminated = truncated = False
    info: dict[str, Any] = {}
    actions = np.clip(episode[action_field], -1.0, 1.0).astype(np.float32)

    for t, action in enumerate(actions):
        if not target_script:
            max_aligned_dev = max(max_aligned_dev, float(np.abs(obs - episode["state"][t]).max()))

        before = obs
        obs, reward, terminated, truncated, info, n_script = step_collapsing_script(env, action)
        target_script = target_script or n_script > 0
        rows["obs"].append(before)
        rows["action"].append(action)
        rows["reward"].append(reward)
        rows["next_obs"].append(obs)
        rows["terminal"].append(False)
        rows["truncated"].append(False)

        if terminated or truncated:
            break

    data_end = not (terminated or truncated)
    rows["terminal"][-1] = terminated
    rows["truncated"][-1] = (truncated and not terminated) or data_end
    out: dict[str, Any] = {
        key: np.asarray(value, dtype=bool if key in ("terminal", "truncated") else np.float32)
        for key, value in rows.items()
    }
    out["max_aligned_dev"] = max_aligned_dev
    out["target_script"] = target_script
    out["data_end_truncated"] = data_end
    out.update(target_success_flags(env, info))
    return out


def target_success_flags(env: AdamUPickPlaceEnv, info: dict[str, Any]) -> dict[str, Any]:
    """success_<k>mm of a finished episode under the env's task, plus its final xy error.

    Args:
        env: The env the episode ran in (for the tilt limit and the placed requirement).
        info: Last step info (placed, xy_err_mm, tilt_deg).
    """
    columns = {
        "tilt_deg": np.array([info["tilt_deg"]]),
        "placed": np.array([float(info["placed"])]),
        "xy_err_mm": np.array([info["xy_err_mm"]]),
    }
    flags = success_flags(
        columns, env.task.success_tilt_limit_deg, env.task.success_needs_episode_end
    )
    out: dict[str, Any] = {
        f"success_{k:g}mm": bool(flags[f"success_{k:g}mm"][0]) for k in SUCCESS_TOLERANCES_MM
    }
    out["final_xy_err_mm"] = float(info["xy_err_mm"])
    return out


def scripted_rows(episode: dict[str, Any]) -> int:
    """Rows of the stored episode that the source env's scripted retreat produced.

    Args:
        episode: Episode dict from `read_shard`.
    """
    return int((episode["agent_id"] == SCRIPT_ID).sum())
