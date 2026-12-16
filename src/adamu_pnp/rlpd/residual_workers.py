"""Env workers for the residual agent: absolute hand goals in, collapsed policy transitions out.

A worker owns one eval env (the one `make_eval_env` builds for sim eval, three cameras at the
dataset image size, raw frames). A reset may carry failure-rule fields (`FAILURE_RULE_OVERRIDES`)
that replace the env's rules for that episode; without them the rules the task was built with apply. A policy step sends the final hand goal; the worker turns it into
the env's delta action from the hand position it measures now, steps once, and runs the scripted
retreat that step may start to its end inside the same transition (the policy's actions are
ignored there). The reward of the transition is the sum over the script.
"""

from dataclasses import replace
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from adamu_pnp.imitation.action_space import to_delta_action
from adamu_pnp.imitation.evaluation import success_at_tolerances
from adamu_pnp.imitation.scene import split_scene
from adamu_pnp.imitation.sim_workers import (
    FAILURE_RULE_OVERRIDES,
    EnvWorkers,
    eval_overrides,
    make_eval_env,
    rename_cameras,
    reset_episode,
)
from adamu_pnp.sim.env import AdamUPickPlaceEnv

SUCCESS_REWARD = 1.0  # paid on the transition that ends the episode with the env's success


def task_with_overrides(task: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Copy of a stored eval task whose `eval_overrides` entry gains `overrides`.

    Args:
        task: Stored task (`imitation.scene.read_eval_task`).
        overrides: eval_overrides keys to set, e.g. failure-rule fields or `deterministic_render`.
    """
    merged = dict(task)
    merged["eval_overrides"] = {**eval_overrides(task), **overrides}
    return merged


def step_collapsed(
    env: AdamUPickPlaceEnv, env_action: np.ndarray, camera_map: dict[str, str] | None
) -> dict[str, Any]:
    """One policy step on a delta action; a scripted retreat it starts runs inside the same step.

    Args:
        env: Env with a running episode.
        env_action: (4,) env input in [-1, 1] (delta xyz, jaw).
        camera_map: Env camera name to dataset image key for the returned observation.

    Returns:
        observation (dataset keys), reward (env reward summed over the script), terminated,
        truncated, success (the episode ended with the env's success), n_script (scripted steps
        folded in), grasped and carried (latched flags), lift_mm (nut height above rest) and fell,
        all after the last script step, and at an episode end `success_mm` (success at the IL
        tolerances), `episode_len`, `xy_err_mm` (final nut-to-target xy error) and `metrics` (the
        env's full episode_metrics dict). `termination_cause` names why the step ended the episode
        ("" while it runs, or when no failure rule is on).
    """
    observation, reward, terminated, truncated, info = env.step(env_action)
    reward = float(reward)
    n_script = 0

    while info.get("script_next") and not (terminated or truncated):
        observation, script_reward, terminated, truncated, info = env.step(np.zeros(4))
        reward += float(script_reward)
        n_script += 1

    result: dict[str, Any] = {
        "observation": rename_cameras(observation, camera_map),
        "reward": reward,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "success": bool(terminated and info["is_success"]),
        "n_script": n_script,
        "grasped": bool(info["grasped"]),
        "carried": bool(info["carried"]),
        "lift_mm": 1000.0 * float(info["nut_lift"]),
        "fell": bool(info["fell"]),
        "termination_cause": str(info.get("termination_cause", "")),
    }

    if terminated or truncated:
        result["success_mm"] = success_at_tolerances(env, info)
        result["episode_len"] = int(info["episode_metrics"]["episode_len"])
        result["xy_err_mm"] = float(info["episode_metrics"]["xy_err_mm"])
        result["metrics"] = dict(info["episode_metrics"])

    return result


def _residual_worker_loop(
    conn: Connection,
    randomization: str,
    cameras: list[str],
    image_size: int,
    task: dict[str, Any] | None,
    codec: bool = False,
) -> None:
    """Serve reset and goal-step commands until "close".

    The reset command's last field is a dict of failure-rule fields for the episode (or a falsy
    value for the rules the env was built with).

    Args:
        conn: Pipe end to the parent.
        randomization: Preset name for the env.
        cameras: Observation image keys; the env cameras when `task` has no camera mapping.
        image_size: Square camera side [px].
        task: Stored eval task (`imitation.scene.read_eval_task`); its scene entry maps cameras to keys.
        codec: Must be False; frames stay raw.
    """
    assert not codec, "residual workers render raw frames"
    fields, scene = split_scene(task)
    camera_map = scene.get("camera_to_dataset_key")
    keys = list(camera_map.values()) if camera_map else cameras
    env = make_eval_env(
        randomization, list(camera_map) if camera_map else cameras, image_size, fields
    )
    force_noise_off = eval_overrides(fields).get("action_noise_std") == 0.0
    default_rules = {key: getattr(env.task, key) for key in FAILURE_RULE_OVERRIDES}

    while True:
        command = conn.recv()

        if command[0] == "close":
            env.close()
            conn.close()
            return

        if command[0] == "reset":
            _, seed, snapshot, rules = command
            env.task = replace(env.task, **(rules or default_rules))
            conn.send(reset_episode(env, seed, snapshot, camera_map, keys, force_noise_off))
            continue

        env_action = to_delta_action(command[1], env.ee_pos(), env.task.max_delta)
        conn.send(step_collapsed(env, env_action, camera_map))


class ResidualEnvWorkers(EnvWorkers):
    """Env worker processes that take absolute hand goals and return collapsed transitions."""

    worker_loop = staticmethod(_residual_worker_loop)
