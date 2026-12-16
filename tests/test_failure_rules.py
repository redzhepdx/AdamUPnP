"""Opt-in failure rules: empty grasp and wrong drop end the episode as a failure; off = unchanged."""

from pathlib import Path

import mujoco
import numpy as np
import yaml

from adamu_pnp.imitation.sim_workers import make_eval_env
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.scene import TABLE_TOP_Z
from adamu_pnp.sim.task import TaskConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "randomization"
HOLD = np.array([0.0, 0.0, 0.0, -1.0])
CLOSE = np.array([0.0, 0.0, 0.0, 1.0])
BASE = dict(success_xy_tol=0.01, action_rate_penalty=0.0)


def _env(**task: float) -> AdamUPickPlaceEnv:
    rand = Randomization(**yaml.safe_load((CONFIGS / "none.yaml").read_text()))
    env = AdamUPickPlaceEnv(TaskConfig(**{**BASE, **task}), rand)
    env.reset(seed=0)
    return env


def _drop_nut(env: AdamUPickPlaceEnv, offset_xy: float, height: float) -> None:
    """Teleport the nut `height` above the table, `offset_xy` east of the target, and mark it as lifted."""
    idx = env._nut_qpos_idx
    env.data.qpos[idx : idx + 3] = [
        env.target_xy[0] + offset_xy,
        env.target_xy[1],
        TABLE_TOP_Z + 0.008 + height,
    ]
    env.data.qpos[idx + 3 : idx + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._peak_lift = max(env._peak_lift, 0.04)


def _run(env: AdamUPickPlaceEnv, action: np.ndarray, steps: int) -> tuple[int, dict]:
    """Step until the episode ends or `steps` ran; return the step count and the last info."""
    info: dict = {}

    for step in range(1, steps + 1):
        _, _, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            return step, info

    return steps, info


def test_empty_grasp_ends_the_episode_when_the_jaw_closes_in_the_air() -> None:
    env = _env(fail_on_empty_grasp=True)
    step, info = _run(env, CLOSE, 20)
    assert step == 1
    assert info["termination_cause"] == "empty_grasp"
    assert not info["is_success"]


def test_empty_grasp_grace_delays_the_failure() -> None:
    env = _env(fail_on_empty_grasp=True, empty_grasp_grace_steps=3)
    step, info = _run(env, CLOSE, 20)
    assert step == 4
    assert info["termination_cause"] == "empty_grasp"


def test_empty_grasp_counter_resets_when_the_jaw_opens() -> None:
    env = _env(fail_on_empty_grasp=True, empty_grasp_grace_steps=3)
    _run(env, CLOSE, 2)
    _run(env, HOLD, 3)
    assert env._metrics["empty_grasp_steps"] == 0


def test_closed_jaw_on_a_held_nut_is_not_an_empty_grasp() -> None:
    rand = Randomization(**yaml.safe_load((CONFIGS / "none.yaml").read_text()))
    env = AdamUPickPlaceEnv(TaskConfig(**BASE, fail_on_empty_grasp=True, p_start_held=1.0), rand)
    env.reset(seed=0)
    step, info = _run(env, CLOSE, 5)
    assert step == 5
    assert info["termination_cause"] == ""


def test_wrong_drop_fires_when_the_lifted_nut_lands_away_from_the_target() -> None:
    env = _env(fail_on_wrong_drop=True)
    _drop_nut(env, 0.05, 0.02)
    _, info = _run(env, HOLD, 30)
    assert info["termination_cause"] == "wrong_drop"
    assert not info["is_success"]
    assert info["xy_err_mm"] > 10.0


def test_wrong_drop_ignores_a_nut_that_was_never_lifted() -> None:
    env = _env(fail_on_wrong_drop=True)
    _drop_nut(env, 0.05, 0.002)
    env._peak_lift = 0.0
    step, info = _run(env, HOLD, 5)
    assert step == 5
    assert info["termination_cause"] == ""


def test_correct_place_still_succeeds_with_both_rules_on() -> None:
    env = _env(fail_on_wrong_drop=True, fail_on_empty_grasp=True)
    _drop_nut(env, 0.0, 0.02)
    _, info = _run(env, HOLD, 100)
    assert info["termination_cause"] == "success"
    assert info["is_success"]


def test_rules_off_adds_no_info_key_and_changes_nothing() -> None:
    env = _env()
    _drop_nut(env, 0.05, 0.02)
    _, info = _run(env, CLOSE, 30)
    assert "termination_cause" not in info


def test_eval_overrides_switch_the_rules_on() -> None:
    task = {
        "eval_overrides": {
            "fail_on_empty_grasp": 1.0,
            "empty_grasp_grace_steps": 10,
            "fail_on_wrong_drop": 1.0,
        }
    }
    env = make_eval_env("none", [], 96, task)
    assert env.task.fail_on_empty_grasp and env.task.fail_on_wrong_drop
    assert env.task.empty_grasp_grace_steps == 10
    env.close()
