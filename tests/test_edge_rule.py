"""Edge rule: lift penalty + termination, one-time topple bonus, off by default, off in eval."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Never
from unittest import mock

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from adamu_pnp.rl import evaluation as gru_evaluation
from adamu_pnp.rl.envs import EPISODE_KEYS, edge_summary, episode_summary
from adamu_pnp.sim.env import NUT_CORNER_RADIUS, AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.scene import TABLE_TOP_Z
from adamu_pnp.sim.task import TaskConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "randomization"
HOLD = np.array([0.0, 0.0, 0.0, -1.0])
RULE = dict(edge_rule=True, action_rate_penalty=0.0)


def _env(**task: float) -> AdamUPickPlaceEnv:
    rand = Randomization(**yaml.safe_load((CONFIGS / "none.yaml").read_text()))
    env = AdamUPickPlaceEnv(TaskConfig(**task), rand)
    env.reset(seed=0)
    return env


def _place_nut(env: AdamUPickPlaceEnv, tilt_deg: float, z_lift: float) -> None:
    """Put the nut at `tilt_deg` with its lowest point z_lift above the table, zero velocity."""
    theta = np.radians(tilt_deg)
    extent = 0.008 * np.cos(theta) + NUT_CORNER_RADIUS * np.sin(theta)
    idx = env._nut_qpos_idx
    quat = Rotation.from_euler("x", tilt_deg, degrees=True).as_quat(scalar_first=True)
    env.data.qpos[idx : idx + 3] = [0.45, -0.3, TABLE_TOP_Z + extent + z_lift]
    env.data.qpos[idx + 3 : idx + 7] = quat
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _step_frozen(env: AdamUPickPlaceEnv, tilt_deg: float, z_lift: float) -> tuple:
    """One env step right after the nut is teleported (gravity barely moves it in 50 ms at rest)."""
    _place_nut(env, tilt_deg, z_lift)
    return env.step(HOLD)


def test_rule_off_by_default() -> None:
    task = TaskConfig()
    assert task.edge_rule is False
    env = _env()
    _, reward, terminated, _, info = _step_frozen(env, 80.0, 0.03)
    assert not terminated and reward > -50.0
    assert env._metrics["lifted_while_on_edge"]  # still counted
    assert not env._metrics["stopped_for_edge_lift"]


def test_lift_penalty_and_termination_only_above_threshold() -> None:
    env = _env(**RULE)
    # tilt 80 deg, 3 mm lifted: allowed
    _, reward, terminated, _, _ = _step_frozen(env, 80.0, 0.003)
    assert not terminated and reward > -50.0
    # tilt 30 deg (below 45), 3 cm lifted: allowed
    env = _env(**RULE)
    _, reward, terminated, _, _ = _step_frozen(env, 30.0, 0.03)
    assert not terminated and reward > -50.0
    # tilt 80 deg, 3 cm lifted: penalty and terminated (not truncated)
    env = _env(**RULE)
    _, reward, terminated, truncated, info = _step_frozen(env, 80.0, 0.03)
    assert terminated and not truncated and reward < -90.0
    assert info["episode_metrics"]["stopped_for_edge_lift"] == 1.0
    assert info["episode_metrics"]["lifted_while_on_edge"] == 1.0


def test_topple_bonus_pays_once() -> None:
    env = _env(**RULE)
    _step_frozen(env, 80.0, 0.0)  # stands on the table
    assert env._metrics["edge_seen"] and not env._metrics["toppled"]
    _, reward, terminated, _, _ = _step_frozen(env, 0.0, 0.0)  # now flat at rest
    assert reward > 90.0 and not terminated and env._metrics["toppled"]
    _, reward, _, _, _ = _step_frozen(env, 0.0, 0.0)
    assert reward < 50.0  # no second bonus
    _step_frozen(env, 80.0, 0.0)
    _, reward, _, _, _ = _step_frozen(env, 0.0, 0.0)
    assert reward < 50.0  # not again after a second edge


def test_no_bonus_for_a_flat_start_or_rule_off() -> None:
    env = _env(**RULE)
    _, reward, _, _, _ = _step_frozen(env, 0.0, 0.0)
    assert reward < 50.0 and not env._metrics["toppled"]
    off = _env(action_rate_penalty=0.0)
    _step_frozen(off, 80.0, 0.0)
    _, reward, _, _, _ = _step_frozen(off, 0.0, 0.0)
    assert reward < 50.0 and off._metrics["toppled"]  # event logged, nothing paid


def test_snapshot_restore_keeps_edge_state() -> None:
    env = _env(**RULE)
    _place_nut(env, 80.0, 0.0)
    snapshot = env.get_snapshot()
    env.reset(seed=1)
    env.reset_to_snapshot(snapshot)
    assert env._metrics["edge_seen"]


def _record_edge_rule_and_stop(seen: list[bool], task: TaskConfig, *args: Any) -> Never:
    """Stand-in env factory: note the task's `edge_rule`, then abort the evaluation.

    Args:
        seen: Collects each `edge_rule` value the evaluation passed in.
        task: Task the evaluation builds its env from.
        *args: Remaining factory arguments, ignored.
    """
    seen.append(task.edge_rule)
    raise RuntimeError("stop")


def test_eval_functions_turn_the_rule_off() -> None:
    task = TaskConfig(edge_rule=True)
    seen: list[bool] = []
    fake_make = partial(_record_edge_rule_and_stop, seen)
    model = mock.MagicMock()

    for name, call in (
        ("make_vector_env", lambda: gru_evaluation.evaluate_gru_policy(model, task, None, 2, 0, 2)),
    ):
        with mock.patch.object(gru_evaluation, name, fake_make):
            try:
                call()
            except (RuntimeError, StopIteration):
                pass

    assert seen == [False]
    assert task.edge_rule  # the caller's task is not mutated


def test_episode_summaries_report_edge_rule_keys() -> None:
    rows = np.zeros((4, len(EPISODE_KEYS)), np.float32)
    col = {key: EPISODE_KEYS.index(key) for key in EPISODE_KEYS}
    rows[:, col["edge_start"]] = 1.0
    rows[:2, col["lifted_while_on_edge"]] = 1.0
    rows[0, col["stopped_for_edge_lift"]] = 1.0
    rows[3, col["toppled"]] = 1.0
    edge = edge_summary(rows, 8.0)
    assert edge["lifted_while_on_edge"] == 0.5 and edge["stopped_for_edge_lift"] == 0.25
    assert edge["toppled"] == 0.25
    assert episode_summary(rows, 8.0)["toppled"] == 0.25
    assert replace(TaskConfig(), edge_rule=True).edge_lift_penalty == -100.0
