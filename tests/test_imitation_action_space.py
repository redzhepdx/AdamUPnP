"""Absolute hand-goal actions: the relabel equals the env's own goal, and the conversion re-anchors."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from adamu_pnp.imitation.action_space import (
    ABSOLUTE_HAND_GOAL,
    action_space_of,
    is_absolute_goal,
    to_delta_action,
)
from adamu_pnp.imitation.dataset import read_task, write_task
from adamu_pnp.imitation.relabel import goal_from_executed
from adamu_pnp.imitation.sim_workers import advance_env
from adamu_pnp.paths import DATA
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import ACTION_SPACE_KEY, TaskConfig, task_from_stored

DEMOS_V2 = DATA / "lerobot" / "demos_v2"


def _env(rate_limit: float = 0.0) -> AdamUPickPlaceEnv:
    env = AdamUPickPlaceEnv(TaskConfig(action_rate_limit=rate_limit), Randomization())
    env.reset(seed=3)
    return env


def _record_goal_and_solve(
    goals: list[np.ndarray],
    solve: Callable[..., Any],
    qpos: np.ndarray,
    goal: np.ndarray,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Wrap an IK solve: store a copy of each goal, then solve as usual.

    Args:
        goals: Receives the goal of every call.
        solve: The original `solve` being wrapped.
        qpos: Joint positions to start from.
        goal: Hand goal (x, y, z) in metres.
        *args: Forwarded to `solve`.
        **kwargs: Forwarded to `solve`.
    """
    goals.append(np.array(goal))
    return solve(qpos, goal, *args, **kwargs)


def test_relabel_clamped_equals_the_goal_the_env_builds() -> None:
    env = _env()
    goals: list[np.ndarray] = []
    env.ik.solve = partial(_record_goal_and_solve, goals, env.ik.solve)
    rng = np.random.default_rng(0)
    hands, executed = [], []

    for _ in range(25):
        hands.append(env.ee_pos())
        _, _, _, _, info = env.step(rng.uniform(-1, 1, 4))
        executed.append(info["executed_action"])

    labels = goal_from_executed(np.stack(hands), np.stack(executed), env.task.max_delta)
    # The label is unclamped; the env clamps after adding its noise (zero here), so the two agree.
    clamped = np.clip(labels, env._ee_low, env._ee_high)
    assert np.abs(clamped - np.stack(goals)).max() < 1e-12


def test_exact_goal_round_trips_to_the_executed_action_bit_for_bit() -> None:
    rng = np.random.default_rng(1)
    hands = rng.uniform([0.3, -0.4, 0.95], [0.55, 0.0, 1.15], (200, 3))
    executed = rng.uniform(-1, 1, (200, 4)).astype(np.float32)
    goals = np.concatenate([goal_from_executed(hands, executed, 0.015), executed[:, 3:]], axis=1)

    for goal, hand, action in zip(goals, hands, executed):
        assert np.array_equal(to_delta_action(goal, hand, 0.015), action)


def test_conversion_inverts_the_goal_expression() -> None:
    ee = np.array([0.4, -0.2, 1.0])
    applied = np.array([0.3, -0.7, 0.1, 1.0], np.float32)
    goal = np.concatenate([ee + applied[:3] * 0.015, applied[3:]])
    assert np.allclose(to_delta_action(goal, ee, 0.015), applied, atol=1e-6)


def test_goal_beyond_one_step_is_clipped_and_jaw_passes_through() -> None:
    action = to_delta_action(np.array([0.5, -0.2, 1.0, -1.0]), np.array([0.4, -0.2, 1.0]), 0.015)
    assert np.allclose(action, [1.0, 0.0, 0.0, -1.0])
    assert action.dtype == np.float32


def test_each_executed_step_is_re_anchored_to_the_measured_hand() -> None:
    env = _env()
    start = env.ee_pos()
    goal = np.array([*(start + [0.04, -0.03, 0.0]), 1.0])

    for _ in range(12):
        # The same goal every step: a delta replay would keep moving 1.5 cm, this stops on it.
        advance_env(env, goal, None, absolute_goal=True)

    assert np.abs(env.ee_pos() - goal[:3]).max() < 0.01


@pytest.mark.xfail(
    strict=True,
    reason="Known: the env's rate limiter acts on the converted delta; a gain-1 goal tracker behind "
    "it plus the arm lag overshoots a goal 5 cm away (error up to ~15 cm). Converges with the limiter off.",
)
def test_far_constant_goal_converges_with_the_limiter_on() -> None:
    env = _env(rate_limit=0.25)
    goal = np.array([*(env.ee_pos() + [0.04, -0.03, 0.0]), 1.0])

    for _ in range(25):
        advance_env(env, goal, None, absolute_goal=True)

    assert np.abs(env.ee_pos() - goal[:3]).max() < 0.01


def test_advance_env_without_the_flag_executes_the_action_as_is() -> None:
    env = _env()
    start = env.ee_pos()
    advance_env(env, np.array([1.0, 0.0, 0.0, 1.0]), None)
    assert env.ee_pos()[0] - start[0] > 0.005


def test_action_space_is_read_from_task_json(tmp_path: Path) -> None:
    assert action_space_of(read_task(tmp_path)) == "delta"
    write_task(tmp_path, {"max_delta": 0.015, ACTION_SPACE_KEY: ABSOLUTE_HAND_GOAL})
    task = read_task(tmp_path)
    assert is_absolute_goal(task)
    assert task_from_stored(task).max_delta == 0.015  # the key is not a TaskConfig field


@pytest.mark.skipif(not DEMOS_V2.exists(), reason="demos_v2 not built")
def test_demos_v2_declares_absolute_goals_and_matching_stats() -> None:
    task = json.loads((DEMOS_V2 / "task.json").read_text())
    assert task[ACTION_SPACE_KEY] == ABSOLUTE_HAND_GOAL
    stats = json.loads((DEMOS_V2 / "meta" / "stats.json").read_text())["action"]
    exact = np.load(DEMOS_V2 / "goals_f64.npz")
    goals = np.concatenate(
        [exact[name] for name in sorted(exact.files, key=lambda n: int(n.split("_")[1]))]
    )
    assert np.allclose(stats["mean"][:3], goals.mean(0), atol=1e-6)
    assert len(stats["mean"]) == 4 and stats["count"] == [len(goals)]
