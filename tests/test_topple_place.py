"""Topple-place rules: close-on-edge penalty, push-gated topple bonus, 5 mm success, marker, defaults."""

from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from adamu_pnp.rl.envs import EPISODE_KEYS, edge_summary, episode_summary
from adamu_pnp.rl.reachability import IK_TOL_M
from adamu_pnp.sim.env import NUT_CORNER_RADIUS, AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.scene import NUT_HALF_H, TABLE_TOP_Z
from adamu_pnp.sim.task import TaskConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OPEN = np.array([0.0, 0.0, 0.0, -1.0])
CLOSE = np.array([0.0, 0.0, 0.0, 1.0])
START = np.array([0.40, -0.30])
RULE = dict(
    edge_push_rule=True,
    topple_min_push=0.03,
    action_rate_penalty=0.0,
    free_nut_speed_penalty=0.0,
)


def _randomization(name: str = "none") -> Randomization:
    return Randomization(**yaml.safe_load((CONFIGS / "randomization" / f"{name}.yaml").read_text()))


def _env(**task: float) -> AdamUPickPlaceEnv:
    env = AdamUPickPlaceEnv(TaskConfig(**task), _randomization())
    env.reset(seed=0)
    env._edge_start_xy = START.copy()
    return env


def _place(env: AdamUPickPlaceEnv, tilt_deg: float, dx: float = 0.0) -> None:
    """Put the nut resting at `tilt_deg`, `dx` metres from its start along x, zero velocity."""
    theta = np.radians(tilt_deg)
    extent = NUT_HALF_H * np.cos(theta) + NUT_CORNER_RADIUS * np.sin(theta)
    idx = env._nut_qpos_idx
    quat = Rotation.from_euler("x", tilt_deg, degrees=True).as_quat(scalar_first=True)
    env.data.qpos[idx : idx + 3] = [START[0] + dx, START[1], TABLE_TOP_Z + extent]
    env.data.qpos[idx + 3 : idx + 7] = quat
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _step(env: AdamUPickPlaceEnv, tilt_deg: float, action: np.ndarray, dx: float = 0.0) -> tuple:
    _place(env, tilt_deg, dx)
    return env.step(action)


def test_new_options_default_to_the_old_behaviour() -> None:
    task = TaskConfig()
    assert not task.edge_push_rule and task.topple_min_push == 0.0
    assert task.edge_push_shaping == 0.0 and task.target_radius == 0.02
    assert task.target_rgba == (0.1, 0.9, 0.2, 0.6)
    env = AdamUPickPlaceEnv(task, _randomization())
    geom = env.model.geom("target_vis").id
    assert env.model.geom_size[geom, 0] == 0.02
    assert np.allclose(env.model.geom_rgba[geom], [0.1, 0.9, 0.2, 0.6])
    env.reset(seed=0)
    _step(env, 80.0, CLOSE)  # closing on the edge is only counted, never punished, by default
    _, reward, terminated, _, info = _step(env, 80.0, CLOSE)
    assert not terminated and reward > -50.0
    assert env._metrics["closed_on_edge"]


def test_marker_is_small_red_and_never_collides() -> None:
    env = AdamUPickPlaceEnv(
        TaskConfig(target_radius=0.005, target_rgba=(1.0, 0.0, 0.0, 1.0)), _randomization()
    )
    geom = env.model.geom("target_vis").id
    assert env.model.geom_size[geom, 0] == 0.005
    assert np.allclose(env.model.geom_rgba[geom], [1.0, 0.0, 0.0, 1.0])
    assert env.model.geom_contype[geom] == 0 and env.model.geom_conaffinity[geom] == 0
    env.reset(seed=0)
    pairs = {
        tuple(sorted((env.data.contact[i].geom1, env.data.contact[i].geom2)))
        for i in range(env.data.ncon)
    }
    assert not any(geom in pair for pair in pairs)


def test_closing_on_the_edge_penalises_and_ends_the_episode() -> None:
    env = _env(**RULE)
    _, reward, terminated, truncated, info = _step(env, 80.0, OPEN)
    assert not terminated and reward > -50.0  # open jaw: allowed
    _, reward, terminated, truncated, info = _step(env, 80.0, CLOSE)
    assert terminated and not truncated and reward < -90.0
    assert info["episode_metrics"]["closed_on_edge"] == 1.0
    flat = _env(**RULE)
    _, reward, terminated, _, _ = _step(flat, 0.0, CLOSE)  # flat nut: closing is the grasp
    assert not terminated and reward > -50.0
    assert not flat._metrics["closed_on_edge"]


def test_topple_bonus_needs_a_push_of_3_cm() -> None:
    env = _env(**RULE)
    _step(env, 80.0, OPEN)
    _, reward, terminated, _, info = _step(env, 0.0, OPEN, dx=0.05)
    assert reward > 90.0 and not terminated and env._metrics["toppled"]
    assert abs(env._metrics["push_mm"] - 50.0) < 1.0
    _, reward, _, _, _ = _step(env, 0.0, OPEN, dx=0.05)
    assert reward < 50.0  # paid once

    short = _env(**RULE)
    _step(short, 80.0, OPEN)
    _, reward, _, _, _ = _step(short, 0.0, OPEN, dx=0.01)
    assert reward < 50.0 and not short._metrics["toppled"]
    assert short._metrics["push_mm"] < 30.0
    _step(short, 80.0, OPEN)
    _, reward, _, _, _ = _step(short, 0.0, OPEN, dx=0.06)
    assert reward < 50.0 and not short._metrics["toppled"]  # judged once, when it first lies flat


def test_push_shaping_is_potential_based_and_capped() -> None:
    env = _env(**RULE, edge_push_shaping=10.0)
    _step(env, 80.0, OPEN)
    _, first, _, _, _ = _step(env, 80.0, OPEN, dx=0.015)
    assert 3.0 < first < 7.5  # gamma * 10 * (15 / 30) with the other terms near zero
    _, capped, _, _, _ = _step(env, 80.0, OPEN, dx=0.2)
    assert capped < 7.0  # phi saturates at w
    assert env._push_phi == 10.0


def test_success_uses_5_mm() -> None:
    cols = np.zeros((3, len(EPISODE_KEYS)), np.float32)
    col = {key: EPISODE_KEYS.index(key) for key in EPISODE_KEYS}
    cols[:, col["placed"]] = 1.0
    cols[:, col["xy_err_mm"]] = [1.0, 4.9, 5.1]
    summary = episode_summary(cols, 8.0, True)
    assert abs(summary["success_5mm"] - 2 / 3) < 1e-6
    assert TaskConfig(success_xy_tol=0.005).success_xy_tol == 0.005


def test_metrics_reach_the_episode_vector() -> None:
    env = _env(**RULE)
    _step(env, 80.0, OPEN)
    env._step_count = 10_000  # force the time limit
    _, _, _, truncated, info = _step(env, 80.0, OPEN, dx=0.02)
    metrics = info["episode_metrics"]
    assert abs(metrics["push_distance_mm"] - 20.0) < 1.0 and metrics["closed_on_edge"] == 0.0
    rows = np.zeros((2, len(EPISODE_KEYS)), np.float32)
    rows[:, EPISODE_KEYS.index("edge_start")] = [1.0, 0.0]
    rows[0, EPISODE_KEYS.index("push_distance_mm")] = 40.0
    assert edge_summary(rows, 8.0)["push_distance_mm"] == 40.0
    assert edge_summary(rows, 8.0, edge=False)["n_episodes"] == 1.0


def test_wide_preset_starts_are_reachable() -> None:
    randomization = _randomization("manual_side50")
    env = AdamUPickPlaceEnv(TaskConfig(), randomization)
    edge = 0

    for seed in range(60):
        env.reset(seed=seed)
        layout = env.start_layout
        edge += int(layout["nut_on_side"])
        assert np.linalg.norm(layout["nut_xy"] - layout["target_xy"]) >= 0.08 - 1e-9

        for xy in (layout["nut_xy"], layout["target_xy"]):
            goal = np.array([*np.clip(xy, env._ee_low[:2], env._ee_high[:2]), env._ee_low[2]])
            _, error = env.ik.solve(env.data.qpos, goal, env._hand_down, iters=60)
            assert error <= IK_TOL_M
            assert np.all(xy >= env._ee_low[:2] + 0.015)

    assert 15 <= edge <= 45


def test_env_flags_touch_and_topple_step() -> None:
    env = _env(**RULE)
    _step(env, 80.0, OPEN)
    assert not env._metrics["edge_touched"] and not env.nut_touched_by_robot()
    _step(env, 0.0, OPEN, dx=0.05)
    assert env._metrics["toppled"] and env._metrics["steps_to_topple"] == env._step_count
    env._step_count = 10_000
    _, _, _, truncated, info = _step(env, 0.0, OPEN, dx=0.05)
    metrics = info["episode_metrics"]
    assert metrics["edge_resolved"] == 1.0 and metrics["steps_to_topple"] > 0
