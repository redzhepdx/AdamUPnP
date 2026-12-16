"""success_any_resting_pose: a nut resting on the table in any pose at the target counts as placed."""

from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.scene import TABLE_TOP_Z
from adamu_pnp.sim.task import TaskConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "randomization"
HOLD = np.array([0.0, 0.0, 0.0, -1.0])
EDGE_Z = TABLE_TOP_Z + 0.011  # standing on a side face: half the across-flats width


def _preset(name: str) -> Randomization:
    return Randomization(**yaml.safe_load((CONFIGS / f"{name}.yaml").read_text()))


def _env(**task: float) -> AdamUPickPlaceEnv:
    env = AdamUPickPlaceEnv(TaskConfig(action_rate_penalty=0.0, **task), _preset("none"))
    env.reset(seed=0)
    env._peak_lift = 0.05
    return env


def _put_at_target(env: AdamUPickPlaceEnv, euler_x_deg: float, z: float, dx: float = 0.0) -> None:
    idx = env._nut_qpos_idx
    quat = Rotation.from_euler("x", euler_x_deg, degrees=True).as_quat(scalar_first=True)
    env.data.qpos[idx : idx + 3] = [env.target_xy[0] + dx, env.target_xy[1], z]
    env.data.qpos[idx + 3 : idx + 7] = quat
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def test_off_by_default_edge_nut_is_not_placed() -> None:
    env = _env()
    _put_at_target(env, 90.0, EDGE_Z)
    assert not env.is_placed_now()


def test_flat_upside_down_and_edge_nut_at_target_are_placed() -> None:
    for angle, z in ((0.0, TABLE_TOP_Z + 0.008), (180.0, TABLE_TOP_Z + 0.008), (90.0, EDGE_Z)):
        env = _env(success_any_resting_pose=True)
        _put_at_target(env, angle, z)
        assert env.is_placed_now(), angle


def test_lifted_off_target_or_unpicked_nut_is_not_placed() -> None:
    env = _env(success_any_resting_pose=True)
    _put_at_target(env, 90.0, EDGE_Z + 0.02)
    assert not env.is_placed_now()

    _put_at_target(env, 90.0, EDGE_Z, dx=0.01)
    assert not env.is_placed_now()

    _put_at_target(env, 90.0, EDGE_Z)
    env._peak_lift = 0.0  # pushed, never picked
    assert not env.is_placed_now()


def test_dense_place_reward_pays_edge_nut_with_flat_gate_on() -> None:
    env = _env(reward="dense", place_reward_requires_flat=True, success_any_resting_pose=True)
    _put_at_target(env, 90.0, EDGE_Z)
    assert env._reward(False, env.nut_pos(), HOLD) >= 12.0


def test_edge_preset_spawns_half_standing_and_standing_nuts_stay_up() -> None:
    env = AdamUPickPlaceEnv(TaskConfig(max_steps=3), _preset("manual_side50"))
    tilts, edge = [], []

    for seed in range(50):
        env.reset(seed=seed)
        tilts.append(env.tilt_deg())
        edge.append(env.start_layout["nut_on_side"])

    tilts, edge = np.array(tilts), np.array(edge)
    assert 0.3 < edge.mean() < 0.7
    assert (tilts[edge] > 80.0).all()
    assert (tilts[~edge] < 8.0).all()
    assert (
        _preset("manual_side50").p_nut_flipped,
        _preset("manual_side50").p_nut_on_side,
    ) == (0.5, 0.5)
