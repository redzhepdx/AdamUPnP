"""place_reward_requires_flat: placement-type reward only while the nut lies flat (either face)."""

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
PLACED_MIN = 12.0  # the dense placed block pays 12 + jaw term


def _env(**task: float) -> AdamUPickPlaceEnv:
    rand = Randomization(**yaml.safe_load((CONFIGS / "none.yaml").read_text()))
    env = AdamUPickPlaceEnv(TaskConfig(action_rate_penalty=0.0, **task), rand)
    env.reset(seed=0)
    return env


def _put_at_target(env: AdamUPickPlaceEnv, euler_x_deg: float, z: float) -> None:
    """Teleport the nut to the target xy at height z, rotated about x, at rest."""
    idx = env._nut_qpos_idx
    quat = Rotation.from_euler("x", euler_x_deg, degrees=True).as_quat(scalar_first=True)
    env.data.qpos[idx : idx + 3] = [*env.target_xy, z]
    env.data.qpos[idx + 3 : idx + 7] = quat
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _reward(env: AdamUPickPlaceEnv) -> float:
    return env._reward(False, env.nut_pos(), HOLD)


def test_off_by_default() -> None:
    assert TaskConfig().place_reward_requires_flat is False


def test_tipped_nut_at_target_paid_only_when_off() -> None:
    # 20 deg: not flat (limit 8) but the centre height is within the 5 mm placed tolerance.
    for reward_kind in ("dense", "precise"):
        env = _env(reward=reward_kind)
        _put_at_target(env, 20.0, TABLE_TOP_Z + 0.0119)
        assert not env.is_flat()

        if reward_kind == "dense":
            assert _reward(env) >= PLACED_MIN

        env = _env(reward=reward_kind, place_reward_requires_flat=True)
        _put_at_target(env, 20.0, TABLE_TOP_Z + 0.0119)
        assert _reward(env) < PLACED_MIN


def test_edge_nut_at_target_gets_no_placement_reward_when_on() -> None:
    env = _env(reward="dense", place_reward_requires_flat=True)
    _put_at_target(env, 80.0, TABLE_TOP_Z + 0.0125)
    assert _reward(env) < PLACED_MIN


def test_flat_and_upside_down_flat_paid_either_way() -> None:
    for flag in (False, True):
        for angle in (0.0, 180.0):
            env = _env(reward="dense", place_reward_requires_flat=flag)
            env._peak_lift = 0.05
            _put_at_target(env, angle, TABLE_TOP_Z + 0.008)
            assert env.is_flat()
            assert _reward(env) >= PLACED_MIN


def test_precise_reward_unchanged_by_flag_for_flat_nut() -> None:
    values = []

    for flag in (False, True):
        env = _env(reward="precise", place_reward_requires_flat=flag)
        env._peak_lift = 0.05
        _put_at_target(env, 180.0, TABLE_TOP_Z + 0.008)
        values.append(_reward(env))

    assert values[0] == values[1] and values[0] >= 14.0
