"""place_reward_requires_lift: the dense placed block pays only after a success_min_lift pick."""

from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "randomization"
OPEN = np.array([0.0, 0.0, 0.0, -1.0])
PLACED_MIN = 12.0  # the dense placed block pays 12 + jaw term


def _placed_reward(requires_lift: bool, peak_lift: float) -> float:
    """Dense step reward with the nut flat at rest on the target and the given lift history.

    Args:
        requires_lift: Value of task.place_reward_requires_lift.
        peak_lift: Highest nut lift so far [m] (env._peak_lift).
    """
    rand = Randomization(**yaml.safe_load((CONFIGS / "none.yaml").read_text()))
    task = TaskConfig(
        reward="dense", action_rate_penalty=0.0, place_reward_requires_lift=requires_lift
    )
    env = AdamUPickPlaceEnv(task, rand)
    env.reset(seed=0)
    idx = env._nut_qpos_idx
    env.data.qpos[idx : idx + 3] = [*env.target_xy, task.nut_rest_z]
    env.data.qpos[idx + 3 : idx + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._peak_lift = peak_lift
    return env._reward(False, env.nut_pos(), OPEN)


def test_default_is_off() -> None:
    assert TaskConfig().place_reward_requires_lift is False


def test_placed_block_needs_the_lift_only_when_on() -> None:
    assert _placed_reward(False, 0.0) >= PLACED_MIN
    assert _placed_reward(True, 0.0) < PLACED_MIN
    assert _placed_reward(True, 0.05) >= PLACED_MIN


def test_lift_term_over_the_target_needs_the_pick_when_on(monkeypatch: pytest.MonkeyPatch) -> None:
    rand = Randomization(**yaml.safe_load((CONFIGS / "none.yaml").read_text()))

    for requires_lift, expected in ((False, 3.0), (True, 0.0)):
        task = TaskConfig(reward="dense", place_reward_requires_lift=requires_lift)
        env = AdamUPickPlaceEnv(task, rand)
        env.reset(seed=0)
        # The nut counts as held while it rests on the table: the lift term is then about 0 or 3.
        monkeypatch.setattr(env, "is_grasped", partial(bool, True))
        env._peak_lift = 0.0
        terms = env._dense_terms(False, np.array([*env.target_xy, task.nut_rest_z]), OPEN)
        assert abs(terms["lift"] - expected) < 0.05
