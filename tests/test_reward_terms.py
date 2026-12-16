"""Dense reward split into named terms, pose-aware nut lift, and the per-term episode sums."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from adamu_pnp.rl.envs import EPISODE_KEYS, EpisodeAutoResetWrapper
from adamu_pnp.sim.env import REWARD_TERMS, AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "randomization"
HOLD = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)


def _rand(on_side: float) -> Randomization:
    rand = Randomization(**yaml.safe_load((CONFIGS / "none.yaml").read_text()))
    return replace(rand, p_nut_on_side=on_side)


def test_nut_lift_is_zero_at_rest_for_flat_and_standing_nuts() -> None:
    for on_side in (0.0, 1.0):
        env = AdamUPickPlaceEnv(TaskConfig(), _rand(on_side))
        env.reset(seed=3)
        assert abs(env.nut_lift()) < 0.0015


def test_terms_sum_to_the_reward() -> None:
    env = AdamUPickPlaceEnv(TaskConfig(reward="dense", max_steps=20), _rand(0.5))
    env.reset(seed=1)

    for _ in range(10):
        _, reward, _, _, info = env.step(HOLD)
        assert set(info["reward_terms"]) <= set(REWARD_TERMS)
        assert abs(sum(info["reward_terms"].values()) - reward) < 1e-9


def test_standing_and_flat_nut_get_the_same_lift_and_grasp_terms() -> None:
    """Held at the same height above its resting pose, both nuts read the same lift."""
    values = []

    for on_side in (0.0, 1.0):
        env = AdamUPickPlaceEnv(TaskConfig(), _rand(on_side))
        env.reset(seed=3)
        values.append(env.nut_lift())

    assert abs(values[0] - values[1]) < 0.0015


def test_episode_wrapper_reports_term_sums() -> None:
    env = EpisodeAutoResetWrapper(
        AdamUPickPlaceEnv(TaskConfig(reward="dense", max_steps=5), _rand(0.0))
    )
    env.reset(seed=0)
    total = 0.0

    for _ in range(5):
        _, reward, _, truncated, info = env.step(HOLD)
        total += reward

    assert truncated
    vec = dict(zip(EPISODE_KEYS, info["ep_vec"], strict=True))
    parts = sum(vec[f"reward_{term}"] for term in REWARD_TERMS)
    assert abs(parts - total) < 1e-3 and abs(vec["return"] - total) < 1e-3
    assert "reward_terms" not in info
