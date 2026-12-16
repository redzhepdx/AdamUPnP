from collections.abc import Iterator

import numpy as np
import pytest

from adamu_pnp.imitation.sim_workers import make_eval_env
from adamu_pnp.sim.env import AdamUPickPlaceEnv

SEED = 100001
N_STEPS = 40
CAMERAS = ["front", "wrist"]
DETERMINISTIC = {"eval_overrides": {"deterministic_render": 1.0}}


def _rollout(env: AdamUPickPlaceEnv, seed: int) -> list[dict[str, np.ndarray]]:
    """First observation and the observation after every step of a fixed action sequence.

    Args:
        env: Env to drive; it may have run episodes before.
        seed: Scene seed passed to `env.reset`.
    """
    rng = np.random.default_rng(0)
    observation, _ = env.reset(seed=seed)
    trace = [{k: np.array(v) for k, v in observation.items()}]

    for _ in range(N_STEPS):
        action = np.clip(rng.normal(0.0, 0.6, 4), -1, 1)
        observation, _, terminated, truncated, _ = env.step(action)
        trace.append({k: np.array(v) for k, v in observation.items()})

        if terminated or truncated:
            break

    return trace


def _assert_same(first: list[dict[str, np.ndarray]], second: list[dict[str, np.ndarray]]) -> None:
    """Every observation entry of the two traces matches bit for bit.

    Args:
        first: Output of `_rollout`.
        second: Output of `_rollout`.
    """
    assert len(first) == len(second)

    for step, (a, b) in enumerate(zip(first, second)):
        for key in a:
            assert np.array_equal(a[key], b[key]), f"{key} differs at step {step}"


@pytest.fixture(scope="module")
def reused_env() -> Iterator[AdamUPickPlaceEnv]:
    """One env that the tests reuse, as an eval worker reuses its env."""
    env = make_eval_env("manual_side50", CAMERAS, 96, DETERMINISTIC)
    yield env
    env.close()


def test_fresh_and_reused_env_give_the_same_trajectory(reused_env: AdamUPickPlaceEnv) -> None:
    fresh = make_eval_env("manual_side50", CAMERAS, 96, DETERMINISTIC)
    fresh_trace = _rollout(fresh, SEED)
    fresh.close()

    _rollout(reused_env, SEED + 7)  # an earlier episode, so the env counts as used
    _assert_same(fresh_trace, _rollout(reused_env, SEED))
    _assert_same(fresh_trace, _rollout(reused_env, SEED))


def test_first_frame_of_a_new_env_equals_a_later_frame_of_the_same_state() -> None:
    env = make_eval_env("manual_side50", ["front"], 96, None)
    first, _ = env.reset(seed=SEED)
    later = env._obs()
    env.close()
    assert np.array_equal(first["front"], later["front"])
