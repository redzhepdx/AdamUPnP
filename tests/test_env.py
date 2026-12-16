import pickle

import mujoco
import numpy as np
import pytest
import yaml

from adamu_pnp import STATE_DIM, STATE_LAYOUT, AdamUPickPlaceEnv, Randomization, TaskConfig
from adamu_pnp.sim.expert import expert_action


def _load_randomization(name: str) -> Randomization:
    with open(f"configs/randomization/{name}.yaml") as handle:
        return Randomization(**yaml.safe_load(handle))


def _random_actions(seed: int, count: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, (count, 4)).astype(np.float32)


def test_spaces_and_determinism() -> None:
    env = AdamUPickPlaceEnv()
    obs1, _ = env.reset(seed=5)
    obs2, _ = env.reset(seed=5)
    assert obs1.shape == (STATE_DIM,) and np.allclose(obs1, obs2)
    action = np.array([0.2, -0.2, -0.25, 1.0], np.float32)  # within the rate limit from rest
    first = env.step(action)[0]
    env.reset(seed=5)
    second = env.step(action)[0]
    assert np.allclose(first, second, atol=1e-5)
    assert np.allclose(first[STATE_LAYOUT["prev_action"]], action)


def test_reset_distribution_inside_regions() -> None:
    env = AdamUPickPlaceEnv()
    task = env.task

    for seed in range(20):
        obs, info = env.reset(seed=seed)
        nut = obs[STATE_LAYOUT["nut_pos"]]
        assert task.nut_x[0] - 1e-3 <= nut[0] <= task.nut_x[1] + 1e-3
        assert task.nut_y[0] - 1e-3 <= nut[1] <= task.nut_y[1] + 1e-3
        assert abs(nut[2] - task.nut_rest_z) < 2e-3
        assert "xy_err_mm" in info and "tilt_deg" in info


def test_expert_solves_task_and_reports_metrics() -> None:
    # The expert is a high-gain P controller: under the rate limiter its lagged commands overshoot
    # and it never grasps, so it runs without the limiter (the retreat script stays on).
    env = AdamUPickPlaceEnv(
        task=TaskConfig(success_xy_tol=0.02, action_rate_limit=0.0),
        randomization=_load_randomization("low"),
    )
    successes = 0

    for seed in range(5):
        obs, _ = env.reset(seed=seed)

        for _ in range(env.task.max_steps):
            obs, _, terminated, truncated, info = env.step(expert_action(obs, env.task))

            if terminated or truncated:
                break

        metrics = info["episode_metrics"]
        successes += metrics["placed"]

        if metrics["placed"]:
            assert metrics["grasped"] and metrics["carried"] and not metrics["left_flipped"]
            assert metrics["xy_err_mm"] <= 20.0 and metrics["tilt_deg"] <= 8.0

    assert successes >= 4


def test_flipped_start_is_flat_upside_down() -> None:
    env = AdamUPickPlaceEnv(randomization=Randomization(p_nut_flipped=1.0))
    obs, info = env.reset(seed=0)
    assert info["nut_flipped"] and env.nut_axis_z() < -0.99 and info["tilt_deg"] < 1.0


def _run(env: AdamUPickPlaceEnv, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    observations, qpos = [], []

    for action in actions:
        observations.append(env.step(action)[0])
        qpos.append(env.data.qpos.copy())

    return np.array(observations), np.array(qpos)


@pytest.mark.parametrize("name", ["heavy", "low"])
def test_snapshot_restore_is_bit_exact(name: str) -> None:
    randomization = _load_randomization(name)
    actions = _random_actions(1, 60)
    env = AdamUPickPlaceEnv(randomization=randomization)
    env.reset(seed=3)
    _run(env, actions[:30])
    snapshot = pickle.loads(pickle.dumps(env.get_snapshot()))
    obs_a, qpos_a = _run(env, actions[30:])

    obs, _ = env.reset_to_snapshot(snapshot)
    obs_b, qpos_b = _run(env, actions[30:])
    assert np.array_equal(obs_a, obs_b) and np.array_equal(qpos_a, qpos_b)

    fresh = AdamUPickPlaceEnv(randomization=randomization)
    fresh.reset(seed=99)
    fresh.reset_to_snapshot(snapshot)
    obs_c, qpos_c = _run(fresh, actions[30:])
    assert np.array_equal(obs_a, obs_c) and np.array_equal(qpos_a, qpos_c)


def test_snapshot_is_small() -> None:
    env = AdamUPickPlaceEnv()
    env.reset(seed=0)
    assert len(pickle.dumps(env.get_snapshot())) < 20_000


def test_action_rate_penalty_in_reward() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig(action_rate_penalty=1.0, action_rate_limit=0.0))
    env.reset(seed=0)
    reward = env.step(np.array([1.0, 0, 0, 0], np.float32))[1]
    assert reward == pytest.approx(-1.0)


def _put_nut_at_target(env: AdamUPickPlaceEnv, offset_xy: tuple[float, float] = (0.0, 0.0)) -> None:
    """Teleport the nut flat and at rest onto the target, as if it were just released."""
    index = env._nut_qpos_idx
    env.data.qpos[index : index + 3] = [
        env.target_xy[0] + offset_xy[0],
        env.target_xy[1] + offset_xy[1],
        env.task.nut_rest_z,
    ]
    env.data.qpos[index + 3 : index + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[env._nut_qvel_idx : env._nut_qvel_idx + 6] = 0.0
    env._peak_lift = 0.05
    mujoco.mj_forward(env.model, env.data)


def test_success_v2_needs_hold_then_retreat() -> None:
    open_hold = np.array([0.0, 0.0, 0.0, -1.0], np.float32)
    env = AdamUPickPlaceEnv(
        task=TaskConfig(success_hold_steps=10, reward="precise", autoretreat=False)
    )
    env.reset(seed=0)
    _put_nut_at_target(env)

    for step in range(1, 10):
        _, _, terminated, _, info = env.step(open_hold)
        assert not terminated and info["hold_count"] == step and not info["placed"]

    _, reward, terminated, _, info = env.step(open_hold)
    assert terminated and info["placed"] and info["hold_count"] == 10
    assert info["episode_metrics"]["placed"] and reward > 1000.0  # bonus paid at hold completion


def test_success_v2_hand_must_retreat() -> None:
    open_hold = np.array([0.0, 0.0, 0.0, -1.0], np.float32)
    env = AdamUPickPlaceEnv(
        task=TaskConfig(success_hold_steps=10, success_retreat_height=1.0, autoretreat=False)
    )
    env.reset(seed=0)
    _put_nut_at_target(env)

    for _ in range(20):
        _, _, terminated, _, info = env.step(open_hold)
        assert not terminated

    assert info["hold_count"] >= 20 and not info["placed"]


def test_success_v2_hold_resets_when_nut_moves_and_is_penalised() -> None:
    open_hold = np.array([0.0, 0.0, 0.0, -1.0], np.float32)
    env = AdamUPickPlaceEnv(task=TaskConfig(success_hold_steps=10, autoretreat=False))
    env.reset(seed=0)
    _put_nut_at_target(env)

    for _ in range(5):
        env.step(open_hold)

    _put_nut_at_target(env, offset_xy=(0.004, 0.0))  # nut pushed 4 mm out of tolerance
    _, reward, terminated, _, info = env.step(open_hold)
    assert not terminated and info["hold_count"] == 0
    assert env._hold_reward(env.nut_pos(), open_hold) < -3.0


def test_success_v1_ends_on_first_placed_step() -> None:
    open_hold = np.array([0.0, 0.0, 0.0, -1.0], np.float32)
    env = AdamUPickPlaceEnv(task=TaskConfig(success_hold_steps=0, autoretreat=False))
    env.reset(seed=0)
    _put_nut_at_target(env)
    _, _, terminated, _, info = env.step(open_hold)
    assert terminated and info["placed"]


def test_smoothness_metrics_and_jaw_switches() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig(jaw_switch_penalty=3.0, action_rate_limit=0.0))
    env.reset(seed=0)
    jaw_commands = [-1, -1, 1, 1, -1, 1, -1]  # 4 sign changes; the first 2 are free

    for t, jaw in enumerate(jaw_commands):
        sign = 1.0 if t % 2 else -1.0
        _, _, _, _, info = env.step(np.array([sign, 0, 0, jaw], np.float32))

    metrics = env._episode_metrics()
    assert metrics["gripper_open_close_count"] == 4
    assert metrics["largest_move_change"] == pytest.approx(2.0)
    # |+-1 - (-+1)| every step after the first
    assert metrics["hand_move_change"] == pytest.approx(2.0)


def test_rate_limiter_bounds_the_executed_action_and_fills_prev_action() -> None:
    limit = 0.25
    env = AdamUPickPlaceEnv(task=TaskConfig(action_rate_limit=limit))
    env.reset(seed=0)
    previous = np.zeros(4)

    for action in _random_actions(1, 30):
        obs, _, terminated, truncated, info = env.step(action)
        executed = info["executed_action"]
        assert np.all(np.abs(executed[:3] - previous[:3]) <= limit + 1e-6)
        assert executed[3] == pytest.approx(action[3])  # the jaw is not limited
        assert np.array_equal(obs[STATE_LAYOUT["prev_action"]], executed)
        previous = executed

        if terminated or truncated:
            break

    metrics = env._episode_metrics()
    assert metrics["largest_move_change"] <= limit + 1e-6 and metrics["speed_capped_share"] > 0.5


def test_rate_limiter_passes_small_changes_and_replays_its_own_output() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig(action_rate_limit=0.25))
    env.reset(seed=3)
    small = np.array([0.2, -0.1, 0.05, 1.0], np.float32)
    assert np.array_equal(env.step(small)[4]["executed_action"], small)
    env.reset(seed=3)
    executed = [env.step(a)[4]["executed_action"] for a in _random_actions(2, 20)]
    final = env.get_snapshot()["mj_state"]
    env.reset(seed=3)
    replayed = [env.step(a)[4]["executed_action"] for a in executed]
    assert np.array_equal(np.stack(executed), np.stack(replayed))
    assert np.array_equal(env.get_snapshot()["mj_state"], final)


def test_rate_limiter_off_executes_the_clipped_command() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig(action_rate_limit=0.0))
    env.reset(seed=0)
    info = env.step(np.array([2.0, -0.7, 1.0, -1.0], np.float32))[4]
    assert np.allclose(info["executed_action"], [1.0, -0.7, 1.0, -1.0])


OPEN_STILL = np.array([0.0, 0.0, 0.0, -1.0], np.float32)


def _run_retreat(env: AdamUPickPlaceEnv, policy_action: np.ndarray) -> list[tuple]:
    """Trigger the retreat from a placed nut (open, still hand), then step with `policy_action`
    until the episode ends; returns every step from the trigger on."""
    _put_nut_at_target(env)
    steps = [env.step(OPEN_STILL)]

    while not (steps[-1][2] or steps[-1][3]) and len(steps) < 60:
        steps.append(env.step(policy_action))

    return steps


def test_autoretreat_runs_the_script_and_pays_the_bonus_at_its_end() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig(reward="precise"))
    env.reset(seed=0)
    steps = _run_retreat(env, OPEN_STILL)
    trigger, scripted = steps[0], steps[1:]
    assert trigger[4]["script_next"] and not trigger[4]["scripted"] and not trigger[2]
    assert all(step[4]["scripted"] for step in scripted)
    assert all(step[1] == 0.0 for step in scripted[:-1])
    final = scripted[-1]
    assert final[2] and final[4]["placed"] and final[1] == pytest.approx(4000.0)
    assert final[4]["episode_metrics"]["hand_lift_started"]
    assert final[4]["retreat_mm"] >= 30.0
    executed = np.stack([step[4]["executed_action"] for step in steps])
    assert np.all(np.abs(np.diff(executed[:, :3], axis=0)) <= 0.25 + 1e-6)
    assert np.all(executed[1:, 3] == -1.0)  # jaw fully open during the script


def test_autoretreat_ignores_the_policy_action() -> None:
    results = []

    for action in (OPEN_STILL, np.array([1.0, -1.0, -1.0, 1.0], np.float32)):
        env = AdamUPickPlaceEnv(task=TaskConfig())
        env.reset(seed=0)
        steps = _run_retreat(env, action)
        results.append(np.stack([step[4]["executed_action"] for step in steps]))

    assert np.array_equal(results[0], results[1])


def test_autoretreat_fails_when_the_nut_leaves_tolerance() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig())
    env.reset(seed=0)
    _put_nut_at_target(env)
    assert env.step(OPEN_STILL)[4]["script_next"]
    _put_nut_at_target(env, offset_xy=(0.004, 0.0))  # pushed 4 mm away mid-retreat
    _, reward, terminated, _, info = env.step(OPEN_STILL)
    assert terminated and not info["placed"] and reward == 0.0
    assert info["episode_metrics"]["hand_lift_started"] and not info["episode_metrics"]["placed"]


def test_autoretreat_is_not_cut_by_the_time_limit() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig(max_steps=1))
    env.reset(seed=0)
    steps = _run_retreat(env, OPEN_STILL)
    assert not steps[0][3] and len(steps) > 2
    assert steps[-1][2] and steps[-1][4]["placed"]


def test_autoretreat_snapshot_mid_retreat_is_bit_exact() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig())
    env.reset(seed=0)
    _put_nut_at_target(env)
    env.step(OPEN_STILL)
    env.step(OPEN_STILL)
    snapshot = env.get_snapshot()
    assert snapshot["metrics"]["script_step"] == 1
    original = [env.step(OPEN_STILL) for _ in range(3)]
    fresh = AdamUPickPlaceEnv(task=TaskConfig())
    fresh.reset(seed=1)
    fresh.reset_to_snapshot(snapshot)
    restored = [fresh.step(OPEN_STILL) for _ in range(3)]

    for a, b in zip(original, restored):
        assert np.array_equal(a[0], b[0]) and a[4]["scripted"] and b[4]["scripted"]


def test_scripted_steps_are_left_out_of_the_smoothness_metrics() -> None:
    env = AdamUPickPlaceEnv(task=TaskConfig(action_rate_limit=0.0))
    env.reset(seed=0)
    env.step(np.array([1.0, 0, 0, -1.0], np.float32))
    steps = _run_retreat(env, OPEN_STILL)  # trigger step: x goes 1 -> 0
    metrics = steps[-1][4]["episode_metrics"]
    assert metrics["hand_move_change"] == pytest.approx(1.0)  # the one policy-to-policy change
    assert metrics["episode_len"] > 3
