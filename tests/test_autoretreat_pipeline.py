"""The scripted retreat and the rate limiter seen by the RL wrapper, the demo recorder and IL grading."""

import mujoco
import numpy as np
import pytest

from adamu_pnp.data.episodes import COLLECTOR_ID, SCRIPT_ID, EpisodeRecorder
from adamu_pnp.imitation.evaluation import success_at_tolerances
from adamu_pnp.rl.envs import EPISODE_KEYS, EpisodeAutoResetWrapper, episode_summary
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.task import TaskConfig, task_from_stored

OPEN_STILL = np.array([0.0, 0.0, 0.0, -1.0], np.float32)


def _put_nut_at_target(env: AdamUPickPlaceEnv) -> None:
    """Teleport the nut flat and at rest onto the target, as if it were just released."""
    index = env._nut_qpos_idx
    env.data.qpos[index : index + 3] = [*env.target_xy, env.task.nut_rest_z]
    env.data.qpos[index + 3 : index + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[env._nut_qvel_idx : env._nut_qvel_idx + 6] = 0.0
    env._peak_lift = 0.05
    mujoco.mj_forward(env.model, env.data)


def test_autoreset_wrapper_steps_through_the_script_in_one_transition() -> None:
    wrapper = EpisodeAutoResetWrapper(AdamUPickPlaceEnv(TaskConfig(reward="precise")))
    wrapper.reset(seed=0)
    _put_nut_at_target(wrapper.env.unwrapped)
    _, reward, terminated, _, info = wrapper.step(OPEN_STILL)
    assert terminated and reward > 4000.0  # trigger-step reward plus the bonus at the retreat end
    episode = dict(zip(EPISODE_KEYS, info["ep_vec"]))
    assert episode["placed"] == 1.0 and episode["hand_lift_started"] == 1.0
    assert episode["episode_len"] > 3
    summary = episode_summary(info["ep_vec"][None], 8.0, require_placed=True)
    assert summary["nut_stayed_during_lift"] == 1.0 and summary["success_2mm"] == 1.0


def test_recorder_stores_executed_actions_and_tags_scripted_steps() -> None:
    env = AdamUPickPlaceEnv(TaskConfig())
    obs, info = env.reset(seed=0)
    recorder = EpisodeRecorder(info)
    command = np.array([1.0, -1.0, 0.0, -1.0], np.float32)
    recorder.add(obs, command, COLLECTOR_ID)
    obs, reward, _, _, info = env.step(command)
    recorder.after(info, reward)
    _put_nut_at_target(env)
    terminated = False

    while not terminated:
        recorder.add(obs, OPEN_STILL, COLLECTOR_ID)
        obs, reward, terminated, _, info = env.step(OPEN_STILL)
        recorder.after(info, reward)

    arrays = recorder.arrays()
    assert np.allclose(arrays["command"][0], command)
    assert np.allclose(arrays["action"][0], [0.25, -0.25, 0.0, -1.0])  # limited from rest
    assert arrays["agent_id"][0] == COLLECTOR_ID and arrays["agent_id"][1] == COLLECTOR_ID
    assert np.all(arrays["agent_id"][2:] == SCRIPT_ID) and info["placed"]
    assert not np.array_equal(arrays["action"][2:], arrays["command"][2:])


def test_imitation_grading_uses_the_end_of_the_retreat() -> None:
    env = AdamUPickPlaceEnv(TaskConfig())
    env.reset(seed=0)
    _put_nut_at_target(env)
    terminated = False

    while not terminated:
        _, _, terminated, _, info = env.step(OPEN_STILL)

    assert success_at_tolerances(env, info) == {2: True, 3: True, 5: True, 10: True, 15: True}
    assert success_at_tolerances(env, {**info, "placed": False}) == {
        2: False,
        3: False,
        5: False,
        10: False,
        15: False,
    }


def test_imitation_grading_v1_checks_the_final_state_per_tolerance() -> None:
    env = AdamUPickPlaceEnv(TaskConfig(autoretreat=False, success_hold_steps=0))
    env.reset(seed=0)
    _put_nut_at_target(env)
    index = env._nut_qpos_idx
    env.data.qpos[index] += 0.004  # 4 mm off the target
    mujoco.mj_forward(env.model, env.data)
    env.data.ctrl[env._jaw_actuators] = 0.0
    assert success_at_tolerances(env, {}) == {2: False, 3: False, 5: True, 10: True, 15: True}


def test_stored_task_without_the_new_keys_keeps_them_off() -> None:
    legacy = task_from_stored({"success_xy_tol": 0.002})
    assert legacy.action_rate_limit == 0.0 and not legacy.autoretreat
    current = task_from_stored({"action_rate_limit": 0.25, "autoretreat": True})
    assert current.action_rate_limit == 0.25 and current.autoretreat


def _hand_lift_top_height(margin: float, monkeypatch: pytest.MonkeyPatch) -> float:
    """Raise a faked hand 7.5 mm per script step; return its height when hand_lift_top_step is set."""
    env = AdamUPickPlaceEnv(TaskConfig(retreat_margin=margin))
    env.reset(seed=0)
    _put_nut_at_target(env)
    height = [0.0]
    monkeypatch.setattr(env, "_retreat_height", lambda: height[0])
    env._metrics["script_step"] = 0

    while env._metrics["hand_lift_top_step"] < 0:
        height[0] += 0.0075
        env._advance_script(fell=False)

    return height[0]


def test_retreat_margin_lifts_above_the_gate_before_the_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = TaskConfig().success_retreat_height
    assert gate <= _hand_lift_top_height(0.0, monkeypatch) < gate + 0.0075
    assert gate + 0.010 <= _hand_lift_top_height(0.010, monkeypatch) < gate + 0.010 + 0.0075


def test_stored_task_without_retreat_margin_gets_the_default() -> None:
    assert task_from_stored({"autoretreat": True}).retreat_margin == 0.010
