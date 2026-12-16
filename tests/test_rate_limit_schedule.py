"""Training-only schedules: the action-rate-limit ramp, the retreat ramp cap and scene stages."""

from types import SimpleNamespace

from adamu_pnp.rl.envs import make_env
from adamu_pnp.rl.module import GruPPOModule, scheduled_value
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

SCHEDULE = {"start": 1.0, "end": 0.25, "begin_step": 100, "end_step": 300}


def test_scheduled_value_holds_then_ramps_then_holds() -> None:
    assert scheduled_value(SCHEDULE, 0) == 1.0
    assert scheduled_value(SCHEDULE, 100) == 1.0
    assert abs(scheduled_value(SCHEDULE, 200) - 0.625) < 1e-9
    assert scheduled_value(SCHEDULE, 300) == 0.25
    assert scheduled_value(SCHEDULE, 10_000) == 0.25


def test_wrapper_sets_limit_and_script_ramp_stays_capped() -> None:
    env = make_env(TaskConfig(action_rate_limit=0.25), Randomization(), None)
    env.set_action_rate_limit(1.0)
    inner = env.unwrapped
    assert inner.task.action_rate_limit == 1.0
    assert inner._script_ramp() == inner.task.retreat_ramp
    env.set_action_rate_limit(0.1)
    assert inner._script_ramp() == 0.1
    env.close()


def test_set_scene_replaces_randomization_and_task_fields() -> None:
    env = make_env(TaskConfig(), Randomization(p_nut_on_side=0.5), None)
    env.set_scene({"p_nut_on_side": 0.0, "nut_x_range": [0.36, 0.48]}, {"p_start_held": 0.3})
    inner = env.unwrapped
    assert inner.randomization.p_nut_on_side == 0.0
    assert inner.randomization.nut_x_range == (0.36, 0.48)
    assert inner.task.p_start_held == 0.3

    for seed in range(5):
        env.reset(seed=seed)
        assert not inner.start_layout.get("nut_on_side", False)

    env.close()


def test_limit_schedule_counts_from_the_scene_stage_start() -> None:
    schedule = {**SCHEDULE, "after_scene_stage": 2}
    sent: list[float] = []
    collector = SimpleNamespace(set_action_rate_limit=sent.append)
    module = SimpleNamespace(
        config=SimpleNamespace(action_rate_limit_schedule=schedule),
        task=TaskConfig(),
        env_steps=5_000,
        scene_stage=1,
        scene_stage_starts=[0, 1_000],
    )
    assert GruPPOModule._apply_action_rate_limit_schedule(module, collector) == 1.0
    module.scene_stage = 2
    module.scene_stage_starts.append(4_800)
    assert abs(GruPPOModule._apply_action_rate_limit_schedule(module, collector) - 0.625) < 1e-9
    assert sent == [1.0, 0.625]
