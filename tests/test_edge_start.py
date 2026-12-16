"""Recovery preset (edge-standing starts, expanded areas), tilt shaping and edge metrics."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from adamu_pnp.rl.envs import EPISODE_KEYS, edge_summary
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization, sample_episode_params
from adamu_pnp.sim.task import TaskConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "randomization"
ACTION = np.array([0.0, 0.0, 0.0, -1.0])


def _preset(name: str) -> Randomization:
    return Randomization(**yaml.safe_load((CONFIGS / f"{name}.yaml").read_text()))


def test_recovery_preset_edge_rate_and_flat_only_presets() -> None:
    rng = np.random.default_rng(0)
    draws = [sample_episode_params(_preset("recovery"), rng) for _ in range(4000)]
    assert abs(np.mean([d["nut_on_side"] for d in draws]) - 0.25) < 0.03

    for name in ("heavy", "collector", "low", "none"):
        preset = _preset(name)
        assert preset.p_nut_on_side == 0.0 and preset.nut_x_range is None

        if name == "heavy":  # heavy has the wider target area and the spawn distance rule only
            assert preset.target_x_range == (0.32, 0.52) or preset.target_x_range == [0.32, 0.52]
            continue

        params = sample_episode_params(preset, rng)
        assert params["nut_on_side"] == 0.0
        assert not any(
            key.endswith(("_lo", "_hi")) or key == "min_nut_target_dist" for key in params
        )

    assert _preset("recovery").action_noise_std == _preset("heavy").action_noise_std


def test_recovery_areas_and_min_nut_target_distance() -> None:
    preset = _preset("recovery")
    env = AdamUPickPlaceEnv(TaskConfig(max_steps=3), preset)

    for seed in range(60):
        env.reset(seed=seed)
        nut = env.start_layout["nut_xy"]
        target = env.target_xy
        assert preset.nut_x_range[0] <= nut[0] <= preset.nut_x_range[1]
        assert preset.nut_y_range[0] <= nut[1] <= preset.nut_y_range[1]
        assert preset.target_x_range[0] <= target[0] <= preset.target_x_range[1]
        assert preset.target_y_range[0] <= target[1] <= preset.target_y_range[1]
        assert np.linalg.norm(nut - target) >= preset.min_nut_target_dist - 1e-9


def test_edge_start_stands_on_side_and_stays_put() -> None:
    env = AdamUPickPlaceEnv(TaskConfig(), replace(_preset("recovery"), p_nut_on_side=1.0))

    for seed in range(3):
        env.reset(seed=seed)
        assert env.start_layout["nut_on_side"] and env.tilt_deg() > 80.0

        for _ in range(10):
            env.step(ACTION)

        assert env.tilt_deg() > 80.0


def _shaping_gap(edge: bool, gamma: float = 1.0) -> tuple[float, float, float]:
    """(sum of reward difference shaping-on minus off, tilt at start, tilt at end)."""
    rand = replace(_preset("recovery"), p_nut_on_side=1.0 if edge else 0.0, p_nut_flipped=0.0)
    rand = replace(rand, action_noise_std=0.0)
    off = AdamUPickPlaceEnv(TaskConfig(), rand)
    on = AdamUPickPlaceEnv(TaskConfig(edge_tilt_shaping=9.0, edge_tilt_gamma=gamma), rand)
    off.reset(seed=4)
    on.reset(seed=4)
    start = on.tilt_deg()
    gap = 0.0
    actions = np.random.default_rng(1).uniform(-1, 1, (12, 4))

    for action in actions:
        action[2] = -abs(action[2])  # press down to disturb the nut
        gap += on.step(action)[1] - off.step(action)[1]

    return gap, start, on.tilt_deg()


def test_shaping_is_zero_when_off_or_on_flat_starts() -> None:
    rand = replace(_preset("recovery"), p_nut_on_side=1.0, action_noise_std=0.0)
    first = AdamUPickPlaceEnv(TaskConfig(), rand)
    second = AdamUPickPlaceEnv(TaskConfig(edge_tilt_shaping=0.0), rand)
    first.reset(seed=2)
    second.reset(seed=2)
    assert first.step(ACTION)[1] == second.step(ACTION)[1]
    gap, _, _ = _shaping_gap(edge=False)
    assert abs(gap) < 1e-9


def test_shaping_is_potential_based() -> None:
    """With gamma = 1 the shaping telescopes: its sum is w * (tilt_start - tilt_end) / 90."""
    gap, start, end = _shaping_gap(edge=True, gamma=1.0)
    assert abs(gap - 9.0 * (start - end) / 90.0) < 1e-6


def test_episode_metrics_flag_edge_starts_and_flatness() -> None:
    for p_side, expect_edge in ((1.0, 1.0), (0.0, 0.0)):
        rand = replace(_preset("recovery"), p_nut_on_side=p_side, p_nut_flipped=0.0)
        env = AdamUPickPlaceEnv(TaskConfig(max_steps=3), rand)
        env.reset(seed=1)

        for _ in range(3):
            info = env.step(ACTION)[4]

        metrics = info["episode_metrics"]
        assert metrics["edge_start"] == expect_edge
        assert metrics["became_flat"] == (1.0 - expect_edge)
        assert metrics["steps_to_flat"] == (-1.0 if expect_edge else 1.0)


def test_edge_summary_splits_by_start_type() -> None:
    rows = np.zeros((5, len(EPISODE_KEYS)), np.float32)
    col = {key: EPISODE_KEYS.index(key) for key in EPISODE_KEYS}
    rows[:, col["edge_start"]] = [1, 1, 1, 0, 0]
    rows[:, col["became_flat"]] = [1, 1, 0, 1, 1]
    rows[:, col["steps_to_flat"]] = [10, 30, -1, 1, 5]
    rows[:, col["xy_err_mm"]] = [1.0, 9.0, 1.0, 1.0, 1.0]
    summary = edge_summary(rows, 8.0)
    assert summary["n_episodes"] == 3.0
    assert abs(summary["became_flat"] - 2 / 3) < 1e-6 and summary["steps_to_flat"] == 20.0
    assert abs(summary["success_2mm"] - 2 / 3) < 1e-6
    assert edge_summary(rows[3:4], 8.0) == {"n_episodes": 0.0}


def test_shaping_pays_for_tipping_toward_flat() -> None:
    rand = replace(_preset("recovery"), p_nut_on_side=1.0, action_noise_std=0.0)
    env = AdamUPickPlaceEnv(TaskConfig(edge_tilt_shaping=9.0, edge_tilt_gamma=1.0), rand)
    env.reset(seed=2)
    env._prev_tilt = env.tilt_deg() + 30.0  # pretend the nut was 30 deg more tilted a step ago
    assert abs(env._edge_tilt_reward() - 9.0 * 30.0 / 90.0) < 1e-6
    assert env._edge_tilt_reward() == 0.0 * 9.0  # the potential did not change since


def test_heavy_target_area_and_distance_rule() -> None:
    preset = _preset("heavy")
    env = AdamUPickPlaceEnv(TaskConfig(max_steps=3), preset)

    for seed in range(60):
        env.reset(seed=seed)
        assert 0.32 <= env.target_xy[0] <= 0.52 and -0.20 <= env.target_xy[1] <= -0.08
        assert np.linalg.norm(env.start_layout["nut_xy"] - env.target_xy) >= 0.06 - 1e-9


def test_collector_and_low_start_unchanged_by_optional_keys() -> None:
    """Presets without the new keys draw the nut and target exactly as the margin formula says."""

    for name in ("collector", "low"):
        preset = _preset(name)
        env = AdamUPickPlaceEnv(TaskConfig(max_steps=3), preset)
        task = env.task

        for seed in range(10):
            env.reset(seed=seed)
            margin = preset.target_margin
            assert (
                abs(env.target_xy[0] - task.target_center[0]) <= task.target_jitter + margin + 1e-9
            )
            nut = env.start_layout["nut_xy"]
            assert task.nut_x[0] - preset.spawn_margin - 1e-9 <= nut[0]
