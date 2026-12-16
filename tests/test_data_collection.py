"""Failure-state ring and detector, diversity cells, split ratios, and a small end-to-end smoke."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from adamu_pnp.data.agents import GruAgent
from adamu_pnp.data.collection import (
    CellBook,
    DemoCollector,
    ShardWriter,
    SmoothnessGate,
    bin_index,
    cell_count,
    cell_key,
    collect_raw_demos,
    list_shards,
    read_shard,
)
from adamu_pnp.data.episodes import HandoffSettings, action_jump, action_smoothness, handoff_ready
from adamu_pnp.data.failure_states import (
    FailureDetector,
    FailureSettings,
    SnapshotRing,
    collect_failure_states,
    run_failure_episode,
    split_by_seed,
)
from adamu_pnp.data.perturbations import (
    EpisodePerturber,
    PerturbationSettings,
    plan_perturbation,
)
from adamu_pnp.data.render import build_dataset, diverse_order, interleave_modes, split_episodes
from adamu_pnp.rl.module import load_policy
from adamu_pnp.rl.policy import GruActorCritic
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

CELLS = {
    "nut_x": [0.30, 0.54, 4],
    "nut_y": [-0.40, -0.20, 4],
    "yaw": [0.0, 60.0, 3],
    "target_dx": [-0.04, 0.04, 3],
    "target_dy": [-0.04, 0.04, 3],
}


def _filled_ring(n_steps: int, ring_len: int = 41) -> SnapshotRing:
    ring = SnapshotRing(ring_len)

    for step in range(n_steps):
        ring.push(step, {"step": step}, np.full(31, step, np.float32))

    return ring


def test_ring_backup_picks_the_right_snapshot_and_history() -> None:
    """A candidate at step s holds snapshot s, obs s, and obs s-20..s-1 (not obs s itself)."""
    settings = FailureSettings()
    ring = _filled_ring(101)
    candidates = ring.sample_candidates(100, settings, np.random.default_rng(0), 2)
    assert len(candidates) == 2

    for candidate in candidates:
        assert 5 <= candidate.steps_before <= 20
        assert candidate.step == 100 - candidate.steps_before
        assert candidate.snapshot == {"step": candidate.step}
        assert candidate.obs[0] == candidate.step
        assert candidate.obs_history.shape == (20, 31)
        assert candidate.obs_history[-1, 0] == candidate.step - 1
        assert candidate.obs_history[0, 0] == candidate.step - 20


def test_ring_backup_near_episode_start() -> None:
    """Early events clamp the back-up range; before step 5 there is nothing to restore."""
    settings = FailureSettings()
    assert _filled_ring(4).sample_candidates(3, settings, np.random.default_rng(0), 2) == []
    early = _filled_ring(9).sample_candidates(8, settings, np.random.default_rng(0), 5)
    assert sorted(c.steps_before for c in early) == [5, 6, 7, 8]
    assert all(c.obs_history.shape[0] == c.step for c in early)


def _info(**overrides: Any) -> dict[str, Any]:
    info = {
        "fell": False,
        "dropped": False,
        "grasped": False,
        "placed": False,
        "left_flipped": False,
        "xy_err_mm": 50.0,
        "nut_lift": 0.05,
    }
    info.update(overrides)
    return info


def _run_detector(
    infos: list[tuple[dict, bool]],
    truncate_last: bool = False,
    settings: FailureSettings | None = None,
) -> list[tuple]:
    detector = FailureDetector(
        settings or FailureSettings(), TaskConfig(), np.random.default_rng(0), 1
    )
    ring = _filled_ring(len(infos))
    found = []

    for step, (info, held) in enumerate(infos):
        last = step == len(infos) - 1

        for event in detector.observe(step, ring, info, held, False, truncate_last and last):
            found.append((event.failure_type, event.near_failure, event.step))

    return found


def test_detector_drop_is_reported_once() -> None:
    steps = [(_info(grasped=True), True)] * 30 + [(_info(grasped=True, dropped=True), False)] * 5
    assert _run_detector(steps) == [("dropped", False, 30)]


def test_detector_regrasp_is_a_near_failure_and_lost_grasp_is_a_failure() -> None:
    held = (_info(grasped=True), True)
    free = (_info(grasped=True), False)
    assert _run_detector([held] * 25 + [free] * 3 + [held] * 5) == [("grasp_regained", True, 25)]
    lost = _run_detector([held] * 25 + [free] * 40)
    assert lost == [("grasp_lost", False, 25)]


LEGACY = FailureSettings(
    loss_min_steps=1,
    loss_min_move_mm=0.0,
    loss_min_lift=-1.0,
    loss_skip_near_target=False,
    xy_rise_smooth=1,
    xy_rise_min_lift=-1.0,
)


def test_detector_ignores_contact_flicker_and_table_touches() -> None:
    """One lost-contact step, a loss with the nut on the table, or a release at the target is no loss."""
    held = (_info(grasped=True), True)
    free = (_info(grasped=True), False)
    flicker = [held] * 25 + [free] + [held] * 5
    assert _run_detector(flicker) == []
    assert _run_detector(flicker, settings=LEGACY) == [("grasp_regained", True, 25)]
    on_table = (_info(grasped=True, nut_lift=0.0), True)
    low_free = (_info(grasped=True, nut_lift=0.0), False)
    assert _run_detector([on_table] * 25 + [low_free] * 4 + [on_table] * 5) == []
    at_target = (_info(grasped=True, xy_err_mm=5.0), True)
    release = (_info(grasped=True, xy_err_mm=5.0), False)
    assert _run_detector([at_target] * 25 + [release] * 4 + [at_target] * 5) == []


def test_detector_drop_needs_the_loss_to_persist() -> None:
    held = (_info(grasped=True), True)
    drop = (_info(grasped=True, dropped=True), False)
    assert _run_detector([held] * 25 + [drop] + [held] * 5) == []
    assert _run_detector([held] * 25 + [drop] * 4) == [("dropped", False, 25)]


def test_detector_loss_needs_the_nut_to_move_relative_to_the_hand() -> None:
    detector = FailureDetector(FailureSettings(), TaskConfig(), np.random.default_rng(0), 1)
    ring = _filled_ring(40)
    held, free = _info(grasped=True), _info(grasped=True)
    rel = np.zeros(3)

    for step in range(10):
        detector.observe(step, ring, held, True, False, False, rel)

    still = [detector.observe(10 + i, ring, free, False, False, False, rel) for i in range(5)]
    assert not any(still)
    detector.reset()

    for step in range(10):
        detector.observe(step, ring, held, True, False, False, rel)

    moved = [
        detector.observe(10 + i, ring, free, False, False, False, rel + [0, 0.01 * i, 0])
        for i in range(5)
    ]
    assert not any(event for events in moved[:3] for event in events)
    detector.observe(15, ring, held, True, False, False, rel)


def test_detector_xy_rising_needs_a_carried_nut() -> None:
    table = [(_info(grasped=True, nut_lift=0.0, xy_err_mm=3.0 + 1.0 * i), True) for i in range(12)]
    assert _run_detector(table) == []
    assert _run_detector(table, settings=LEGACY) == [("xy_rising", True, 10)]


def test_detector_xy_rising_and_episode_end_types() -> None:
    rising = [(_info(grasped=True, xy_err_mm=30.0 + 1.0 * i), True) for i in range(12)]
    assert _run_detector(rising) == [("xy_rising", True, 10)]
    flat = _info(grasped=True, xy_err_mm=7.0)
    assert _run_detector([(flat, False)] * 30, truncate_last=True)[-1][0] == "xy_miss"
    assert _run_detector([(_info(), False)] * 30, truncate_last=True)[-1][0] == "timeout"
    flipped = _info(left_flipped=True)
    assert _run_detector([(flipped, False)] * 30, truncate_last=True)[-1][0] == "left_flipped"


def _logged_step(env: AdamUPickPlaceEnv, log: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Make `env.step` append (applied action, qpos after) to `log`."""
    original = env.step
    env.step = StepLogger(original, env, log)


class StepLogger:
    """Callable that wraps `env.step` and records what a replay has to reproduce."""

    def __init__(
        self, step: Any, env: AdamUPickPlaceEnv, log: list[tuple[np.ndarray, np.ndarray]]
    ) -> None:
        """Wrap a bound `step`.

        Args:
            step: The env's original bound step method.
            env: The env, for its qpos.
            log: Receives one (action, qpos) pair per step.
        """
        self.step, self.env, self.log = step, env, log

    def __call__(self, action: np.ndarray) -> tuple:
        """Step, then record the action given and the resulting qpos."""
        result = self.step(action)
        self.log.append((np.array(action, dtype=np.float64), self.env.data.qpos.copy()))
        return result


def test_snapshot_captures_applied_force_and_restores_exactly() -> None:
    """A snapshot taken during a push restores the push: same state, bit for bit, in a new env."""
    randomization = Randomization(p_nut_flipped=0.5, action_noise_std=0.1)
    env = AdamUPickPlaceEnv(TaskConfig(max_steps=40), randomization)
    env.reset(seed=3)
    action = np.array([0.2, -0.1, 0.0, -1.0])

    for _ in range(3):
        env.step(action)

    env.data.xfrc_applied[env._nut_body, :3] = [0.4, -0.2, 0.1]
    snapshot = env.get_snapshot()
    after = []

    for _ in range(4):
        env.step(action)
        after.append(env.data.qpos.copy())

    fresh = AdamUPickPlaceEnv(TaskConfig(max_steps=40), randomization)
    fresh.reset_to_snapshot(snapshot)
    assert np.array_equal(fresh.data.xfrc_applied, snapshot_xfrc(env, snapshot))

    for expected in after:
        fresh.step(action)
        assert np.array_equal(fresh.data.qpos, expected)

    assert not np.allclose(after[-1], after[0])


def snapshot_xfrc(env: AdamUPickPlaceEnv, snapshot: dict[str, Any]) -> np.ndarray:
    """(nbody, 6) applied force stored inside `snapshot`, read back through a scratch data."""
    scratch = AdamUPickPlaceEnv(env.task, env.randomization)
    scratch.reset_to_snapshot(snapshot)
    return scratch.data.xfrc_applied.copy()


def test_push_without_the_force_in_the_snapshot_would_differ() -> None:
    """The captured force matters: the same state without it diverges."""
    env = AdamUPickPlaceEnv(TaskConfig(max_steps=40), Randomization())
    env.reset(seed=5)
    env.data.xfrc_applied[env._nut_body, :3] = [3.0, 0.0, 0.0]
    pushed = env.get_snapshot()
    env.data.xfrc_applied[:] = 0.0
    clean = env.get_snapshot()
    assert not np.array_equal(pushed["mj_state"], clean["mj_state"])


def test_plan_is_reproducible_and_perturbations_end_before_stored_states(tmp_path: Path) -> None:
    """Every stored entry follows the push window, holds no force and replays bit-exactly."""
    ckpt = tmp_path / "closed.ckpt"
    _write_checkpoint(ckpt, 3.0)
    settings = PerturbationSettings(
        p_perturb=1.0,
        p_stochastic=0.0,
        kind_weights={"push_hand": 1.0},
        trigger_weights={"step": 1.0},
        start_step_range=(8, 8),
        duration_range=(3, 3),
        hand_force_range=(50.0, 50.0),
    )
    assert plan_perturbation(np.random.default_rng(1), settings) == plan_perturbation(
        np.random.default_rng(1), settings
    )
    task = TaskConfig(max_steps=60)
    randomization = Randomization(p_nut_flipped=0.5, action_noise_std=0.1)
    env = AdamUPickPlaceEnv(task, randomization)
    agent = GruAgent(load_policy(ckpt, "cpu"), True)
    log: list[tuple[np.ndarray, np.ndarray]] = []
    _logged_step(env, log)
    failure = FailureSettings(per_event=3, max_per_episode=8)
    detector = FailureDetector(failure, task, np.random.default_rng(0))
    entries, outcome = run_failure_episode(
        env, agent, 7, detector, SnapshotRing(failure.ring_len), settings
    )
    window = outcome["perturbation"]
    assert window["start"] == 8 and window["end"] == 10
    assert entries and all(e["step"] > window["end"] for e in entries)
    assert all(e["perturbation"] == window for e in entries)
    fresh = AdamUPickPlaceEnv(task, randomization)

    for entry in entries:
        fresh.reset_to_snapshot(entry["snapshot"])
        assert not fresh.data.xfrc_applied.any()

        for step in range(entry["step"], min(entry["step"] + 8, len(log))):
            fresh.step(log[step][0])
            assert np.array_equal(fresh.data.qpos, log[step][1])


def test_perturber_clears_forces_and_leaves_unplanned_episodes_alone() -> None:
    env = AdamUPickPlaceEnv(TaskConfig(max_steps=20), Randomization())
    _, info = env.reset(seed=1)
    action = np.array([0.1, 0.2, 0.3, -1.0])
    idle = EpisodePerturber(env, None, PerturbationSettings(), np.random.default_rng(0))
    assert np.array_equal(idle.before_step(0, action, False, info), action)
    assert idle.record() is None
    plan = {
        "kind": "push_nut",
        "trigger": "step",
        "delay": 0,
        "start_step": 0,
        "duration": 2,
        "direction": [1.0, 0.0, 0.0],
        "magnitude": 20.0,
    }
    push = EpisodePerturber(env, plan, PerturbationSettings(), np.random.default_rng(0))
    push.before_step(0, action, False, info)
    assert env.data.xfrc_applied[env._nut_body, 0] > 0
    push.clear_force()
    assert not env.data.xfrc_applied.any()
    push.before_step(2, action, False, info)
    assert not env.data.xfrc_applied.any() and push.record()["end"] == 0


def test_split_by_seed_never_mixes_an_episode() -> None:
    entries = [{"seed": s} for s in range(20) for _ in range(2)]
    split_by_seed(entries, 0.1, np.random.default_rng(0))
    held = {e["seed"] for e in entries if e["split"] == "held_out"}
    train = {e["seed"] for e in entries if e["split"] == "train"}
    assert len(held) == 2 and not held & train


def test_cell_bins_and_cap() -> None:
    assert bin_index(0.30, 0.30, 0.54, 4) == 0 and bin_index(0.5399, 0.30, 0.54, 4) == 3
    assert bin_index(9.0, 0.30, 0.54, 4) == 3 and bin_index(-9.0, 0.30, 0.54, 4) == 0
    assert cell_count(CELLS) == 4 * 4 * 3 * 3 * 3 * 3
    layout = {
        "nut_xy": [0.43, -0.30],
        "nut_yaw": float(np.radians(130.0)),  # 130 mod 60 = 10 deg -> bin 0
        "target_xy": [0.42, -0.10],
        "nut_flipped": True,
    }
    meta = {"start_layout": layout, "failure_type": "dropped"}
    key = cell_key(meta, CELLS, (0.42, -0.10), with_failure=True)
    assert key == (2, 2, 0, 1, 1, 1, 0, "dropped")
    book = CellBook(3)
    assert [book.try_add(key) for _ in range(5)] == [True, True, True, False, False]
    assert book.filled == 1


def test_collector_rejects_an_unreachable_target() -> None:
    gate = SmoothnessGate(1.0, 1.0, 80, 1)
    with pytest.raises(ValueError):
        DemoCollector("normal", CELLS, (0.42, -0.1), 1, 10_000, 1, gate, None, None, 0)


def test_smoothness_gate_calibrates_from_a_percentile() -> None:
    gate = SmoothnessGate(None, None, 80, 5)

    for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
        gate.record({"mean_action_rate": rate, "max_abs_delta_xyz": rate / 2})

    assert not gate.passes({"mean_action_rate": 0.0, "max_abs_delta_xyz": 0.0})
    assert gate.calibrate_if_ready()
    assert gate.max_rate == pytest.approx(0.42)
    assert gate.passes({"mean_action_rate": 0.4, "max_abs_delta_xyz": 0.1})
    assert not gate.passes({"mean_action_rate": 0.5, "max_abs_delta_xyz": 0.1})


def test_action_smoothness_and_handoff_helpers() -> None:
    actions = np.array([[0.1, 0, 0, 1], [0.1, 0, 0, 1], [0.4, 0, 0, 1.0]], np.float32)
    rate, max_delta = action_smoothness(actions, np.zeros(4, np.float32))
    assert max_delta == pytest.approx(0.3) and rate == pytest.approx((1.005 + 0 + 0.3) / 3, abs=1e-2)
    assert action_jump(np.array([0, 0, 0, 1.0]), np.array([0, 0, 0, -1.0])) == pytest.approx(2.0)
    settings = HandoffSettings(condition="held_lifted", hold_steps=5)
    assert not handoff_ready(settings, 50, 4) and handoff_ready(settings, 50, 5)
    fixed = HandoffSettings(condition="fixed_steps", fixed_steps=10)
    assert not handoff_ready(fixed, 9, 99) and handoff_ready(fixed, 10, 0)


def test_split_prefixes_keep_the_mode_ratio() -> None:
    rng = np.random.default_rng(0)
    metas = {
        mode: [{"cell": [i % 37, i % 5]} for i in range(520)]
        for mode in ("normal", "recovery", "handover")
    }
    train, val, balanced = split_episodes(metas, 20, rng)
    assert len(val) == 60 and len(train) == 1500 and balanced == 1500
    assert not set(train) & set(val)

    for n in (10, 100, 1000, 1500):
        counts = Counter(mode for mode, _ in train[:n])
        assert max(counts.values()) - min(counts.values()) <= 1
        assert len(counts) == 3

    assert Counter(mode for mode, _ in train[:1500]) == {
        "normal": 500,
        "recovery": 500,
        "handover": 500,
    }


def test_interleave_stops_balance_at_the_shortest_mode() -> None:
    merged, balanced = interleave_modes({"a": [0, 1, 2], "b": [0], "c": [0, 1]})
    assert balanced == 3 and len(merged) == 6
    assert Counter(mode for mode, _ in merged[:3]) == {"a": 1, "b": 1, "c": 1}


def test_diverse_order_covers_cells_before_repeating() -> None:
    cells = [(i % 4,) for i in range(40)]
    order = diverse_order(cells, np.random.default_rng(0))
    assert sorted(order) == list(range(40))
    assert len({cells[i] for i in order[:4]}) == 4


def _write_checkpoint(path: Path, jaw_bias: float) -> None:
    """Random-init GRU whose jaw output is pinned: -3 = open, +3 = closed, other axes ~0."""
    config = {
        "hidden_size": 16,
        "encoder_sizes": (16,),
        "head_size": 16,
        "obs_features": "engineered",
    }
    torch.manual_seed(0)
    model = GruActorCritic(31, 4, **config)
    with torch.no_grad():
        model.actor[-1].bias.zero_()
        model.actor[-1].bias[3] = jaw_bias
    meta = {"obs_dim": 31, "act_dim": 4, "model": config}
    torch.save({"policy_meta": meta, "state_dict": model.state_dict()}, path)


@pytest.mark.slow
def test_end_to_end_smoke(tmp_path: Path) -> None:
    """Failure buffer -> three raw modes -> bit-exact replay -> LeRobot dataset, at toy sizes."""
    open_ckpt, closed_ckpt = tmp_path / "open.ckpt", tmp_path / "closed.ckpt"
    _write_checkpoint(open_ckpt, -3.0)
    _write_checkpoint(closed_ckpt, 3.0)
    task = {"max_steps": 40}
    randomization = {"p_nut_flipped": 0.5, "action_noise_std": 0.1}
    entries, stats = collect_failure_states(
        {
            "checkpoint": str(closed_ckpt),
            "randomization": randomization,
            "task": task,
            "settings": {},
            "deterministic": True,
        },
        target_entries=4,
        max_episodes=2,
        first_seed=10,
        chunk_size=2,
        n_workers=0,
        max_per_type=None,
        held_out_fraction=0.5,
        split_seed=0,
    )
    assert stats["class_counts"]["all"] == {"timeout": 4}
    assert {e["split"] for e in entries} == {"train", "held_out"}

    raw_root = tmp_path / "raw"

    for mode, collector_ckpt in (
        ("normal", open_ckpt),
        ("recovery", closed_ckpt),
        ("handover", closed_ckpt),
    ):
        spec = {
            "mode": mode,
            "collector": str(collector_ckpt),
            "recovery": str(open_ckpt),
            "deterministic": True,
            "randomization": randomization,
            "task": task,
            "failure": {"per_event": 1},
            "takeover": {"events": ["timeout"], "budget_steps": 20, "warm_start": True},
            "handoff": {"condition": "fixed_steps", "fixed_steps": 1, "jump_threshold": 5.0},
            "keep_failures": True,
        }
        writer = ShardWriter(raw_root / mode, 2, task)
        collector = DemoCollector(
            mode,
            CELLS,
            (0.42, -0.10),
            3,
            2,
            1,
            SmoothnessGate(100.0, 100.0, 80, 1),
            writer,
            ShardWriter(raw_root / mode, 2, task, prefix="tagged"),
            5,
        )
        result = collect_raw_demos(collector, spec, 100, 6, 2, 0)
        assert result["accepted"] == 2, (mode, result)
        assert len(list_shards(raw_root / mode)) == 1

    episodes, _ = read_shard(list_shards(raw_root / "handover")[0])
    assert all(e["meta"]["episode_type"] == "handover" for e in episodes)
    assert set(episodes[0]["agent_id"].tolist()) == {0, 1}

    report = build_dataset(
        raw_root,
        tmp_path / "lerobot",
        ["normal", "recovery", "handover"],
        ["top", "wrist"],
        64,
        0,
        0,
        False,
        0,
        tmp_path / "videos",
    )
    assert report["episodes"] == {"normal": 2, "recovery": 2, "handover": 2}
    assert report["n_train"] == 6 and report["balanced_train_prefix"] == 6


def test_gru_agent_warm_start_matches_acting_through_history() -> None:
    torch.manual_seed(0)
    model = GruActorCritic(31, 4, hidden_size=16, encoder_sizes=(16,), head_size=16)
    history = np.random.default_rng(0).normal(size=(6, 31)).astype(np.float32)
    through = GruAgent(model)
    through.start(None)

    for row in history[:-1]:
        through.act(row)

    warm = GruAgent(model)
    warm.start(history[:-1])
    assert np.allclose(through.act(history[-1]), warm.act(history[-1]), atol=1e-6)
