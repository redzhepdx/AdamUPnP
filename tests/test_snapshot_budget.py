"""Fresh step budget after a snapshot reset, and the unreachable-snapshot filter."""

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from adamu_pnp.rl.reachability import (
    filter_snapshots,
    load_buffer_split,
    load_held_out_snapshots,
    unreachable_reason,
)
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.scene import TABLE_TOP_Z
from adamu_pnp.sim.task import TaskConfig

MAX_STEPS = 20
SNAPSHOT_STEP = 15


def _late_snapshot(task: TaskConfig) -> dict[str, Any]:
    """A snapshot taken SNAPSHOT_STEP steps into an episode (5 steps from the original limit)."""
    env = AdamUPickPlaceEnv(task, Randomization())
    env.reset(seed=1)

    for _ in range(SNAPSHOT_STEP):
        env.step(np.zeros(4, dtype=np.float32))

    return env.get_snapshot()


def _steps_until_end(env: Any) -> int:
    steps = 0

    while True:
        _, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
        steps += 1

        if terminated or truncated:
            return steps


def test_reset_to_snapshot_budget_and_bit_exact_physics() -> None:
    task = TaskConfig(max_steps=MAX_STEPS)
    snapshot = _late_snapshot(task)
    old, fresh = AdamUPickPlaceEnv(task, Randomization()), AdamUPickPlaceEnv(task, Randomization())
    old.reset_to_snapshot(snapshot)
    fresh.reset_to_snapshot(snapshot, fresh_budget=True)
    assert fresh._step_count == old._step_count == SNAPSHOT_STEP  # the count itself is restored

    for _ in range(3):
        a = old.step(np.full(4, 0.3, dtype=np.float32))
        b = fresh.step(np.full(4, 0.3, dtype=np.float32))
        assert np.array_equal(a[0], b[0])

    assert np.array_equal(old.get_snapshot()["mj_state"], fresh.get_snapshot()["mj_state"])
    old.reset_to_snapshot(snapshot)
    fresh.reset_to_snapshot(snapshot, fresh_budget=True)
    assert _steps_until_end(old) == MAX_STEPS - SNAPSHOT_STEP
    assert _steps_until_end(fresh) == MAX_STEPS


def _moved_nut_snapshot(position: tuple[float, float, float]) -> dict[str, Any]:
    env = AdamUPickPlaceEnv(TaskConfig(), Randomization())
    env.reset(seed=2)
    env.data.qpos[env._nut_qpos_idx : env._nut_qpos_idx + 3] = position
    return env.get_snapshot()


def test_unreachable_rules() -> None:
    env = AdamUPickPlaceEnv(TaskConfig(), Randomization())
    z = TABLE_TOP_Z + 0.009
    cases = {
        "centre": ((0.40, -0.20, z), None),
        "edge_of_reach": ((0.56, -0.20, z), None),
        "too_far_x": ((0.67, -0.20, z), "out_of_reach"),
        "too_far_y": ((0.40, 0.15, z), "out_of_reach"),
        "corner_ik": ((0.57, -0.41, z), "out_of_reach"),
        "off_table": ((0.19, -0.20, z), "off_table"),
        "hanging": ((0.40, -0.20, TABLE_TOP_Z + 0.004), "unsupported"),
    }

    for name, (position, expected) in cases.items():
        assert unreachable_reason(env, _moved_nut_snapshot(position)) == expected, name


def test_filter_counts_by_failure_type_for_train_and_held_out(tmp_path: Path, capsys: Any) -> None:
    good, far = (
        _moved_nut_snapshot((0.40, -0.20, TABLE_TOP_Z + 0.009)),
        _moved_nut_snapshot((0.67, -0.2, TABLE_TOP_Z + 0.009)),
    )
    entries = [
        {"snapshot": good, "split": "train", "failure_type": "dropped"},
        {"snapshot": far, "split": "train", "failure_type": "dropped"},
        {"snapshot": far, "split": "train", "failure_type": "xy_miss"},
        {"snapshot": good, "split": "held_out", "failure_type": "xy_miss"},
        {"snapshot": far, "split": "held_out", "failure_type": "xy_miss"},
    ]
    path = tmp_path / "buffer.pkl"
    path.write_bytes(
        pickle.dumps({"entries": entries, "snapshots": [e["snapshot"] for e in entries[:3]]})
    )
    train, train_types = load_buffer_split(path, "train")
    kept = filter_snapshots(TaskConfig(), train, train_types, "train")
    assert len(kept) == 1
    held = load_held_out_snapshots(path, drop_unreachable_task=TaskConfig())
    assert len(held) == 1
    assert len(load_held_out_snapshots(path)) == 2  # filter is opt-in
    out = capsys.readouterr().out
    assert "train dropped: kept 1 dropped 1" in out
    assert "train xy_miss: kept 0 dropped 1" in out
    assert "held_out xy_miss: kept 1 dropped 1" in out


def test_held_out_loader_keeps_only_held_out_entries(tmp_path: Path) -> None:
    good = _moved_nut_snapshot((0.40, -0.20, TABLE_TOP_Z + 0.009))
    entries = [{"snapshot": good, "split": "held_out"}] * 3 + [
        {"snapshot": good, "split": "train"}
    ] * 2
    path = tmp_path / "buffer.pkl"
    path.write_bytes(pickle.dumps({"entries": entries}))
    assert len(load_held_out_snapshots(path)) == 3
    assert len(load_held_out_snapshots(path, cap=2)) == 2
