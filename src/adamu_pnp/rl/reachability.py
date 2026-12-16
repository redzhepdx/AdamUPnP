"""Stored failure snapshots: load a split, and drop those no policy can finish (nut out of reach or off the table)."""

import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.scene import TABLE_CENTER, TABLE_HALF, TABLE_TOP_Z
from adamu_pnp.sim.task import TaskConfig

REACH_MARGIN_M = 0.01  # the pinch point may sit this far inside a nut's footprint and still hold it
IK_TOL_M = 0.005  # a nut whose clamped hand goal the arm misses by more than this is out of reach
UNSUPPORTED_Z_M = (
    0.006  # centre height above the table; a flat hex rests at 0.009, so less = hanging off an edge
)
REASONS = ("out_of_reach", "off_table", "unsupported")


def unreachable_reason(
    env: AdamUPickPlaceEnv, snapshot: dict[str, Any], margin: float = REACH_MARGIN_M
) -> str | None:
    """Why no policy can place the nut from this snapshot, or None if it is playable.

    Three rules, checked in this order on the restored state:
    1. off_table: nut centre outside the table top shrunk by the nut's largest half extent.
    2. unsupported: nut centre lower than a resting nut can be (hanging over an edge).
    3. out_of_reach: nut xy outside the env's hand clamp [ee_low, ee_high] widened by `margin`,
       or the arm cannot reach the clamped hand goal at the lowest hand height (IK error
       above `IK_TOL_M`; the arm reaches x ~ 0.25-0.56 and y ~ -0.42..-0.08 at rest height).

    Args:
        env: Env with the task of the run (its clamp is the real workspace).
        snapshot: `env.get_snapshot()` dict.
        margin: Slack on the hand clamp in metres.
    """
    env.reset_to_snapshot(snapshot)
    nut = env.nut_pos()
    radius = float(env.model.geom_size[env._nut_geom].max())

    for axis in (0, 1):
        if abs(nut[axis] - TABLE_CENTER[axis]) > TABLE_HALF[axis] - radius:
            return "off_table"

    if nut[2] - TABLE_TOP_Z < UNSUPPORTED_Z_M:
        return "unsupported"

    low, high = env._ee_low, env._ee_high

    if np.any(nut[:2] < low[:2] - margin) or np.any(nut[:2] > high[:2] + margin):
        return "out_of_reach"

    goal = np.array([*np.clip(nut[:2], low[:2], high[:2]), low[2]])
    _, error = env.ik.solve(env.data.qpos, goal, env._hand_down, iters=60)
    return "out_of_reach" if error > IK_TOL_M else None


def load_buffer_split(path: str | Path, split: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Snapshots of one split of a failure buffer, with their failure types.

    Args:
        path: Pickle with "entries" (each with split, failure_type, snapshot), as written by
            failure_states.save_failure_buffer; a plain snapshot list also loads, as split "train".
        split: "train" or "held_out".

    Returns:
        (snapshots, failure types); the types are "unknown" for a plain list.
    """
    with open(path, "rb") as f:
        payload = pickle.load(f)

    if isinstance(payload, dict) and "entries" in payload:
        entries = [e for e in payload["entries"] if e.get("split") == split]
        return [e["snapshot"] for e in entries], [e.get("failure_type", "unknown") for e in entries]

    if split != "train":
        return [], []

    snapshots = payload["snapshots"] if isinstance(payload, dict) else payload
    return list(snapshots), ["unknown"] * len(snapshots)


def filter_snapshots(
    task: TaskConfig,
    snapshots: list[dict[str, Any]],
    failure_types: list[str],
    label: str,
) -> list[dict[str, Any]]:
    """Keep the playable snapshots and print kept / dropped counts per failure type and reason.

    Args:
        task: Task of the run (sets the hand clamp).
        snapshots: Snapshots to filter, in order.
        failure_types: One failure type per snapshot.
        label: Name for the log line, e.g. "train" or "held_out".

    Returns:
        The kept snapshots, in the original order.
    """
    env = AdamUPickPlaceEnv(task, Randomization())
    kept, dropped = Counter(), Counter()
    reasons: Counter = Counter()
    result = []

    for snapshot, failure_type in zip(snapshots, failure_types):
        reason = unreachable_reason(env, snapshot)

        if reason is None:
            kept[failure_type] += 1
            result.append(snapshot)
        else:
            dropped[failure_type] += 1
            reasons[reason] += 1

    print(
        f"[drop_unreachable] {label}: kept {len(result)} / dropped {len(snapshots) - len(result)}"
        f" of {len(snapshots)}; reasons {dict(reasons)}",
        flush=True,
    )

    for failure_type in sorted(set(kept) | set(dropped)):
        print(
            f"[drop_unreachable] {label} {failure_type}: kept {kept[failure_type]}"
            f" dropped {dropped[failure_type]}",
            flush=True,
        )

    return result


def load_held_out_snapshots(
    path: str | Path, cap: int | None = None, drop_unreachable_task: TaskConfig | None = None
) -> list[dict[str, Any]]:
    """Snapshots of the held-out entries of a failure buffer (dict with "entries", each with a split).

    Args:
        path: Pickle written by failure_states.save_failure_buffer.
        cap: Keep at most this many, in stored order; None keeps all. Applied after the filter.
        drop_unreachable_task: If set, drop snapshots no policy can finish (see
            `unreachable_reason`), judged with this task's hand clamp; counts are printed per type.

    Returns:
        The `snapshot` dicts of the entries whose split is "held_out" (empty if the file has none).
    """
    snapshots, failure_types = load_buffer_split(path, "held_out")

    if drop_unreachable_task is not None and snapshots:
        snapshots = filter_snapshots(drop_unreachable_task, snapshots, failure_types, "held_out")

    return snapshots[:cap] if cap is not None else snapshots
