"""Raw demo collection: workers roll episodes, the parent applies smoothness, diversity cells and shards.

Workers only simulate and return successful candidates; every acceptance decision (smoothness
thresholds, per-cell cap, targets) lives in the parent, so the thresholds can be calibrated from the
first candidates and the worker count never changes which episodes are kept.
"""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from adamu_pnp.data.agents import load_agent, task_for_collection
from adamu_pnp.data.episodes import (
    HandoffSettings,
    TakeoverSettings,
    run_normal_episode,
    run_takeover_episode,
)
from adamu_pnp.data.failure_states import FailureDetector, FailureSettings, SnapshotRing
from adamu_pnp.data.workers import ChunkPool
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization

HEX_PERIOD_DEG = 60.0  # a hex nut looks the same after 60 degrees of yaw
ARRAY_KEYS = (
    "state",
    "action",
    "command",
    "applied_action",
    "reward",
    "agent_id",
    "flags",
    "xy_err_mm",
)


# ---------------------------------------------------------------- diversity cells
def bin_index(value: float, low: float, high: float, count: int) -> int:
    """Index of the uniform bin of [low, high) that holds `value`, clipped into range.

    Args:
        value: Quantity to bin.
        low: Lower edge of the first bin.
        high: Upper edge of the last bin.
        count: Number of bins.
    """
    index = int(np.floor((value - low) / (high - low) * count))
    return int(min(max(index, 0), count - 1))


def cell_count(spec: dict[str, Sequence[float]]) -> int:
    """Number of cells before the failure-type factor: product of every axis' bins times the 3 nut states.

    Args:
        spec: {axis: [low, high, bins]} for nut_x, nut_y, yaw (bins only), target_dx, target_dy.
    """
    total = 3  # nut state: flat up, flat upside-down, standing on an edge

    for axis in ("nut_x", "nut_y", "yaw", "target_dx", "target_dy"):
        total *= int(spec[axis][-1])

    return total


def cell_key(
    meta: dict[str, Any],
    spec: dict[str, Sequence[float]],
    target_center: Sequence[float],
    with_failure: bool,
) -> tuple:
    """Scenario cell of an episode from its start layout (the original start for takeovers).

    Args:
        meta: Episode meta with `start_layout` (nut_xy, nut_yaw, target_xy, nut_flipped).
        spec: Bin ranges, see `cell_count`.
        target_center: Task target centre; the target offset is binned relative to it.
        with_failure: Add the failure type to the key (recovery and handover).
    """
    layout = meta["start_layout"]
    nut_x, nut_y = layout["nut_xy"]
    yaw_deg = float(np.degrees(layout["nut_yaw"])) % HEX_PERIOD_DEG
    target_dx = layout["target_xy"][0] - target_center[0]
    target_dy = layout["target_xy"][1] - target_center[1]
    key = (
        bin_index(nut_x, *spec["nut_x"]),
        bin_index(nut_y, *spec["nut_y"]),
        bin_index(yaw_deg, 0.0, HEX_PERIOD_DEG, int(spec["yaw"][-1])),
        bin_index(target_dx, *spec["target_dx"]),
        bin_index(target_dy, *spec["target_dy"]),
        int(bool(layout["nut_flipped"])),
        int(bool(layout.get("nut_on_side", False))),
    )
    return key + ((meta["failure_type"],) if with_failure else ())


class CellBook:
    """Accepted-episode count per scenario cell, with a per-cell cap."""

    def __init__(self, cap: int) -> None:
        """Create an empty book.

        Args:
            cap: Most accepted episodes per cell.
        """
        self.cap = cap
        self.counts: Counter = Counter()

    def try_add(self, key: tuple) -> bool:
        """Count the episode if its cell has room.

        Args:
            key: Cell key.

        Returns:
            True when accepted.
        """

        if self.counts[key] >= self.cap:
            return False

        self.counts[key] += 1
        return True

    @property
    def filled(self) -> int:
        """Cells with at least one accepted episode."""
        return len(self.counts)


# ---------------------------------------------------------------- smoothness gate
def percentile_table(values: Sequence[float]) -> dict[str, float]:
    """p10, p50, p75, p90, p95, p99 and the count of a sample.

    Args:
        values: Sample; may be empty.
    """

    if len(values) == 0:
        return {"n": 0}

    table = {f"p{q}": float(np.percentile(values, q)) for q in (10, 50, 75, 90, 95, 99)}
    table["n"] = len(values)
    return table


class SmoothnessGate:
    """Accepts episodes whose actions are smooth; thresholds are fixed or calibrated from a sample."""

    def __init__(
        self,
        max_rate: float | None,
        max_delta: float | None,
        percentile: float,
        calibration_episodes: int,
    ) -> None:
        """Create the gate.

        Args:
            max_rate: Upper limit on mean_action_rate; None = calibrate.
            max_delta: Upper limit on max |delta a| over xyz; None = calibrate.
            percentile: Calibration keeps this percentile of the sample (e.g. 80 = smoothest 80 %).
            calibration_episodes: Successful candidates gathered before the thresholds are set.
        """
        self.max_rate, self.max_delta = max_rate, max_delta
        self.percentile = percentile
        self.calibration_episodes = calibration_episodes
        self.rates: list[float] = []
        self.deltas: list[float] = []

    @property
    def calibrated(self) -> bool:
        """Both thresholds are known."""
        return self.max_rate is not None and self.max_delta is not None

    def record(self, meta: dict[str, Any]) -> None:
        """Add a successful candidate to the distributions.

        Args:
            meta: Episode meta with mean_action_rate and max_abs_delta_xyz.
        """
        self.rates.append(float(meta["mean_action_rate"]))
        self.deltas.append(float(meta["max_abs_delta_xyz"]))

    def calibrate_if_ready(self) -> bool:
        """Set missing thresholds from the recorded sample once it is large enough.

        Returns:
            True when this call set the thresholds.
        """

        if self.calibrated or len(self.rates) < self.calibration_episodes:
            return False

        if self.max_rate is None:
            self.max_rate = float(np.percentile(self.rates, self.percentile))

        if self.max_delta is None:
            self.max_delta = float(np.percentile(self.deltas, self.percentile))

        return True

    def passes(self, meta: dict[str, Any]) -> bool:
        """Whether the episode is smooth enough (False while uncalibrated).

        Args:
            meta: Episode meta.
        """

        if not self.calibrated:
            return False

        return (
            meta["mean_action_rate"] <= self.max_rate and meta["max_abs_delta_xyz"] <= self.max_delta
        )

    def report(self) -> dict[str, Any]:
        """Thresholds and the sample distributions they were set from."""
        return {
            "max_rate": self.max_rate,
            "max_delta": self.max_delta,
            "rate_distribution": percentile_table(self.rates),
            "delta_distribution": percentile_table(self.deltas),
        }


# ---------------------------------------------------------------- shards
class ShardWriter:
    """Writes accepted episodes as compressed npz shards, `shard_size` episodes each."""

    def __init__(
        self, root: Path, shard_size: int, task: dict[str, Any], prefix: str = "shard"
    ) -> None:
        """Create the writer.

        Args:
            root: Directory for the shards (created).
            shard_size: Episodes per shard file.
            task: TaskConfig fields of the collection, stored in every shard for replay.
            prefix: File name prefix.
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.task = task
        self.prefix = prefix
        self.buffer: list[dict[str, Any]] = []
        self.shards_written = 0
        self.episodes_written = 0

    def add(self, episode: dict[str, Any]) -> None:
        """Buffer an episode and flush when the shard is full.

        Args:
            episode: Episode dict from data.episodes.
        """
        self.buffer.append(episode)

        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        """Write the buffered episodes as one shard."""

        if not self.buffer:
            return

        lengths = [len(e["action"]) for e in self.buffer]
        arrays = {key: np.concatenate([e[key] for e in self.buffer]) for key in ARRAY_KEYS}
        snapshots = np.empty(len(self.buffer), dtype=object)

        for i, episode in enumerate(self.buffer):
            snapshots[i] = episode["start_snapshot"]

        path = self.root / f"{self.prefix}_{self.shards_written:05d}.npz"
        np.savez_compressed(
            path,
            **arrays,
            final_mj_state=np.stack([e["final_mj_state"] for e in self.buffer]),
            offsets=np.concatenate([[0], np.cumsum(lengths)]),
            meta=json.dumps([e["meta"] for e in self.buffer]),
            task=json.dumps(self.task),
            start_snapshots=snapshots,
        )
        self.episodes_written += len(self.buffer)
        self.shards_written += 1
        self.buffer = []


def read_shard(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read one shard back into episode dicts.

    Args:
        path: A shard .npz written by `ShardWriter`.

    Returns:
        (episodes, task dict). Each episode has the arrays, start_snapshot, final_mj_state, meta.
    """
    with np.load(path, allow_pickle=True) as stored:
        offsets = stored["offsets"]
        metas = json.loads(str(stored["meta"]))
        task = json.loads(str(stored["task"]))
        keys = [key for key in ARRAY_KEYS if key in stored.files]  # older shards lack `command`
        episodes = []

        for i, meta in enumerate(metas):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            episode = {key: stored[key][lo:hi] for key in keys}
            episode["start_snapshot"] = stored["start_snapshots"][i]
            episode["final_mj_state"] = stored["final_mj_state"][i]
            episode["meta"] = meta
            episodes.append(episode)
    return episodes, task


def list_shards(root: Path) -> list[Path]:
    """Shard files under a mode directory, in write order.

    Args:
        root: Directory holding `shard_*.npz`.
    """
    return sorted(Path(root).glob("shard_*.npz"))


# ---------------------------------------------------------------- workers
def collect_demo_chunk(chunk: tuple[Sequence[int], dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker: roll one episode per seed in the requested mode.

    Args:
        chunk: (seeds, spec) with `mode`, `collector` / `recovery` checkpoints, `deterministic`,
            `randomization` and `task` overrides, `failure` / `takeover` / `handoff` settings,
            and `keep_failures` (return unsuccessful episodes too).

    Returns:
        One dict per seed: {"outcome": {...}, "episode": episode dict or None}.
    """
    seeds, spec = chunk
    mode = spec["mode"]
    task = task_for_collection(spec["collector"], spec["task"])
    env = AdamUPickPlaceEnv(task, Randomization(**spec["randomization"]))
    collector = load_agent(spec["collector"], spec["deterministic"])
    recovery = load_agent(spec["recovery"], spec["deterministic"]) if mode != "normal" else None
    settings = FailureSettings(**spec["failure"])
    takeover = TakeoverSettings(**{**spec["takeover"], "events": tuple(spec["takeover"]["events"])})
    handoff = HandoffSettings(**spec["handoff"])
    results = []

    for seed in seeds:
        rng = np.random.default_rng(int(seed))

        if mode == "normal":
            episode = run_normal_episode(env, collector, int(seed))
            episode["outcome"] = {
                "seed": int(seed),
                "success": episode["meta"]["success"],
                "episode_type": "normal",
            }
        else:
            detector = FailureDetector(settings, task, rng, per_event=1)
            ring = SnapshotRing(settings.ring_len)
            episode = run_takeover_episode(
                env, collector, recovery, int(seed), mode, detector, ring, takeover, handoff, rng
            )

        outcome = episode["outcome"]
        keep = "meta" in episode and (outcome["success"] or spec["keep_failures"])
        results.append({"outcome": outcome, "episode": episode if keep else None})

    env.close()
    return results


# ---------------------------------------------------------------- orchestration
class DemoCollector:
    """Parent-side acceptance for one mode: smoothness, cell cap, targets, shard writing."""

    def __init__(
        self,
        mode: str,
        cells: dict[str, Sequence[float]],
        target_center: Sequence[float],
        cap: int,
        target_count: int,
        min_cells: int,
        gate: SmoothnessGate,
        writer: ShardWriter,
        tagged_writer: ShardWriter,
        max_tagged: int,
    ) -> None:
        """Create the collector.

        Args:
            mode: "normal", "recovery" or "handover".
            cells: Bin ranges, see `cell_count`.
            target_center: Task target centre.
            cap: Accepted episodes per cell.
            target_count: Accepted episodes wanted.
            min_cells: Distinct filled cells wanted besides the count.
            gate: Smoothness gate (applied to normal episodes only).
            writer: Shard writer for accepted episodes.
            tagged_writer: Shard writer for handover-mode successes that never handed back.
            max_tagged: Cap on those tagged episodes written.

        Raises:
            ValueError: If the cap times the cell count cannot reach the target.
        """

        if cap * cell_count(cells) < target_count:
            raise ValueError("cells * cap is smaller than target_count: widen the bins or the cap")

        self.mode, self.cells, self.target_center = mode, cells, target_center
        self.book = CellBook(cap)
        self.target_count, self.min_cells = target_count, min_cells
        self.gate, self.writer, self.tagged_writer = gate, writer, tagged_writer
        self.max_tagged = max_tagged
        self.pending: list[dict[str, Any]] = []  # normal successes waiting for calibration
        self.counts: Counter = Counter()
        self.by_type: dict[str, Counter] = {}
        self.jumps: list[float] = []
        self.accepted = 0

    @property
    def done(self) -> bool:
        """Target count reached and enough cells filled."""
        return self.accepted >= self.target_count and self.book.filled >= self.min_cells

    def _accept(self, episode: dict[str, Any]) -> None:
        """Cell cap, then write.

        Args:
            episode: Stored episode dict with `meta` and the arrays.
        """
        meta = episode["meta"]
        key = cell_key(meta, self.cells, self.target_center, self.mode != "normal")

        if not self.book.try_add(key):
            self.counts["rejected_cell_full"] += 1
            return

        meta["cell"] = list(key)
        self.writer.add(episode)
        self.accepted += 1

    def _consider_normal(self, episode: dict[str, Any]) -> None:
        """Smoothness gate, queued until calibrated.

        Args:
            episode: Stored normal episode dict with `meta` and the arrays.
        """
        self.gate.record(episode["meta"])

        if not self.gate.calibrated:
            self.pending.append(episode)

            if self.gate.calibrate_if_ready():
                queued, self.pending = self.pending, []

                for item in queued:
                    self._consider_normal_queued(item)

            return

        if self.gate.passes(episode["meta"]):
            self._accept(episode)
        else:
            self.counts["rejected_not_smooth"] += 1

    def consume(self, results: list[dict[str, Any]]) -> None:
        """Apply the acceptance rules to one round of worker results.

        Args:
            results: Concatenated worker outputs, see `collect_demo_chunk`.
        """

        for result in results:
            outcome, episode = result["outcome"], result["episode"]
            self.counts["episodes"] += 1
            self.counts["unreachable_snapshot"] += int(bool(outcome.get("unreachable")))
            failure_type = outcome.get("failure_type")

            if failure_type is not None:
                self.counts["takeovers"] += 1
                stats = self.by_type.setdefault(failure_type, Counter())
                stats["takeovers"] += 1
                stats["successes"] += int(bool(outcome.get("success")))

            if outcome.get("handoff_jump") is not None:
                self.jumps.append(float(outcome["handoff_jump"]))

            self.counts["successes"] += int(bool(outcome.get("success")))

            if episode is None:
                continue

            if self.done:
                continue

            meta = episode["meta"]

            if self.mode == "normal":
                self._consider_normal(episode)
            elif self.mode == "handover" and meta["episode_type"] != "handover":
                self.counts["handoff_not_used"] += 1

                if (
                    self.tagged_writer.episodes_written + len(self.tagged_writer.buffer)
                    < self.max_tagged
                ):
                    self.tagged_writer.add(episode)
            else:
                self._accept(episode)

    def finalize(self) -> None:
        """Budget spent: calibrate on whatever sample exists and settle the queued episodes."""

        if self.mode != "normal" or self.gate.calibrated or not self.gate.rates:
            return

        self.gate.calibration_episodes = len(self.gate.rates)
        self.gate.calibrate_if_ready()
        queued, self.pending = self.pending, []

        for item in queued:
            self._consider_normal_queued(item)

    def _consider_normal_queued(self, episode: dict[str, Any]) -> None:
        """Settle a queued episode against the (now calibrated) gate without recording it twice.

        Args:
            episode: A queued normal episode, already recorded in the gate.
        """

        if self.gate.passes(episode["meta"]):
            self._accept(episode)
        else:
            self.counts["rejected_not_smooth"] += 1

    def stats(self) -> dict[str, Any]:
        """Counts, per-failure-type recovery rates, cell fill and handoff-jump distribution."""
        return {
            "accepted": self.accepted,
            "cells_filled": self.book.filled,
            "counts": dict(self.counts),
            "by_failure_type": {k: dict(v) for k, v in self.by_type.items()},
            "handoff_jump": percentile_table(self.jumps),
            "smoothness": self.gate.report(),
        }


def collect_raw_demos(
    collector: DemoCollector,
    spec: dict[str, Any],
    first_seed: int,
    max_episodes: int,
    chunk_size: int,
    n_workers: int,
    on_round: Any = None,
) -> dict[str, Any]:
    """Run rounds of episodes until the collector is done or the episode budget is spent.

    Args:
        collector: Parent-side acceptance state.
        spec: Worker spec, see `collect_demo_chunk`.
        first_seed: Seeds run first_seed, first_seed + 1, ...
        max_episodes: Episode budget (attempts, accepted or not).
        chunk_size: Episodes per worker call.
        n_workers: Worker processes (0 = inline).
        on_round: Optional callable(stats dict) after every round.

    Returns:
        Final `DemoCollector.stats()` plus `budget_exhausted`.
    """
    pool = ChunkPool(n_workers)
    next_seed = first_seed

    try:
        while not collector.done and next_seed - first_seed < max_episodes:
            n_chunks = max(n_workers, 1)
            budget = min(n_chunks * chunk_size, max_episodes - (next_seed - first_seed))
            seeds = list(range(next_seed, next_seed + budget))
            next_seed += budget
            chunks = [(seeds[i::n_chunks], spec) for i in range(n_chunks) if seeds[i::n_chunks]]
            results = [r for part in pool.map(collect_demo_chunk, chunks) for r in part]
            collector.consume(results)

            if on_round is not None:
                on_round(collector.stats())
    finally:
        pool.close()

    collector.finalize()
    collector.writer.flush()
    collector.tagged_writer.flush()
    stats = collector.stats()
    stats["budget_exhausted"] = not collector.done
    return stats
