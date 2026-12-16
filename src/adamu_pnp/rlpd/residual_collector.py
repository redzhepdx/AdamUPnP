"""Online experience of the residual agent: step the eval envs under base (+ residual) actions.

Every slot runs one episode at a time. A slot keeps the base action chunk of its last query, the
position in it, the frozen features of the last two frames, and the count of base queries, so the
base is queried every `chunk_length` policy steps from the episode start with the sampling noise
seeded by (episode seed, query index) -- the sim-eval scheme. A transition stores the state, the
conditioning features, the base action and chunk position of the step and of the next step.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from adamu_pnp.rlpd.residual_agent import ResidualSacAgent
from adamu_pnp.rlpd.residual_base import FrozenBase
from adamu_pnp.rlpd.residual_buffers import FieldBuffer
from adamu_pnp.rlpd.residual_metrics import termination_cause
from adamu_pnp.rlpd.residual_workers import SUCCESS_REWARD, ResidualEnvWorkers


@dataclass
class Slot:
    """State of the episode running in one worker."""

    seed: int
    observation: dict[str, np.ndarray]
    frame: Tensor  # (frame_dim,) features of the current frame
    cond: Tensor  # (cond_dim,) float16 conditioning [previous frame, current frame]
    chunk: np.ndarray  # (chunk_length, 4) base actions of the last query
    position: int  # index of the current step inside `chunk`
    n_queries: int  # base queries made in this episode
    length: int = 0
    correction_mm: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)
    # stage: 0 approach (not grasped yet), 1 carry (grasped), 2 place (carried to the target).
    # abs_delta_mm: summed |correction| per axis; stage_abs_mm: summed xyz-mean |correction| per stage.
    stage: int = 0
    peak_lift_mm: float = 0.0
    abs_delta_mm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    stage_abs_mm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    stage_steps: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def observe(self, delta_mm: np.ndarray, result: dict[str, Any]) -> None:
        """Account one step: the correction that was applied and the stage the step ended in.

        Args:
            delta_mm: (3,) |correction| of the step per axis [mm].
            result: Worker result of the step (grasped, carried and lift_mm are optional).
        """
        self.abs_delta_mm += delta_mm
        self.stage_abs_mm[self.stage] += float(delta_mm.mean())
        self.stage_steps[self.stage] += 1
        self.peak_lift_mm = max(self.peak_lift_mm, float(result.get("lift_mm", 0.0)))
        self.stage = 2 if result.get("carried") else int(bool(result.get("grasped")))


class ResidualCollector:
    """Runs episodes in the workers and stores their transitions."""

    def __init__(
        self,
        workers: ResidualEnvWorkers,
        base: FrozenBase,
        agent: ResidualSacAgent | None,
        buffer: FieldBuffer | None,
        seeds: Iterator[int],
        residual: bool = True,
        deterministic: bool = False,
        record_trace: bool = False,
        rules: dict[str, Any] | None = None,
    ) -> None:
        """Hold the parts; `start` begins the episodes.

        Args:
            workers: Started residual env workers; one slot per worker.
            base: The frozen base policy.
            agent: Residual agent; None (or `residual` False) runs the base alone.
            buffer: Receives every transition; None stores nothing (evaluation).
            seeds: Reset seeds of the episodes, consumed in order; a slot idles when it runs out.
            residual: Add the agent's correction to the base action.
            deterministic: tanh(mean) instead of a sampled correction.
            record_trace: Keep the observation, conditioning and base action of slot 0 at every
                step (used by the online-versus-offline feature check).
            rules: Failure-rule fields sent with every reset; None keeps the rules of the workers.
        """
        self.workers = workers
        self.base = base
        self.agent = agent
        self.buffer = buffer
        self.seeds = seeds
        self.residual = residual and agent is not None
        self.deterministic = deterministic
        self.record_trace = record_trace
        self.rules = rules
        self.device = base.device
        self.slots: list[Slot | None] = [None] * len(workers)
        self.env_steps = 0

    def start(self) -> None:
        """Begin a fresh episode in every slot that still has a seed (drops running ones)."""
        self.slots = [None] * len(self.workers)
        self._begin_episodes(list(range(len(self.slots))))

    def active(self) -> bool:
        """True while at least one slot runs an episode."""
        return any(slot is not None for slot in self.slots)

    def _begin_episodes(self, indices: list[int]) -> None:
        """Reset the given slots with the next seeds and set up their first features and chunk.

        Args:
            indices: Slot indices to (re)start; those without a seed left stay idle.
        """
        jobs = {}

        for index in indices:
            seed = next(self.seeds, None)
            self.slots[index] = None

            if seed is not None:
                jobs[index] = (int(seed), None, self.rules)

        if not jobs:
            return

        observations = self.workers.reset(jobs)
        order = list(jobs)
        frames = self.base.encode_frames([observations[i] for i in order])
        chunks = self.base.query_chunks(
            [(observations[i], observations[i], jobs[i][0], 0) for i in order]
        )

        for row, index in enumerate(order):
            cond = torch.cat([frames[row], frames[row]]).half()
            self.slots[index] = Slot(
                jobs[index][0], observations[index], frames[row], cond, chunks[row], 0, 1
            )
            self._trace(index, self.slots[index])

    def _trace(self, index: int, slot: Slot) -> None:
        """Append slot 0's current step to the trace when recording.

        Args:
            index: Slot index.
            slot: Its state.
        """

        if self.record_trace and index == 0:
            slot.trace.append(
                {
                    "observation": slot.observation,
                    "cond": slot.cond.float().cpu().numpy(),
                    "a_base": slot.chunk[slot.position].copy(),
                    "position": slot.position,
                }
            )

    def step(self) -> list[dict[str, Any]]:
        """One vector step over the running slots; returns the episodes that ended.

        Returns:
            Per finished episode, see `_episode_record`.
        """
        indices = [i for i, slot in enumerate(self.slots) if slot is not None]

        if not indices:
            return []

        slots = [self.slots[i] for i in indices]
        cond = torch.stack([s.cond for s in slots])
        a_base = torch.as_tensor(np.stack([s.chunk[s.position] for s in slots]), device=self.device)
        position = torch.as_tensor([s.position for s in slots], device=self.device)

        if self.residual:
            a_final, correction = self.agent.act(cond, a_base, position, self.deterministic)
        else:
            a_final, correction = a_base, torch.zeros_like(a_base)

        goals = a_final.cpu().numpy()
        results = self.workers.step({i: goals[row] for row, i in enumerate(indices)})
        delta_mm = 1000.0 * correction[:, :3].abs().cpu().numpy()
        correction_mm = delta_mm.mean(axis=1)
        self.env_steps += len(indices)
        finished = []
        ended = []
        pending = []

        for row, index in enumerate(indices):
            slot, result = slots[row], results[index]
            slot.length += 1
            slot.correction_mm += float(correction_mm[row])
            slot.observe(delta_mm[row], result)

            if result["terminated"] or result["truncated"]:
                ended.append(index)
                finished.append(self._episode_record(slot, result))

            if not result["terminated"]:
                pending.append(row)

        next_rows = self._next_features(slots, results, indices, pending)
        self._store(slots, results, indices, goals, next_rows)

        for row, index in enumerate(indices):
            if index in ended:
                continue

            self._advance(slots[row], results[index], next_rows[row])
            self._trace(index, slots[row])

        self._begin_episodes(ended)
        return finished

    def _next_features(
        self,
        slots: list[Slot],
        results: dict[int, dict[str, Any]],
        indices: list[int],
        pending: list[int],
    ) -> dict[int, dict[str, Any]]:
        """Features and base chunk for the next step of every slot whose episode did not terminate.

        A terminal transition never reads its next features (the critic target drops them), so
        those rows are not computed. A truncated episode needs them: the critic bootstraps.

        Args:
            slots: Slot states of the stepped slots, in `indices` order.
            results: Worker results by slot index.
            indices: Slot indices that stepped.
            pending: Rows (into `indices`) whose episode did not terminate.
        """
        observations = [results[indices[row]]["observation"] for row in pending]
        frames = self.base.encode_frames(observations) if pending else []
        queries, query_rows = [], []
        out: dict[int, dict[str, Any]] = {}

        for k, row in enumerate(pending):
            slot = slots[row]
            next_position = (slot.position + 1) % self.base.chunk_length
            out[row] = {
                "frame": frames[k],
                "cond": torch.cat([slot.frame, frames[k]]).half(),
                "position": next_position,
                "chunk": slot.chunk,
                "n_queries": slot.n_queries,
            }

            if next_position == 0:
                queries.append((slot.observation, observations[k], slot.seed, slot.n_queries))
                query_rows.append(row)

        chunks = self.base.query_chunks(queries)

        for k, row in enumerate(query_rows):
            out[row]["chunk"] = chunks[k]
            out[row]["n_queries"] += 1

        return out

    def _store(
        self,
        slots: list[Slot],
        results: dict[int, dict[str, Any]],
        indices: list[int],
        goals: np.ndarray,
        next_rows: dict[int, dict[str, Any]],
    ) -> None:
        """Write this vector step's transitions to the buffer.

        Args:
            slots: Slot states before the step, in `indices` order.
            results: Worker results by slot index.
            indices: Slot indices that stepped.
            goals: (n, 4) final actions sent to the workers.
            next_rows: Output of `_next_features`, by row.
        """

        if self.buffer is None:
            return

        rows: dict[str, list[Any]] = {name: [] for name in self.buffer.data}

        for row, index in enumerate(indices):
            slot, result = slots[row], results[index]
            upcoming = next_rows.get(row)
            terminal = bool(result["terminated"])
            position = slot.position
            a_base = slot.chunk[position]
            rows["obs"].append(slot.observation["state"])
            rows["feat"].append(slot.cond)
            rows["a_base"].append(a_base)
            rows["chunk"].append(position)
            rows["action"].append(goals[row])
            rows["reward"].append(SUCCESS_REWARD if result["success"] else 0.0)
            rows["terminal"].append(float(terminal))
            rows["next_obs"].append(result["observation"]["state"])

            if terminal:
                rows["next_feat"].append(slot.cond)
                rows["next_a_base"].append(a_base)
                rows["next_chunk"].append(position)
                continue

            rows["next_feat"].append(upcoming["cond"])
            rows["next_a_base"].append(upcoming["chunk"][upcoming["position"]])
            rows["next_chunk"].append(upcoming["position"])

        self.buffer.add_batch(
            {
                name: torch.stack(values) if name in ("feat", "next_feat") else np.asarray(values)
                for name, values in rows.items()
            }
        )

    def _advance(self, slot: Slot, result: dict[str, Any], upcoming: dict[str, Any]) -> None:
        """Move a running slot to its next step.

        Args:
            slot: Slot to update in place.
            result: Worker result of the step just taken.
            upcoming: The slot's entry of `_next_features`.
        """
        slot.observation = result["observation"]
        slot.frame = upcoming["frame"]
        slot.cond = upcoming["cond"]
        slot.chunk = upcoming["chunk"]
        slot.position = upcoming["position"]
        slot.n_queries = upcoming["n_queries"]

    def _episode_record(self, slot: Slot, result: dict[str, Any]) -> dict[str, Any]:
        """Summary of a finished episode, with the fields `rollout_imitation_episode` returns.

        Args:
            slot: The finished slot.
            result: Worker result of its last step (carries success_mm and the env's metrics).

        Returns:
            seed, success, success_10mm, success_mm (= success_at_mm), length (policy steps),
            episode_len (env steps), xy_err_mm, terminated, truncated, mean_correction_mm, the IL
            flags (grasped, carried, dropped, placed, left_flipped), tilt_deg, mean_action_change,
            start_type (flat / side), cause (see `termination_cause`), peak_lift_mm,
            abs_delta_mm_sum (3), stage_abs_mm_sum (3), stage_steps (3).
        """
        metrics = result.get("metrics", {})
        cause = termination_cause(
            result["success"], result["truncated"], bool(result.get("fell")), metrics,
            result.get("termination_cause", ""),
        )  # fmt: skip
        record = {
            "seed": slot.seed,
            "success": result["success"],
            "success_10mm": bool(result["success_mm"][10]),
            "success_mm": dict(result["success_mm"]),
            "success_at_mm": dict(result["success_mm"]),
            "length": slot.length,
            "episode_len": int(metrics.get("episode_len", slot.length)),
            "xy_err_mm": result["xy_err_mm"],
            "terminated": result["terminated"],
            "truncated": result["truncated"],
            "mean_correction_mm": slot.correction_mm / max(slot.length, 1),
            "tilt_deg": float(metrics.get("tilt_deg", 0.0)),
            "mean_action_change": float(metrics.get("mean_action_change", 0.0)),
            "start_type": "side" if metrics.get("edge_start") else "flat",
            "cause": cause,
            "peak_lift_mm": slot.peak_lift_mm,
            "abs_delta_mm_sum": slot.abs_delta_mm.tolist(),
            "stage_abs_mm_sum": slot.stage_abs_mm.tolist(),
            "stage_steps": slot.stage_steps.tolist(),
        }

        for name in ("grasped", "carried", "dropped", "placed", "left_flipped"):
            record[name] = bool(metrics.get(name, False))

        return record


def run_episodes(
    workers: ResidualEnvWorkers,
    base: FrozenBase,
    agent: ResidualSacAgent | None,
    seeds: list[int],
    residual: bool,
    deterministic: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
    progress_every: int = 10,
    rules: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate on fixed seeds; every seed runs once, whatever the worker count.

    Args:
        workers: Started residual env workers (their running episodes are dropped).
        base: The frozen base policy.
        agent: Residual agent; unused when `residual` is False.
        seeds: Episode seeds.
        residual: Add the correction (False is the base-only control).
        deterministic: tanh(mean) correction.
        on_progress: Called with (episodes done, total) each time `progress_every` more episodes
            finished, and once at the end; None is silent.
        progress_every: Episodes between progress calls.
        rules: Failure-rule fields for these episodes; None keeps the rules of the workers.

    Returns:
        One record per seed (see `ResidualCollector.step`), sorted by seed.
    """
    collector = ResidualCollector(
        workers, base, agent, None, iter(seeds), residual=residual, deterministic=deterministic,
        rules=rules,
    )  # fmt: skip
    collector.start()
    records: list[dict[str, Any]] = []

    reported = 0

    while collector.active():
        records.extend(collector.step())

        if on_progress is not None and len(records) - reported >= progress_every:
            reported = len(records)
            on_progress(reported, len(seeds))

    if on_progress is not None and reported != len(records):
        on_progress(len(records), len(seeds))

    return sorted(records, key=lambda record: record["seed"])
