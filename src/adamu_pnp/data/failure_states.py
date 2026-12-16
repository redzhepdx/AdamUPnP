"""Failure-state buffer: stored env snapshots from just before a collector failure.

During a rollout a `SnapshotRing` keeps the last states. When a `FailureDetector` sees a failure
(or a near failure) it takes one or two snapshots from `min_back .. max_back` steps earlier, each
with the observations that preceded it, so a recovery agent can be restored there and warm-started.
"""

import pickle
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adamu_pnp.data.agents import Agent, load_agent, task_for_collection
from adamu_pnp.data.perturbations import (
    EpisodePerturber,
    PerturbationSettings,
    plan_perturbation,
)
from adamu_pnp.data.workers import ChunkPool
from adamu_pnp.sim.env import STATE_LAYOUT, AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.scene import TABLE_TOP_Z
from adamu_pnp.sim.task import TaskConfig

REACH_M = 0.45  # nut-to-hand distance beyond which a stored state is not "recoverable-looking"

FAILURE_TYPES = (
    "dropped",
    "nut_fell",
    "grasp_lost",
    "left_flipped",
    "xy_miss",
    "timeout",
    "pushed_off_target",
)
NEAR_FAILURE_TYPES = ("grasp_regained", "xy_rising")


@dataclass
class FailureSettings:
    """When a failure counts and which earlier states are stored."""

    min_back: int = 5  # earliest snapshot is this many steps before the event
    max_back: int = 20  # latest ... (inclusive)
    history_len: int = 20  # observations stored before each snapshot, for the GRU warm start
    per_event: int = 2  # snapshots sampled per event
    max_per_episode: int = 4  # entries kept from one episode
    regrasp_window: int = 30  # a lost grasp regained within this many steps is a near failure
    xy_rise_mm: float = 5.0  # xy error grew by this much over `xy_rise_window` held steps
    xy_rise_window: int = 10
    xy_rise_smooth: int = 3  # the rise compares the mean of this many samples at each window end
    xy_rise_min_lift: float = 0.01  # [m] the nut must stay this far above rest through the window
    # A grasp loss is only counted when pad contact stays lost for `loss_min_steps` steps (a
    # one-step contact flicker is not a loss), the nut moves `loss_min_move_mm` relative to the
    # hand, the nut was carried (>= `loss_min_lift` above rest) and it was not near the target
    # (a release there is the end of the task, not a loss). Legacy values: 1, 0.0, -1.0, False.
    loss_min_steps: int = 3
    loss_min_move_mm: float = 5.0
    loss_min_lift: float = 0.01  # [m]
    loss_skip_near_target: bool = True
    pushed_settle_steps: int = 20  # steps after a push ends before "pushed_off_target" is judged
    pushed_min_shift_mm: float = 5.0  # the push must leave the nut this much farther from target

    @property
    def ring_len(self) -> int:
        """Ring length that covers the deepest back-up plus its observation history."""
        return self.max_back + self.history_len + 1


@dataclass
class Candidate:
    """One stored state: the snapshot before step `step`, its observation and the lead-in."""

    snapshot: dict[str, Any]
    obs: np.ndarray  # (31,) observation at the snapshot
    obs_history: np.ndarray  # (<= history_len, 31) observations before it, oldest first
    step: int  # episode step of the snapshot
    steps_before: int  # event step - step


@dataclass
class FailureEvent:
    """A (near) failure with the candidates sampled for it."""

    failure_type: str
    near_failure: bool
    step: int  # step whose result revealed the event (the loss step for grasp events)
    candidates: list[Candidate] = field(default_factory=list)


class SnapshotRing:
    """The last `length` (step, snapshot, observation) triples of one episode."""

    def __init__(self, length: int) -> None:
        """Create an empty ring.

        Args:
            length: Entries kept; older ones drop out.
        """
        self.items: deque[tuple[int, dict[str, Any], np.ndarray]] = deque(maxlen=length)

    def clear(self) -> None:
        """Forget everything (episode start)."""
        self.items.clear()

    def push(self, step: int, snapshot: dict[str, Any], obs: np.ndarray) -> None:
        """Store the state before step `step`; steps must arrive consecutively.

        Args:
            step: Episode step about to be taken.
            snapshot: `env.get_snapshot()` at that moment.
            obs: (31,) observation at that moment.
        """
        self.items.append((step, snapshot, np.asarray(obs, dtype=np.float32).copy()))

    def get(self, step: int) -> tuple[dict[str, Any], np.ndarray] | None:
        """(snapshot, obs) stored for `step`, or None if it has left the ring (or never arrived).

        Args:
            step: Episode step to look up.
        """

        if not self.items:
            return None

        index = step - self.items[0][0]

        if not 0 <= index < len(self.items):
            return None

        return self.items[index][1], self.items[index][2]

    def history_before(self, step: int, length: int) -> np.ndarray:
        """(n, 31) observations of steps `step - length .. step - 1` that the ring still holds.

        Args:
            step: Episode step whose predecessors are wanted.
            length: Maximum number of observations.
        """
        rows = []

        for earlier in range(max(step - length, 0), step):
            stored = self.get(earlier)

            if stored is not None:
                rows.append(stored[1])

        if not rows:
            return np.zeros((0, 31), np.float32)

        return np.stack(rows)

    def sample_candidates(
        self,
        event_step: int,
        settings: FailureSettings,
        rng: np.random.Generator,
        count: int,
        min_step: int = 0,
    ) -> list[Candidate]:
        """Pick up to `count` distinct snapshots `min_back .. max_back` steps before the event.

        Args:
            event_step: Step of the event.
            settings: Back-up range and history length.
            rng: Source of the random back-up distances.
            count: Number of snapshots wanted; fewer come back when the ring is short.
            min_step: Earliest allowed snapshot step; a perturbed episode passes the step after
                its last perturbed step, so no stored state precedes (or sits inside) a push.
        """
        backs = [
            back
            for back in range(settings.min_back, settings.max_back + 1)
            if event_step - back >= min_step and self.get(event_step - back) is not None
        ]

        if not backs:
            return []

        chosen = rng.choice(backs, size=min(count, len(backs)), replace=False)
        candidates = []

        for back in sorted(int(b) for b in chosen):
            snapshot, obs = self.get(event_step - back)
            history = self.history_before(event_step - back, settings.history_len)
            candidates.append(Candidate(snapshot, obs, history, event_step - back, back))

        return candidates


@dataclass
class LossRun:
    """A stretch of lost pad contact that may still turn out to be a one-step flicker."""

    start: int  # first step without contact
    candidates: list[Candidate]
    drop_flagged: bool = False  # the env's `dropped` metric fired during the run
    max_move_mm: float = 0.0  # largest nut-to-hand offset change since the last held step
    confirmed: bool = False


class FailureDetector:
    """Turns per-step env flags into failure and near-failure events (see FAILURE_TYPES)."""

    def __init__(
        self,
        settings: FailureSettings,
        task: TaskConfig,
        rng: np.random.Generator,
        per_event: int | None = None,
    ) -> None:
        """Create the detector.

        Args:
            settings: Thresholds and back-up range.
            task: Task whose tilt and xy tolerances define the end-of-episode failures.
            rng: Draws the back-up distances.
            per_event: Candidates per event; defaults to `settings.per_event`.
        """
        self.settings = settings
        self.task = task
        self.rng = rng
        self.per_event = settings.per_event if per_event is None else per_event
        self.min_step = 0
        self.reset()

    def reset(self, min_step: int = 0) -> None:
        """Clear the per-episode memory.

        Args:
            min_step: Earliest step a stored snapshot may have (see `SnapshotRing.sample_candidates`).
        """
        self.min_step = min_step
        self.dropped_seen = False
        self.was_held = False
        self.loss_seen = False
        self.run: LossRun | None = None
        self.last_held_lift = 0.0
        self.last_held_rel: np.ndarray | None = None
        self.xy_history: deque[float] = deque(maxlen=self.settings.xy_rise_window + 1)
        self.rise_seen = False

    def _sample(self, ring: SnapshotRing, step: int) -> list[Candidate]:
        """Sample restore candidates from the ring at `step`.

        Args:
            ring: The episode's snapshot ring.
            step: Step the event happened at.
        """
        return ring.sample_candidates(step, self.settings, self.rng, self.per_event, self.min_step)

    def _event(self, ring: SnapshotRing, failure_type: str, near: bool, step: int) -> FailureEvent:
        """Build a failure event with its sampled candidates.

        Args:
            ring: The episode's snapshot ring.
            failure_type: Failure type name of the event.
            near: True for a near failure (recovered or not yet lost).
            step: Step the event happened at.
        """
        return FailureEvent(failure_type, near, step, self._sample(ring, step))

    def observe(
        self,
        step: int,
        ring: SnapshotRing,
        info: dict[str, Any],
        held: bool,
        terminated: bool,
        truncated: bool,
        nut_rel: np.ndarray | None = None,
    ) -> list[FailureEvent]:
        """Update with the result of step `step` and return the events it reveals.

        Args:
            step: Episode step just taken (its pre-state must already be in `ring`).
            ring: The episode's snapshot ring.
            info: The step's info dict (grasped, dropped, fell, placed, left_flipped, xy_err_mm,
                nut_lift ...).
            held: `env.pads_hold_nut()` after the step.
            terminated: The step ended the episode (success or nut fell).
            truncated: The step hit the time limit.
            nut_rel: (3,) nut position minus hand position [m]; None skips the nut-moved check.
        """
        events: list[FailureEvent] = []
        fell = bool(info["fell"])
        new_drop = bool(info["dropped"]) and not self.dropped_seen
        self.dropped_seen = self.dropped_seen or bool(info["dropped"])

        if fell:
            events.append(self._event(ring, "nut_fell", False, step))
            self.run = None
            self.loss_seen = True
        else:
            events.extend(self._grasp_events(step, ring, info, held, nut_rel, new_drop))

        self._xy_rise_events(step, ring, info, held, events)
        self.was_held = held

        if (terminated or truncated) and not info["placed"] and not fell:
            events.extend(self._episode_end_events(step, ring, info))

        return events

    def _loss_may_start(self, info: dict[str, Any]) -> bool:
        """A carried nut lost its pads away from the target (not a release, not a table touch).

        Args:
            info: The step's env info dict (grasped, xy_err_mm).
        """
        settings = self.settings

        if self.loss_seen or not self.was_held or not info["grasped"]:
            return False

        if self.last_held_lift < settings.loss_min_lift:
            return False

        near_target = info["xy_err_mm"] <= 1000.0 * self.task.carry_xy_radius
        return not (settings.loss_skip_near_target and near_target)

    def _grasp_events(
        self,
        step: int,
        ring: SnapshotRing,
        info: dict[str, Any],
        held: bool,
        nut_rel: np.ndarray | None,
        new_drop: bool,
    ) -> list[FailureEvent]:
        """First debounced grasp loss: resolve into a near failure (regained) or a failure.

        The env's `dropped` metric fires on a single lost-contact step and never clears, so a drop
        is only reported once the loss it came with has lasted `loss_min_steps`.

        Args:
            step: Episode step just taken.
            ring: The episode's snapshot ring.
            info: The step's env info dict.
            held: True while the pads hold the nut.
            nut_rel: (3,) nut position minus hand position [m]; None skips the nut-moved check.
            new_drop: True on the step the env's `dropped` flag first fires.
        """
        settings = self.settings
        events: list[FailureEvent] = []
        run = self.run

        if held:
            if run is not None and run.confirmed:
                events.append(FailureEvent("grasp_regained", True, run.start, run.candidates))

            self.run = None
            self.last_held_lift = float(info["nut_lift"])
            self.last_held_rel = None if nut_rel is None else np.asarray(nut_rel).copy()
            return events

        if run is None:
            if self._loss_may_start(info):
                self.run = LossRun(step, self._sample(ring, step))
                run = self.run
            else:
                return events

        if nut_rel is not None and self.last_held_rel is not None:
            move_mm = 1000.0 * float(np.linalg.norm(np.asarray(nut_rel) - self.last_held_rel))
            run.max_move_mm = max(run.max_move_mm, move_mm)

        if new_drop:
            run.drop_flagged = True

        if not run.confirmed and step - run.start + 1 >= settings.loss_min_steps:
            if run.max_move_mm >= settings.loss_min_move_mm or nut_rel is None:
                run.confirmed = True
                self.loss_seen = True

                if run.drop_flagged:
                    events.append(FailureEvent("dropped", False, run.start, run.candidates))
                    self.run = None
                    return events

        if run.confirmed and step - run.start >= settings.regrasp_window:
            events.append(FailureEvent("grasp_lost", False, run.start, run.candidates))
            self.run = None

        return events

    def _xy_rise_events(
        self,
        step: int,
        ring: SnapshotRing,
        info: dict[str, Any],
        held: bool,
        events: list[FailureEvent],
    ) -> None:
        """Near failure: while carrying, the nut-to-target error grows instead of shrinking.

        Args:
            step: Episode step just taken.
            ring: The episode's snapshot ring.
            info: The step's env info dict (grasped, nut_lift, xy_err_mm).
            held: True while the pads hold the nut.
            events: List the new events are appended to.
        """
        settings = self.settings
        carrying = held and info["grasped"] and info["nut_lift"] >= settings.xy_rise_min_lift

        if not carrying:
            self.xy_history.clear()
            return

        self.xy_history.append(float(info["xy_err_mm"]))
        full = len(self.xy_history) == self.xy_history.maxlen

        if full and not self.rise_seen:
            k = settings.xy_rise_smooth
            history = list(self.xy_history)

            if np.mean(history[-k:]) - np.mean(history[:k]) >= settings.xy_rise_mm:
                self.rise_seen = True
                events.append(self._event(ring, "xy_rising", True, step))

    def _episode_end_events(
        self, step: int, ring: SnapshotRing, info: dict[str, Any]
    ) -> list[FailureEvent]:
        """Time limit reached without success: flipped, wrong xy, or plain timeout.

        Args:
            step: Final episode step.
            ring: The episode's snapshot ring.
            info: The step's env info dict (left_flipped, xy_err_mm).
        """

        if info["left_flipped"]:
            failure_type = "left_flipped"
        elif info["grasped"] and info["xy_err_mm"] > 1000.0 * self.task.success_xy_tol:
            failure_type = "xy_miss"
        else:
            failure_type = "timeout"

        return [self._event(ring, failure_type, False, step)]


def recoverable_looking(env: AdamUPickPlaceEnv, obs: np.ndarray) -> bool:
    """Cheap plausibility label for a stored state: the nut can still be reached and re-picked.

    True when the nut is still on or above the table surface (not fallen), its xy lies inside the
    hand's workspace box and it is within `reach` of the hand. Uses the observation, which carries
    at most the 1 mm perception bias.

    Args:
        env: Env whose task holds the workspace box.
        obs: (31,) observation at the stored snapshot.
    """
    nut, ee = obs[STATE_LAYOUT["nut_pos"]], obs[STATE_LAYOUT["ee_pos"]]
    on_table = nut[2] >= TABLE_TOP_Z - 0.005
    in_box = bool(np.all(nut[:2] >= env._ee_low[:2]) and np.all(nut[:2] <= env._ee_high[:2]))
    return bool(on_table and in_box and np.linalg.norm(nut - ee) <= REACH_M)


def entry_from_candidate(
    event: FailureEvent,
    candidate: Candidate,
    env: AdamUPickPlaceEnv,
    seed: int,
    perturbation: dict[str, Any] | None = None,
    stochastic: bool = False,
) -> dict[str, Any]:
    """Flatten an event candidate into the stored entry dict.

    Args:
        event: The event the candidate belongs to.
        candidate: Snapshot, observation and lead-in.
        env: The env the episode ran in (for the episode parameters).
        seed: Reset seed of the episode.
        perturbation: The episode's perturbation record (None if unperturbed). Its `end` is always
            before `candidate.step`.
        stochastic: The collector sampled its actions in this episode.
    """
    return {
        "snapshot": candidate.snapshot,
        "obs": candidate.obs,
        "obs_history": candidate.obs_history,
        "failure_type": event.failure_type,
        "near_failure": event.near_failure,
        "steps_before": candidate.steps_before,
        "step": candidate.step,
        "event_step": event.step,
        "seed": int(seed),
        "params": dict(env.episode_params),
        "perturbation": perturbation,
        "stochastic": bool(stochastic),
        "recoverable": recoverable_looking(env, candidate.obs),
    }


def _pushed_off_target_event(
    perturber: EpisodePerturber,
    ring: SnapshotRing,
    info: dict[str, Any],
    step: int,
    detector: FailureDetector,
) -> FailureEvent | None:
    """A push that began with the nut near the target and left it farther away and not placed.

    Judged `pushed_settle_steps` after the push ends, so the nut has stopped moving.

    Args:
        perturber: The episode's perturber (holds the push window and the pre-push error).
        ring: The episode's snapshot ring.
        info: Info of the step just taken.
        step: Episode step just taken.
        detector: Supplies settings, rng and the minimum snapshot step.
    """
    record = perturber.record()
    settings = detector.settings

    if record is None or record["kind"] not in ("push_nut", "push_hand"):
        return None

    if step != record["end"] + settings.pushed_settle_steps or info["placed"]:
        return None

    near = perturber.nut_xy_err_at_start <= 1000.0 * detector.task.carry_xy_radius
    shifted = info["xy_err_mm"] - perturber.nut_xy_err_at_start >= settings.pushed_min_shift_mm

    if not (near and shifted):
        return None

    return detector._event(ring, "pushed_off_target", False, step)


def run_failure_episode(
    env: AdamUPickPlaceEnv,
    agent: Agent,
    seed: int,
    detector: FailureDetector,
    ring: SnapshotRing,
    perturbations: PerturbationSettings | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Roll one episode and collect the failure entries it produces.

    Args:
        env: State-only env.
        agent: Policy that drives the whole episode (its `deterministic` flag is restored).
        seed: Reset seed; also seeds the perturbation plan, so the buffer is reproducible.
        detector: Fresh or reusable detector (reset here).
        ring: Ring sized by `FailureSettings.ring_len` (cleared here).
        perturbations: Settings for the optional perturbation window (None = unperturbed). The
            window ends before every stored snapshot; `p_stochastic` makes some episodes sample
            the collector's actions.

    Returns:
        (entries, outcome) where outcome has `placed`, `episode_len`, `xy_err_mm`, `perturbation`
        (the window record or None), `stochastic` and `end_type`.
    """
    plan_rng = np.random.default_rng([int(seed), 1])
    p_stochastic = 0.0 if perturbations is None else perturbations.p_stochastic
    stochastic = bool(plan_rng.random() < p_stochastic)
    deterministic = getattr(agent, "deterministic", None)

    if stochastic and deterministic is not None:
        agent.deterministic = False
        torch.manual_seed(int(seed))

    plan = None if perturbations is None else plan_perturbation(plan_rng, perturbations)
    obs, reset_info = env.reset(seed=seed)
    perturber = EpisodePerturber(env, plan, perturbations or PerturbationSettings(), plan_rng)
    agent.start(None)
    detector.reset()
    ring.clear()
    entries: list[dict[str, Any]] = []
    info: dict[str, Any] = {"placed": False, "xy_err_mm": float("nan")}
    prev_info, held, step = reset_info, False, 0

    for step in range(env.task.max_steps):
        ring.push(step, env.get_snapshot(), obs)
        action = perturber.before_step(step, agent.act(obs), held, prev_info)
        obs, _, terminated, truncated, info = env.step(action)
        perturber.clear_force()
        held = env.pads_hold_nut()
        record = perturber.record()
        detector.min_step = 0 if record is None else record["end"] + 1
        nut_rel = env.nut_pos() - env.ee_pos()
        events = detector.observe(step, ring, info, held, terminated, truncated, nut_rel)
        pushed = _pushed_off_target_event(perturber, ring, info, step, detector)

        for event in events + ([pushed] if pushed is not None else []):
            for candidate in event.candidates:
                if candidate.step <= (record["end"] if record else -1):
                    continue

                entries.append(entry_from_candidate(event, candidate, env, seed, record, stochastic))

        prev_info = info

        if terminated or truncated:
            break

    if deterministic is not None:
        agent.deterministic = deterministic

    entries = entries[: detector.settings.max_per_episode]
    outcome = {
        "placed": bool(info["placed"]),
        "episode_len": step + 1,
        "xy_err_mm": float(info["xy_err_mm"]),
        "perturbation": perturber.record(),
        "stochastic": stochastic,
    }
    return entries, outcome


def collect_failure_chunk(chunk: tuple[Sequence[int], dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker: one env and one collector, one episode per seed.

    Args:
        chunk: (seeds, spec). `spec` holds the collector `checkpoint`, `randomization` and `task`
            override dicts, `settings` (FailureSettings fields), `deterministic` and optionally
            `perturbation` (PerturbationSettings fields; absent = no perturbations).

    Returns:
        One dict per episode: {"seed", "entries", "outcome"}.
    """
    seeds, spec = chunk
    settings = FailureSettings(**spec["settings"])
    perturbations = None

    if spec.get("perturbation") is not None:
        perturbations = PerturbationSettings(**spec["perturbation"])

    task = task_for_collection(spec["checkpoint"], spec["task"])
    env = AdamUPickPlaceEnv(task, Randomization(**spec["randomization"]))
    agent = load_agent(spec["checkpoint"], spec["deterministic"])
    results = []

    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        detector = FailureDetector(settings, task, rng)
        entries, outcome = run_failure_episode(
            env,
            agent,
            int(seed),
            detector,
            SnapshotRing(settings.ring_len),
            perturbations,
        )
        results.append({"seed": int(seed), "entries": entries, "outcome": outcome})

    env.close()
    return results


def split_by_seed(
    entries: list[dict[str, Any]], held_out_fraction: float, rng: np.random.Generator
) -> None:
    """Set `entry["split"]` to "train" or "held_out", holding out whole source episodes.

    Args:
        entries: Entries to label, modified in place.
        held_out_fraction: Share of distinct seeds held out (at least one seed when 2+ exist).
        rng: Shuffles the seeds.
    """
    seeds = sorted({entry["seed"] for entry in entries})
    rng.shuffle(seeds)
    n_held = int(round(held_out_fraction * len(seeds)))

    if len(seeds) > 1:
        n_held = max(n_held, 1)

    held = set(seeds[:n_held])

    for entry in entries:
        entry["split"] = "held_out" if entry["seed"] in held else "train"


def class_counts(entries: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Entry counts per failure type, overall and per split.

    Args:
        entries: Labelled entries (see `split_by_seed`).
    """
    counts: dict[str, dict[str, int]] = {"all": {}, "train": {}, "held_out": {}}

    for split in counts:
        selected = [e for e in entries if split == "all" or e["split"] == split]
        counts[split] = dict(Counter(e["failure_type"] for e in selected))

    return counts


def save_failure_buffer(
    path: str | Path, entries: list[dict[str, Any]], meta: dict[str, Any]
) -> None:
    """Write the buffer as one pickle.

    The `snapshots` key holds the train snapshots only, in the format `gru_envs.load_snapshot_buffer`
    reads, so the file can be used as a recovery training `snapshot_buffer.path` directly.

    Args:
        path: Destination .pkl; parent directories are created.
        entries: All entries, each with a `split` label.
        meta: Free-form description (settings, counts, collector checkpoint).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "snapshots": [e["snapshot"] for e in entries if e["split"] == "train"],
        "entries": entries,
        "train_indices": [i for i, e in enumerate(entries) if e["split"] == "train"],
        "held_out_indices": [i for i, e in enumerate(entries) if e["split"] == "held_out"],
        "meta": meta,
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def load_failure_entries(path: str | Path, split: str | None = None) -> list[dict[str, Any]]:
    """Read the entries back, optionally one split.

    Args:
        path: Pickle written by `save_failure_buffer`.
        split: "train", "held_out" or None for all.
    """
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    return [e for e in payload["entries"] if split is None or e["split"] == split]


def _accepts(
    entry: dict[str, Any],
    type_counts: Counter,
    near_cap: int | None,
    max_per_type: int | dict[str, int] | None,
) -> bool:
    """Whether the buffer still has room for this entry's type and for another near failure.

    Args:
        entry: Candidate buffer entry; `failure_type` and `near` are read.
        type_counts: Entries already kept per failure type.
        near_cap: Maximum near failures in the buffer; None means no cap.
        max_per_type: Cap per failure type, one int for all types, or None for no cap.
    """
    failure_type = entry["failure_type"]

    if isinstance(max_per_type, dict):
        cap = max_per_type.get(failure_type)
    else:
        cap = max_per_type

    if cap and type_counts[failure_type] >= cap:
        return False

    if near_cap is not None and entry["near_failure"]:
        near_total = sum(type_counts[t] for t in NEAR_FAILURE_TYPES)
        return near_total < near_cap

    return True


def collect_failure_states(
    spec: dict[str, Any],
    target_entries: int,
    max_episodes: int,
    first_seed: int,
    chunk_size: int,
    n_workers: int,
    max_per_type: int | dict[str, int] | None,
    held_out_fraction: float,
    split_seed: int,
    on_round: Any = None,
    max_near_fraction: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run rounds of episodes until enough entries exist or the episode budget is used.

    Args:
        spec: Worker spec, see `collect_failure_chunk`.
        target_entries: Stop after the round that reaches this many entries.
        max_episodes: Episode budget.
        first_seed: Seeds run first_seed, first_seed + 1, ...
        chunk_size: Episodes per worker call.
        n_workers: Worker processes (0 = inline).
        max_per_type: Cap on entries of one failure type: an int for all types, a dict per type
            (types missing from it are uncapped), or None.
        held_out_fraction: Share of source episodes held out.
        split_seed: Seed of the split shuffle.
        on_round: Optional callable(stats dict) called after every round, for logging.
        max_near_fraction: Cap on near-failure entries (all near types together) as a share of
            `target_entries`; None = no cap.

    Returns:
        (entries with split labels, stats: episodes, placed, counts, class counts, perturbation
        kinds with their episode and placed counts, recoverable count).
    """
    pool = ChunkPool(n_workers)
    entries: list[dict[str, Any]] = []
    type_counts: Counter = Counter()
    near_cap = None if max_near_fraction is None else int(max_near_fraction * target_entries)
    episodes = placed = 0
    kind_episodes: Counter = Counter()
    kind_placed: Counter = Counter()
    next_seed = first_seed

    try:
        while len(entries) < target_entries and episodes < max_episodes:
            n_chunks = max(n_workers, 1)
            budget = min(n_chunks * chunk_size, max_episodes - episodes)
            seeds = list(range(next_seed, next_seed + budget))
            next_seed += budget
            chunks = [(seeds[i::n_chunks], spec) for i in range(n_chunks) if seeds[i::n_chunks]]

            for results in pool.map(collect_failure_chunk, chunks):
                for result in results:
                    episodes += 1
                    outcome = result["outcome"]
                    placed += int(outcome["placed"])
                    perturbation = outcome.get("perturbation")
                    kind = "none" if perturbation is None else perturbation["kind"]
                    kind_episodes[kind] += 1
                    kind_placed[kind] += int(outcome["placed"])

                    for entry in result["entries"]:
                        if _accepts(entry, type_counts, near_cap, max_per_type):
                            type_counts[entry["failure_type"]] += 1
                            entries.append(entry)

            if on_round is not None:
                on_round({"episodes": episodes, "placed": placed, "entries": len(entries)})
    finally:
        pool.close()

    split_by_seed(entries, held_out_fraction, np.random.default_rng(split_seed))
    stats = {"episodes": episodes, "placed": placed, "entries": len(entries)}
    stats["class_counts"] = class_counts(entries)
    stats["perturbation_episodes"] = dict(kind_episodes)
    stats["perturbation_placed"] = dict(kind_placed)
    stats["recoverable"] = sum(int(e.get("recoverable", False)) for e in entries)
    return entries, stats
