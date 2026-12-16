"""One raw demo episode: normal, recovery takeover, or recovery-then-collector handover.

No rendering happens here. An episode is stored as the start snapshot plus the executed actions
(after the env's rate limiter, or the env's scripted retreat); `data.render` replays it with
cameras. `command` keeps what the policy output. Every array is aligned so that row t holds the
state the policy saw before action t, the action, and the status after the action.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from adamu_pnp.data.agents import Agent
from adamu_pnp.data.failure_states import Candidate, FailureDetector, FailureEvent, SnapshotRing
from adamu_pnp.rl.reachability import unreachable_reason
from adamu_pnp.sim.env import AdamUPickPlaceEnv

COLLECTOR_ID, RECOVERY_ID, SCRIPT_ID = 0, 1, 2  # SCRIPT_ID: a step of the env's scripted retreat
SUCCESS_XY_MM = 2.0
MODES = ("normal", "recovery", "handover")


@dataclass
class HandoffSettings:
    """When the recovery agent gives control back to the collector."""

    condition: str = "held_lifted"  # "held_lifted" | "fixed_steps"
    hold_steps: int = 5  # held_lifted: consecutive steps with the nut held and lifted
    min_lift: float = 0.02  # held_lifted: nut at least this far above rest [m]
    fixed_steps: int = 15  # fixed_steps: steps after takeover
    jump_threshold: float = (
        0.6  # L2 gap between the collector's first action and the last recovery action
    )


@dataclass
class TakeoverSettings:
    """What a recovery or handover episode takes over from."""

    events: tuple[str, ...] = (
        "dropped",
        "nut_fell",
        "grasp_lost",
        "left_flipped",
        "xy_miss",
        "timeout",
    )
    budget_steps: int = 300  # steps the episode may run from the restored state (the recovery agent's training budget)
    warm_start: bool = True  # False starts the recovery agent from a zero state instead


def jsonable(value: Any) -> Any:
    """Turn numpy scalars and arrays inside nested dicts into plain JSON types.

    Args:
        value: Any nesting of dict, list, numpy and python values.
    """

    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()

    return value


def count_rising_edges(flag: np.ndarray) -> int:
    """Number of False -> True transitions of a per-step flag (a True first step counts).

    Args:
        flag: (T,) boolean per step.
    """
    edges = np.diff(np.concatenate([[0], flag.astype(np.int8)]))
    return int((edges == 1).sum())


def static_reasons(episode: dict[str, Any], max_xy_mm: float) -> list[str]:
    """Why an episode fails the stored-array filter; empty when it passes.

    The filter keeps one close event (rising edge of the executed jaw command > 0), one grasp
    segment, at most one lift segment, no drop and a final nut xy error within the limit.

    Args:
        episode: Raw episode dict (action, flags, meta).
        max_xy_mm: Largest final nut xy error [mm] that still counts as placed.
    """
    reasons = []
    closes = count_rising_edges(episode["action"][:, 3] > 0)

    if closes != 1:
        reasons.append(f"close_events={closes}")

    grasps = count_rising_edges(episode["flags"][:, 0])

    if grasps != 1:
        reasons.append(f"grasp_segments={grasps}")

    lifts = count_rising_edges(episode["flags"][:, 1])

    if lifts > 1:
        reasons.append(f"lift_segments={lifts}")

    if episode["flags"][:, 2].any():
        reasons.append("dropped")

    if episode["meta"]["final_xy_err_mm"] > max_xy_mm:
        reasons.append(f"final_xy={episode['meta']['final_xy_err_mm']:.1f}mm")

    return reasons


def action_smoothness(
    actions: np.ndarray, prev_action: np.ndarray, xyz_only: bool = True
) -> tuple[float, float]:
    """Mean step-to-step action change and the largest single-axis change.

    The mean matches the env's `mean_action_change`: the L2 norm of a_t - a_{t-1}, with a_{-1}
    taken from the episode start. The maximum is over the xyz axes by default, because a jaw
    open/close command is a legitimate full-range jump.

    Args:
        actions: (T, 4) executed actions.
        prev_action: (4,) executed action before the first row (zeros at an episode start).
        xyz_only: Exclude the jaw axis from the maximum.

    Returns:
        (mean_action_rate, max_abs_delta).
    """
    steps = np.diff(np.vstack([prev_action[None], actions]), axis=0)
    rate = float(np.linalg.norm(steps, axis=1).mean()) if len(steps) else 0.0
    axes = steps[:, :3] if xyz_only else steps
    return rate, float(np.abs(axes).max()) if len(axes) else 0.0


class EpisodeRecorder:
    """Accumulates the per-step arrays of one episode."""

    def __init__(self, start_info: dict[str, Any]) -> None:
        """Start a recording.

        Args:
            start_info: Info of the reset (or snapshot restore), for the first xy error.
        """
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.commands: list[np.ndarray] = []
        self.applied: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.agent_ids: list[int] = []
        self.flags: list[list[bool]] = []
        self.xy_err: list[float] = [float(start_info["xy_err_mm"])]

    def add(self, obs: np.ndarray, action: np.ndarray, agent_id: int) -> None:
        """Record the state the policy saw and what it commanded.

        Args:
            obs: (31,) observation before the action.
            action: (4,) policy output; `after` replaces the stored action with the executed one.
            agent_id: COLLECTOR_ID or RECOVERY_ID; `after` turns it into SCRIPT_ID on a scripted step.
        """
        self.states.append(np.asarray(obs, np.float32))
        self.commands.append(np.asarray(action, np.float32))
        self.agent_ids.append(agent_id)

    def after(self, info: dict[str, Any], reward: float) -> None:
        """Record the result of the step just taken.

        Args:
            info: Step info.
            reward: Step reward.
        """
        self.actions.append(np.asarray(info["executed_action"], np.float32))

        if info["scripted"]:
            self.agent_ids[-1] = SCRIPT_ID

        self.applied.append(np.asarray(info["applied_action"], np.float32))
        self.rewards.append(float(reward))
        self.flags.append([bool(info[k]) for k in ("grasped", "carried", "dropped", "placed")])
        self.xy_err.append(float(info["xy_err_mm"]))

    def arrays(self) -> dict[str, np.ndarray]:
        """The stacked per-step arrays (the trailing post-terminal xy error is dropped)."""
        return {
            "state": np.stack(self.states),
            "action": np.stack(self.actions),
            "command": np.stack(self.commands),
            "applied_action": np.stack(self.applied),
            "reward": np.asarray(self.rewards, np.float32),
            "agent_id": np.asarray(self.agent_ids, np.int8),
            "flags": np.asarray(self.flags, bool),
            "xy_err_mm": np.asarray(self.xy_err[:-1], np.float32),
        }


def _finish_episode(
    env: AdamUPickPlaceEnv,
    recorder: EpisodeRecorder,
    start_snapshot: dict[str, Any],
    info: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the stored episode: arrays, start snapshot, final state and the meta dict.

    Args:
        env: The env the episode ran in.
        recorder: Recorder holding the episode's steps.
        start_snapshot: Snapshot the episode started from.
        info: Final step's env info dict.
        meta: Episode meta; the outcome fields are added to it.
    """
    arrays = recorder.arrays()
    prev_action = np.asarray(start_snapshot["prev_action"], np.float32)
    rate, max_delta = action_smoothness(arrays["action"], prev_action)
    max_jaw = action_smoothness(arrays["action"], prev_action, xyz_only=False)[1]
    flat = info["tilt_deg"] <= env.task.success_tilt_limit_deg
    meta.update(
        {
            "episode_params": dict(env.episode_params),
            "start_layout": jsonable(start_snapshot["start_layout"]),
            "length": len(arrays["action"]),
            "success": bool(info["placed"] and info["xy_err_mm"] <= SUCCESS_XY_MM and flat),
            "final_xy_err_mm": float(info["xy_err_mm"]),
            "final_tilt_deg": float(info["tilt_deg"]),
            "mean_action_rate": rate,
            "max_abs_delta_xyz": max_delta,
            "max_abs_delta_any": max_jaw,
            "max_steps": int(env.task.max_steps),
        }
    )
    return {
        **arrays,
        "start_snapshot": start_snapshot,
        "final_mj_state": env.get_snapshot()["mj_state"],
        "meta": meta,
    }


def run_normal_episode(env: AdamUPickPlaceEnv, collector: Agent, seed: int) -> dict[str, Any]:
    """The collector plays one whole episode from a fresh start.

    Args:
        env: State-only env.
        collector: Policy that acts every step.
        seed: Reset seed.
    """
    obs, info = env.reset(seed=seed)
    start_snapshot = env.get_snapshot()
    collector.start(None)
    recorder = EpisodeRecorder(info)

    for _ in range(env.task.max_steps):
        action = collector.act(obs)
        recorder.add(obs, action, COLLECTOR_ID)
        obs, reward, terminated, truncated, info = env.step(action)
        recorder.after(info, reward)

        if terminated or truncated:
            break

    meta = {
        "episode_type": "normal",
        "seed": int(seed),
        "failure_type": "none",
        "env_metrics": jsonable(info.get("episode_metrics", {})),
        "env_success": bool(
            info["placed"] and info["xy_err_mm"] <= 1000.0 * env.task.success_xy_tol
        ),
    }
    return _finish_episode(env, recorder, start_snapshot, info, meta)


def _first_takeover_event(
    events: list[FailureEvent], allowed: tuple[str, ...]
) -> FailureEvent | None:
    """First event of an allowed failure type that carries at least one stored state.

    Args:
        events: Events in the order they fired.
        allowed: Failure types that may trigger a takeover.
    """

    for event in events:
        if event.failure_type in allowed and event.candidates:
            return event

    return None


def find_takeover_state(
    env: AdamUPickPlaceEnv,
    collector: Agent,
    seed: int,
    detector: FailureDetector,
    ring: SnapshotRing,
    allowed: tuple[str, ...],
) -> tuple[FailureEvent | None, bool]:
    """Run the collector until its first allowed failure event, or the episode ends.

    Args:
        env: State-only env.
        collector: Policy that acts.
        seed: Reset seed.
        detector: Event detector (reset here).
        ring: Snapshot ring (cleared here).
        allowed: Failure types that trigger a takeover.

    Returns:
        (event or None, whether the collector placed the nut).
    """
    obs, _ = env.reset(seed=seed)
    collector.start(None)
    detector.reset()
    ring.clear()
    info: dict[str, Any] = {"placed": False}

    for step in range(env.task.max_steps):
        ring.push(step, env.get_snapshot(), obs)
        obs, _, terminated, truncated, info = env.step(collector.act(obs))
        events = detector.observe(
            step,
            ring,
            info,
            env.pads_hold_nut(),
            terminated,
            truncated,
            env.nut_pos() - env.ee_pos(),
        )
        event = _first_takeover_event(events, allowed)

        if event is not None:
            return event, False

        if terminated or truncated:
            break

    return None, bool(info["placed"])


def handoff_ready(
    settings: HandoffSettings, steps_since_takeover: int, held_lifted_count: int
) -> bool:
    """Whether the recovery agent has stabilised enough to give control back.

    Args:
        settings: Handoff condition.
        steps_since_takeover: Steps taken since the restored state.
        held_lifted_count: Consecutive recent steps with the nut held and lifted.
    """

    if settings.condition == "fixed_steps":
        return steps_since_takeover >= settings.fixed_steps

    return held_lifted_count >= settings.hold_steps


def action_jump(collector_action: np.ndarray, last_action: np.ndarray) -> float:
    """L2 gap between the collector's proposed action and the last executed action.

    Args:
        collector_action: (4,) action the collector would take now.
        last_action: (4,) executed action of the previous step (after the rate limiter).
    """
    return float(np.linalg.norm(np.asarray(collector_action) - np.asarray(last_action)))


def run_takeover_episode(
    env: AdamUPickPlaceEnv,
    collector: Agent,
    recovery: Agent,
    seed: int,
    mode: str,
    detector: FailureDetector,
    ring: SnapshotRing,
    takeover: TakeoverSettings,
    handoff: HandoffSettings,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Collector fails, the env backs up, the recovery agent finishes (or hands back).

    Args:
        env: State-only env.
        collector: Policy that runs first (and after a handback).
        recovery: Policy that takes over.
        seed: Reset seed of the collector's episode.
        mode: "recovery" (recovery finishes) or "handover" (control returns to the collector).
        detector: Event detector with one candidate per event.
        ring: Snapshot ring.
        takeover: Which failures trigger it and how long recovery has.
        handoff: Handback condition and jump limit (handover mode only).
        rng: Picks among an event's candidates.

    Returns:
        {"outcome": {...}} when no usable failure happened, else the stored episode dict plus
        `outcome`. `meta["handoff_jump"]` is the measured action jump (None if never tried).
    """
    event, collector_placed = find_takeover_state(
        env, collector, seed, detector, ring, takeover.events
    )
    outcome: dict[str, Any] = {"seed": int(seed), "takeover": event is not None}

    if event is None:
        outcome["collector_placed"] = collector_placed
        return {"outcome": outcome}

    playable = [c for c in event.candidates if unreachable_reason(env, c.snapshot) is None]

    if not playable:  # nut out of reach or off the table: no policy can finish it
        outcome.update(takeover=False, unreachable=True)
        return {"outcome": outcome}

    candidate = playable[int(rng.integers(len(playable)))]
    outcome["failure_type"] = event.failure_type
    original_max_steps = env.task.max_steps
    env.task.max_steps = takeover.budget_steps

    try:
        episode = _run_after_takeover(
            env,
            collector,
            recovery,
            seed,
            mode,
            event,
            candidate,
            takeover,
            handoff,
            detector.settings.history_len,
        )
    finally:
        env.task.max_steps = original_max_steps

    outcome["success"] = episode["meta"]["success"]
    outcome["episode_type"] = episode["meta"]["episode_type"]
    outcome["handoff_jump"] = episode["meta"]["handoff_jump"]
    episode["outcome"] = outcome
    return episode


def _run_after_takeover(
    env: AdamUPickPlaceEnv,
    collector: Agent,
    recovery: Agent,
    seed: int,
    mode: str,
    event: FailureEvent,
    candidate: Candidate,
    takeover: TakeoverSettings,
    handoff: HandoffSettings,
    history_len: int,
) -> dict[str, Any]:
    """Restore the candidate and play until the episode ends, with an optional handback.

    Args:
        env: The env to restore the candidate into.
        collector: Collector agent (used for the handback).
        recovery: Recovery agent that plays after the restore.
        seed: Episode seed, stored in the meta.
        mode: "recovery" or "handover".
        event: The failure event the candidate came from.
        candidate: Stored state to restore.
        takeover: Takeover settings (warm start, budget).
        handoff: Handback condition and jump limit.
        history_len: Past observations kept for warm-starting an agent.
    """
    obs, info = env.reset_to_snapshot(candidate.snapshot, fresh_budget=True)
    recovery.start(candidate.obs_history if takeover.warm_start else None)
    recent: deque[np.ndarray] = deque(candidate.obs_history, maxlen=history_len)
    recorder = EpisodeRecorder(info)
    last_action = np.asarray(candidate.snapshot["prev_action"], np.float32)
    handed = rejected = False
    handoff_step, handoff_jump, held_lifted = -1, None, 0
    first_step = candidate.step

    for step in range(first_step, first_step + env.task.max_steps):
        action, agent_id = None, RECOVERY_ID

        if (
            mode == "handover"
            and not handed
            and not rejected
            and handoff_ready(handoff, step - first_step, held_lifted)
        ):
            collector.start(np.stack(recent) if recent else None)
            proposed = collector.act(obs)
            handoff_jump = action_jump(proposed, last_action)

            if handoff_jump <= handoff.jump_threshold:
                handed, handoff_step = True, step - first_step
                action, agent_id = proposed, COLLECTOR_ID
            else:
                rejected = True
        elif handed:
            action, agent_id = collector.act(obs), COLLECTOR_ID

        if action is None:
            action = recovery.act(obs)

        recorder.add(obs, action, agent_id)
        recent.append(np.asarray(obs, np.float32))
        obs, reward, terminated, truncated, info = env.step(action)
        recorder.after(info, reward)
        last_action = np.asarray(info["executed_action"], np.float32)

        if mode == "handover":
            lifted = info["nut_lift"] >= handoff.min_lift
            held_lifted = held_lifted + 1 if (lifted and env.pads_hold_nut()) else 0

        if terminated or truncated:
            break

    tag = "none" if handed or mode == "recovery" else ("rejected" if rejected else "not_reached")
    meta = {
        "episode_type": "handover" if handed else "recovery",
        "seed": int(seed),
        "failure_type": event.failure_type,
        "near_failure": event.near_failure,
        "steps_before": candidate.steps_before,
        "takeover_step": candidate.step,
        "event_step": event.step,
        "handoff_step": handoff_step,
        "handoff_jump": handoff_jump,
        "handoff_tag": tag,
    }
    return _finish_episode(env, recorder, candidate.snapshot, info, meta)
