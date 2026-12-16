"""Perturbations injected into collector rollouts so that real failures occur.

One episode gets at most one perturbation window. The window ends before any stored snapshot
(see `SnapshotRing.sample_candidates(min_step=...)`), so a stored state never sits inside a push and
the recovery segment that starts there is replayed from the snapshot alone: nothing perturbed has to
be stored. Pushes act through `data.xfrc_applied`, which `env.get_snapshot()` captures
(mjSTATE_INTEGRATION), and they are cleared right after each step.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from adamu_pnp.sim.env import AdamUPickPlaceEnv

KINDS = ("push_nut", "push_hand", "noise_burst", "jaw_glitch")
TRIGGERS = ("carry", "near_target", "step")


@dataclass
class PerturbationSettings:
    """What gets injected, how often and how hard."""

    p_perturb: float = 0.9  # share of episodes that get a perturbation window
    p_stochastic: float = 0.15  # share of episodes where the collector samples its actions
    kind_weights: dict[str, float] = field(
        default_factory=lambda: {
            "push_nut": 0.3,
            "push_hand": 0.2,
            "noise_burst": 0.2,
            "jaw_glitch": 0.3,
        }
    )
    trigger_weights: dict[str, float] = field(
        default_factory=lambda: {"carry": 0.7, "near_target": 0.15, "step": 0.15}
    )
    max_wait_steps: int = 80  # a carry / near-target trigger that has not fired by now is dropped
    start_step_range: tuple[int, int] = (5, 60)  # "step" trigger: uniform start step
    delay_range: tuple[int, int] = (0, 8)  # steps between the trigger condition and the start
    duration_range: tuple[int, int] = (1, 2)  # control steps a push lasts
    nut_accel_range: tuple[float, float] = (15.0, 40.0)  # push on the nut as m/s^2 (F = m a)
    hand_force_range: tuple[float, float] = (2.0, 12.0)  # push on the hand [N]
    vertical_fraction: float = 0.3  # |F_z| / |F| bound for pushes
    noise_burst_std_range: tuple[float, float] = (0.8, 1.5)  # extra xyz action noise
    noise_burst_steps: tuple[int, int] = (4, 10)
    jaw_glitch_range: tuple[float, float] = (-1.0, -0.6)  # forced jaw command (-1 = open)
    jaw_glitch_steps: tuple[int, int] = (2, 6)


def _pick(rng: np.random.Generator, weights: dict[str, float]) -> str:
    """Draw one name with probability proportional to its weight.

    Args:
        rng: Generator that draws the choice.
        weights: Non-negative weight per name; need not sum to 1.
    """
    names = list(weights)
    probabilities = np.array([weights[n] for n in names], dtype=np.float64)
    return names[int(rng.choice(len(names), p=probabilities / probabilities.sum()))]


def _uniform_int(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    """Draw an integer uniformly from the inclusive range `bounds`.

    Args:
        rng: Generator that draws the integer.
        bounds: (low, high) inclusive.
    """
    return int(rng.integers(bounds[0], bounds[1] + 1))


def plan_perturbation(
    rng: np.random.Generator, settings: PerturbationSettings
) -> dict[str, Any] | None:
    """Draw one episode's perturbation plan, or None for an unperturbed episode.

    Args:
        rng: Per-episode generator (seeded from the episode seed, so a buffer is reproducible).
        settings: Probabilities and magnitudes.

    Returns:
        Plain dict (kind, trigger, delay, start step for the "step" trigger, duration, magnitudes).
    """

    if rng.random() >= settings.p_perturb:
        return None

    kind = _pick(rng, settings.kind_weights)
    trigger = _pick(rng, settings.trigger_weights)
    plan: dict[str, Any] = {
        "kind": kind,
        "trigger": trigger,
        "delay": _uniform_int(rng, settings.delay_range),
        "start_step": _uniform_int(rng, settings.start_step_range),
    }

    if kind in ("push_nut", "push_hand"):
        plan["duration"] = _uniform_int(rng, settings.duration_range)
        azimuth = rng.uniform(0.0, 2.0 * np.pi)
        vertical = rng.uniform(-settings.vertical_fraction, settings.vertical_fraction)
        direction = np.array([np.cos(azimuth), np.sin(azimuth), vertical])
        plan["direction"] = (direction / np.linalg.norm(direction)).tolist()
        low, high = settings.nut_accel_range if kind == "push_nut" else settings.hand_force_range
        plan["magnitude"] = float(rng.uniform(low, high))
    elif kind == "noise_burst":
        plan["duration"] = _uniform_int(rng, settings.noise_burst_steps)
        plan["magnitude"] = float(rng.uniform(*settings.noise_burst_std_range))
    else:
        plan["duration"] = _uniform_int(rng, settings.jaw_glitch_steps)
        plan["magnitude"] = float(rng.uniform(*settings.jaw_glitch_range))

    return plan


class EpisodePerturber:
    """Applies one planned perturbation to a running episode and remembers when it ended."""

    def __init__(
        self,
        env: AdamUPickPlaceEnv,
        plan: dict[str, Any] | None,
        settings: PerturbationSettings,
        rng: np.random.Generator,
    ) -> None:
        """Bind a plan to an env.

        Args:
            env: The episode's env; its `data.xfrc_applied` is written during pushes.
            plan: Output of `plan_perturbation` (None = never perturb).
            settings: Thresholds for the carry / near-target triggers and the wait limit.
            rng: Draws the action-noise burst samples.
        """
        self.env = env
        self.plan = plan
        self.settings = settings
        self.rng = rng
        self.start: int | None = None
        self.end: int | None = None  # last perturbed step
        self.armed_at: int | None = None
        self.nut_xy_err_at_start: float | None = None
        self.body = env.model.site_bodyid[env._ee_site]

        if plan is not None and plan["kind"] == "push_nut":
            self.body = env._nut_body

    @property
    def active_until(self) -> int | None:
        """Last perturbed step, or None while no window has run (or been scheduled)."""
        return self.end

    def _triggered(self, step: int, held: bool, info: dict[str, Any]) -> bool:
        """Whether the perturbation's trigger condition holds at this step.

        Args:
            step: Current episode step.
            held: True while the pads hold the nut.
            info: The step's env info dict (nut_lift, xy_err_mm).
        """
        plan = self.plan

        if plan["trigger"] == "step":
            return step >= plan["start_step"]

        carrying = held and info.get("nut_lift", 0.0) >= self.env.task.grasp_min_lift

        if plan["trigger"] == "near_target":
            carrying = carrying and info["xy_err_mm"] <= 1000.0 * self.env.task.carry_xy_radius

        if carrying and self.armed_at is None:
            self.armed_at = step

        return self.armed_at is not None and step >= self.armed_at + plan["delay"]

    def before_step(
        self, step: int, action: np.ndarray, held: bool, info: dict[str, Any]
    ) -> np.ndarray:
        """Return the (possibly altered) action for `step` and set any push force.

        Args:
            step: Episode step about to be taken.
            action: (4,) policy action.
            held: Pads hold the nut now.
            info: Info of the previous step (`nut_lift`, `xy_err_mm`); the reset info at step 0.
        """
        plan = self.plan
        env = self.env
        env.data.xfrc_applied[:] = 0.0

        if plan is None:
            return action

        if self.start is None:
            if step > self.settings.max_wait_steps and plan["trigger"] != "step":
                self.plan = None
                return action

            if not self._triggered(step, held, info):
                return action

            self.start = step
            self.nut_xy_err_at_start = float(info["xy_err_mm"])

        if step >= self.start + plan["duration"]:
            return action

        self.end = step
        action = np.array(action, dtype=np.float64)
        kind, magnitude = plan["kind"], plan["magnitude"]

        if kind in ("push_nut", "push_hand"):
            scale = env.model.body_mass[self.body] * magnitude if kind == "push_nut" else magnitude
            env.data.xfrc_applied[self.body, :3] = scale * np.asarray(plan["direction"])
        elif kind == "noise_burst":
            action[:3] = np.clip(action[:3] + self.rng.normal(0.0, magnitude, 3), -1.0, 1.0)
        else:
            action[3] = magnitude

        return action

    def clear_force(self) -> None:
        """Zero the applied forces; called after every step so a snapshot never holds a push."""
        self.env.data.xfrc_applied[:] = 0.0

    def record(self) -> dict[str, Any] | None:
        """What happened, for the per-episode log and the stored entries."""

        if self.plan is None or self.start is None:
            return None

        return {**self.plan, "start": int(self.start), "end": int(self.end)}
