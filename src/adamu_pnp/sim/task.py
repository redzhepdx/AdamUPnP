"""Task definition: timing, action scale, reset distribution, success test and reward."""

from dataclasses import dataclass
from typing import Any

from adamu_pnp.sim.scene import NUT_HALF_H, TABLE_TOP_Z


@dataclass
class TaskConfig:
    """Everything that defines the task itself (not the physics randomization).

    Units are metres and seconds unless stated. Ranges are (low, high), sampled uniformly.
    """

    # --- timing ---
    ctrl_hz: float = 20.0  # policy rate; physics runs at 500 Hz -> 25 sub-steps per action
    max_steps: int = 300  # 15 s episode limit
    # --- action ---
    max_delta: float = 0.015  # end-effector displacement per step at |a| = 1 (30 cm/s)
    ee_low: tuple[float, float, float] = (0.25, -0.42, TABLE_TOP_Z + 0.006)  # workspace clip
    ee_high: tuple[float, float, float] = (0.58, 0.02, TABLE_TOP_Z + 0.25)
    # Rate limiter on the executed xyz action, per dim and step: a_t = a_{t-1} + clip(pi_t - a_{t-1},
    # -limit, +limit), a_{-1} = 0 at reset. The executed action (not the policy output) fills the
    # observation's prev-action slot, the smoothness metrics and info["executed_action"]. 0 = off.
    action_rate_limit: float = 0.25
    # Eval-only variants of the hand goal (defaults = the env data was collected and trained with).
    # goal_mode "measured": goal = measured hand + delta. "hold_last": goal = previous goal + delta
    # (the first goal starts from the measured hand), so IK droop does not accumulate.
    # ik_rot_weight: None keeps the IK's orientation weight in `step`; a number overrides it there
    # only (reset poses still use the default).
    goal_mode: str = "measured"
    ik_rot_weight: float | None = None
    # --- reset distribution ---
    nut_x: tuple[float, float] = (0.36, 0.48)  # 12 x 8 cm start box on the table
    nut_y: tuple[float, float] = (-0.34, -0.26)
    nut_yaw: tuple[float, float] = (0.0, 6.2831853)
    target_center: tuple[float, float] = (0.42, -0.10)
    target_jitter: float = 0.02  # target xy ~ centre + U(+-jitter)
    ee_start_center: tuple[float, float, float] = (0.42, -0.20, TABLE_TOP_Z + 0.16)
    ee_start_jitter: tuple[float, float, float] = (0.04, 0.04, 0.03)
    # Training-only curriculum: probability that an episode starts with the nut already gripped.
    p_start_held: float = 0.0
    # --- success ---
    # Placed = all of: nut centre within success_xy_tol of the target (true pose, not the biased
    # observation), height within success_z_tol of resting on the table, jaw open, nut at rest,
    # nut lifted >= success_min_lift at some point, and flat (tilt <= success_max_tilt_deg;
    # lying on either hex face counts, so an upside-down flat nut is flat).
    success_xy_tol: float = 0.002  # nut centre within 2 mm of the target centre
    success_z_tol: float = 0.005  # resting on the table
    success_jaw_open: float = 0.010  # jaw travel below this = released
    success_min_lift: float = 0.03  # nut lifted >= 3 cm at some point (a pick, not a slide)
    success_speed: float = 0.02  # nut at rest: linear speed below this [m/s]
    success_ang_speed: float = 0.5  # nut at rest: angular speed below this [rad/s]
    success_max_tilt_deg: float = 8.0  # 90 = any orientation
    # Opt-in: success needs no flat nut. Instead of the tilt limit and the flat rest height, the nut
    # must rest on the table in whatever pose it settled (lying on a hex face or standing on a side
    # face): its lowest point is within success_z_tol of the table. All other checks stay.
    success_any_resting_pose: bool = False
    # Success v2: the placed condition above must hold for `success_hold_steps` consecutive steps
    # and the hand must then have retreated (pinch point >= success_retreat_height above the nut
    # centre, jaw open). The episode ends when both are true. 0 = old rule: first placed instant.
    success_hold_steps: int = 10
    success_retreat_height: float = 0.03
    # Autoretreat (replaces v2 when on): on the first placed-now step the env stops taking policy
    # actions and runs a scripted retreat: jaw open and xyz ramped to 0 for retreat_open_steps, then
    # the hand rises at retreat_speed until the pinch point is success_retreat_height above the nut,
    # then xyz ramps to 0 for retreat_settle_steps. The nut must stay within success_xy_tol and flat
    # on every scripted step; success = placed now at the end. The episode ends after the retreat.
    # Script ramps use action_rate_limit (retreat_ramp when the limiter is off).
    autoretreat: bool = True
    retreat_open_steps: int = 3
    retreat_speed: float = 0.5  # z action while lifting (7.5 mm per step)
    retreat_settle_steps: int = 3
    # The hand lifts to success_retreat_height + retreat_margin before the settle starts, because it
    # sags 2-9 mm after the lift stops; the final gate stays at success_retreat_height.
    retreat_margin: float = 0.010
    retreat_max_steps: int = 40  # script length cap; reaching it without the full retreat fails
    retreat_ramp: float = 0.25
    # xy servo that keeps the open pads centred over the nut while the script runs: xy command =
    # gain * (nut - pinch) xy / max_delta, clipped to [-1, 1]. 0 = xy held at 0.
    retreat_centre_gain: float = 0.5
    # --- episode metrics ---
    grasp_min_lift: float = 0.01  # "grasped" needs the nut held between both pads >= 1 cm up
    carry_xy_radius: float = 0.02  # "carried" = held within this xy distance of the target
    drop_min_height: float = 0.01  # a lost grasp above table + this counts as a drop
    # --- reward ---
    reward: str = "sparse"  # "sparse" (1 on success) or "dense" (staged shaping) or "precise"
    action_penalty: float = 0.0  # dense only: weight on |a_xyz|^2, discourages saturated moves
    action_rate_penalty: float = (
        0.05  # all rewards: weight on |a_t - a_{t-1}|^2, discourages chatter
    )
    free_nut_speed_penalty: float = 0.0  # dense only: weight on nut speed [m/s] while not grasped
    # action_rate_penalty acts on the xyz part only. The jaw is penalised per sign change beyond
    # `jaw_free_switches` (open -> close -> open is the intended behaviour).
    jaw_switch_penalty: float = 0.0
    jaw_free_switches: int = 2
    # Success v2 shaping (precise and dense rewards): per-step reward ramping with the hold
    # counter, retreat progress while holding, penalty per mm the nut moves after release.
    hold_reward: float = 2.0
    retreat_reward: float = 4.0
    displacement_penalty: float = 1.0  # per mm, capped at 5 mm
    # Slope on the commanded z action while the nut rests at the target and the jaw is open: the
    # hand sits on the workspace floor, so lifting pays nothing until it has moved.
    lift_action_reward: float = 3.0
    # Opt-in shaping for episodes that start standing on a side face: potential-based reward
    # w * (tilt_prev - gamma * tilt) / 90 per step, i.e. gamma * phi(s') - phi(s) with
    # phi = -w * tilt_deg / 90. w is the reward for tipping the nut from 90 deg to flat. 0 = off.
    edge_tilt_shaping: float = 0.0
    edge_tilt_gamma: float = (
        0.99  # keep equal to ppo.gamma, or the shaping is no longer potential-based
    )

    # Edge rule (training only; eval always runs with edge_rule False). While the nut is still on its
    # edge (tilt > edge_lift_tilt_deg) lifting it more than edge_lift_height above the table pays
    # edge_lift_penalty and ends the episode (terminated). The first time a nut that stood on its edge
    # on the table lies flat (tilt <= success_max_tilt_deg) and at rest height, topple_bonus is paid.
    # The events are tracked and reported either way; the reward and the early end need edge_rule.
    edge_rule: bool = False
    edge_lift_tilt_deg: float = 45.0
    edge_lift_height: float = 0.01  # nut's lowest point above the table [m]
    edge_lift_penalty: float = -100.0
    topple_bonus: float = 100.0

    # Push-topple rule (opt-in; off = nothing below changes). While the nut stands on its edge (it
    # rested on the table above edge_lift_tilt_deg and has not yet lain flat) the gripper must stay
    # open: a step whose executed jaw action is above edge_close_cmd, or whose jaw travel exceeds
    # success_jaw_open, while tilt > edge_lift_tilt_deg counts as closed_on_edge. With
    # edge_push_rule it also pays edge_close_penalty and ends the episode, and the topple bonus is
    # paid (without needing edge_rule). topple_min_push > 0 makes a topple count only when the nut's
    # xy moved at least that far from its start by the step it lay flat (0 = any topple counts).
    # edge_push_shaping w adds a potential-based term gamma * phi(s') - phi(s) with
    # phi = w * min(push, topple_min_push) / topple_min_push over the edge phase, and the free-nut
    # speed penalty is skipped in that phase so pushing is not taxed. edge_tilt_shaping is separate.
    edge_push_rule: bool = False
    edge_close_cmd: float = 0.0
    edge_close_penalty: float = -100.0
    topple_min_push: float = 0.0
    edge_push_shaping: float = 0.0

    # Opt-in failure rules for residual RL (off = the env behaves exactly as without them). Both end
    # the episode as a failure (terminated, no success, no extra reward) and name the cause in
    # info["termination_cause"], which is only present while a rule is on.
    # fail_on_empty_grasp: the jaw is closed (jaw_travel >= empty_grasp_jaw_closed) while the nut is
    # not held between both pads (pads_hold_nut False). Once that has held for more than
    # empty_grasp_grace_steps consecutive policy steps the episode fails ("empty_grasp"); 0 = the
    # first step. Scripted retreat steps are not checked.
    fail_on_empty_grasp: bool = False
    empty_grasp_jaw_closed: float = 0.030  # jaw travel [m] from which the jaw counts as closed (closed on air 0.0325, on the nut 0.020)
    empty_grasp_grace_steps: int = 0
    # fail_on_wrong_drop: after the nut was lifted >= success_min_lift, the first policy step on which
    # it rests on the table (lowest point within wrong_drop_rest_tol of the table, or the nut touches
    # the table) with its centre farther than success_xy_tol from the target fails ("wrong_drop").
    # A nut set down inside success_xy_tol never trips it, so the place and the scripted retreat run.
    fail_on_wrong_drop: bool = False
    wrong_drop_rest_tol: float = 0.002  # nut lowest point above the table [m] that counts as resting

    # Marker disc at the target (visual only, no collision). Defaults = the original green disc.
    target_radius: float = 0.02
    target_rgba: tuple[float, float, float, float] = (0.1, 0.9, 0.2, 0.6)

    # Table top colour (visual only). Default = the scene's original wood.
    table_rgba: tuple[float, float, float, float] = (0.55, 0.40, 0.28, 1.0)

    # Opt-in: the near-target and placed reward terms (dense: transport proximity and the placed
    # block) pay only while the nut is flat (tilt <= success_max_tilt_deg, either hex face). Reach,
    # grasp and lift terms are never gated. The precise reward is already flat-gated, so this is a
    # no-op there; success needs flat unless success_any_resting_pose is on (which also makes this
    # flag a no-op for the dense reward).
    place_reward_requires_flat: bool = False
    # Opt-in (dense reward only): until the nut was lifted success_min_lift at some point (the gate
    # success uses), the placed block pays nothing and the lift term's desired height stays at the
    # carry height even over the target. Without it, carrying the nut a few mm up to the target and
    # holding it there closed earns the placed block (or a full lift term) every step although
    # success, which needs the lift, can never follow.
    place_reward_requires_lift: bool = False

    @property
    def success_needs_episode_end(self) -> bool:
        """Success is decided by how the episode ended (v2 or autoretreat), not by the final xy alone."""
        return self.autoretreat or self.success_hold_steps > 0

    @property
    def success_tilt_limit_deg(self) -> float:
        """Tilt limit that grades success: 90 (any pose) with success_any_resting_pose, else success_max_tilt_deg."""
        return 90.0 if self.success_any_resting_pose else self.success_max_tilt_deg

    @property
    def nut_rest_z(self) -> float:
        """Height of the nut centre when it lies flat on the table."""
        return TABLE_TOP_Z + NUT_HALF_H


# A stored task (a checkpoint's task_overrides, a demo shard's task dict) that lacks these keys was
# recorded before the rate limiter and the scripted retreat existed, so they were off.
LEGACY_FIELDS = {"action_rate_limit": 0.0, "autoretreat": False}
# Key of a dataset's task.json that names what its action column means; it is not a TaskConfig field.
ACTION_SPACE_KEY = "action_space"
# Key of a dataset's task.json with the eval-env settings its labels need, e.g. {"action_rate_limit": 0.0,
# "action_noise_std": 0.0} for labels that are the executed (applied) action. Not a TaskConfig field.
EVAL_OVERRIDES_KEY = "eval_overrides"


def task_from_stored(fields: dict[str, Any]) -> TaskConfig:
    """Rebuild a stored TaskConfig; keys it predates take their legacy (off) values.

    Args:
        fields: TaskConfig field values as stored (e.g. dataclasses.asdict of the training task);
            a dataset's `action_space` entry is ignored here (`imitation.action_space` reads it), and so is
            its `eval_overrides` entry (`imitation.sim_workers.make_eval_env` applies it).
    """
    fields = {k: v for k, v in fields.items() if k not in (ACTION_SPACE_KEY, EVAL_OVERRIDES_KEY)}
    return TaskConfig(**{**LEGACY_FIELDS, **fields})
