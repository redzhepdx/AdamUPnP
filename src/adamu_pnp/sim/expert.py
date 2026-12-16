"""Scripted expert: a stateless state machine over the privileged state (baseline and sanity check).

The phase is inferred from the state every step, so it can label any state:
  PLACED    nut at the target on the table     -> open the jaw, retreat up
  CARRY     jaw closed on the nut              -> lift, move over the target, lower, release
  GRASP     pads at nut height and aligned     -> close the jaw
  DESCEND   aligned over the nut               -> go down with the jaw open
  APPROACH  anywhere else                      -> rise to hover height, move over the nut
"""

import numpy as np

from adamu_pnp.sim.env import STATE_LAYOUT
from adamu_pnp.sim.task import TaskConfig

HOVER = 0.10  # hover / carry clearance above the resting nut centre [m]
JAW_GRASP = 0.017  # jaw travel above which the pads touch the nut
JAW_NONE = 0.034  # jaw travel above which the jaw closed on nothing


def _move_towards(
    goal: np.ndarray, ee: np.ndarray, jaw_command: float, task: TaskConfig, gain: float
) -> np.ndarray:
    """P-controller action (4,) that drives the hand to `goal`, saturating at max_delta per step.

    Args:
        goal: (3,) desired hand position [m].
        ee: (3,) current hand position [m].
        jaw_command: -1 open, +1 closed.
        task: For max_delta.
        gain: Proportional gain; 6 reaches small goals in a few steps without overshoot.
    """
    velocity = np.clip(gain * (goal - ee) / task.max_delta * 0.1, -1, 1)
    return np.concatenate([velocity, [jaw_command]]).astype(np.float32)


def expert_action(
    state: np.ndarray, task: TaskConfig = TaskConfig(), gain: float = 6.0
) -> np.ndarray:
    """Scripted action (4,) for one 27-d state.

    Args:
        state: Privileged state vector, see STATE_LAYOUT.
        task: Task definition (rest height, max_delta).
        gain: Controller gain passed to `_move_towards`.
    """
    ee = state[STATE_LAYOUT["ee_pos"]]
    jaw = float(state[STATE_LAYOUT["jaw"]][0])
    nut = state[STATE_LAYOUT["nut_pos"]]
    target = state[STATE_LAYOUT["target_xy"]]
    rest_z = task.nut_rest_z
    carry_z = rest_z + HOVER
    hand_to_nut_xy = np.linalg.norm(ee[:2] - nut[:2])
    nut_to_target = np.linalg.norm(nut[:2] - target)
    nut_on_table = nut[2] < rest_z + 0.006
    grasped = (
        JAW_GRASP < jaw < JAW_NONE and np.linalg.norm(ee - nut) < 0.02 and hand_to_nut_xy < 0.015
    )

    if nut_on_table and nut_to_target < 0.012 and not grasped:  # PLACED
        if jaw < 0.008:
            return _move_towards(np.array([ee[0], ee[1], carry_z + 0.04]), ee, -1.0, task, gain)

        return _move_towards(ee, ee, -1.0, task, gain)

    if grasped:  # CARRY: steer the nut (not the hand) onto the target
        hand_xy = target + (ee[:2] - nut[:2])

        if nut_to_target < 0.006:
            if nut[2] <= rest_z + 0.004:
                return _move_towards(
                    np.array([ee[0], ee[1], rest_z]), ee, -1.0, task, gain
                )  # release

            return _move_towards(
                np.array([hand_xy[0], hand_xy[1], rest_z]), ee, 1.0, task, gain
            )  # lower

        if ee[2] < carry_z - 0.015 and nut_to_target > 0.03:
            return _move_towards(
                np.array([ee[0], ee[1], carry_z]), ee, 1.0, task, gain
            )  # lift first

        carry_height = carry_z if nut_to_target > 0.02 else ee[2]
        return _move_towards(np.array([hand_xy[0], hand_xy[1], carry_height]), ee, 1.0, task, gain)

    if hand_to_nut_xy < 0.006 and ee[2] <= rest_z + 0.004:  # GRASP
        return _move_towards(np.array([nut[0], nut[1], rest_z]), ee, 1.0, task, gain)

    if hand_to_nut_xy < 0.012 and jaw < 0.010:  # DESCEND
        return _move_towards(np.array([nut[0], nut[1], rest_z]), ee, -1.0, task, gain)

    if ee[2] < carry_z - 0.03 and hand_to_nut_xy > 0.03:  # APPROACH, low and far: rise first
        return _move_towards(np.array([ee[0], ee[1], carry_z]), ee, -1.0, task, gain)

    return _move_towards(np.array([nut[0], nut[1], carry_z]), ee, -1.0, task, gain)
