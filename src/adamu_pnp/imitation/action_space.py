"""What a dataset's action column means, and how an absolute hand goal becomes an env action.

The env moves the hand to `clip(ee_pos_now + action[:3] * max_delta)`, so a recorded delta action is
only right for the exact hand position it was recorded at. An open-loop chunk replays it from a hand
that has drifted, and the error compounds. An absolute goal does not: `to_delta_action` re-anchors
each goal to the hand position measured at the step it executes, so drift cannot accumulate.
"""

from typing import Any

import numpy as np

from adamu_pnp.sim.task import ACTION_SPACE_KEY

DELTA = "delta"
ABSOLUTE_HAND_GOAL = "absolute_hand_goal"


def action_space_of(task: dict[str, Any] | None) -> str:
    """Action space named by a dataset's stored task; datasets that predate the key use deltas.

    Args:
        task: Contents of the dataset's task.json (`imitation.dataset.read_task`), or None.
    """
    return (task or {}).get(ACTION_SPACE_KEY, DELTA)


def is_absolute_goal(task: dict[str, Any] | None) -> bool:
    """True when the dataset's action[:3] is a world-frame hand goal.

    Args:
        task: Contents of the dataset's task.json, or None.
    """
    return action_space_of(task) == ABSOLUTE_HAND_GOAL


def to_delta_action(action: np.ndarray, ee_pos: np.ndarray, max_delta: float) -> np.ndarray:
    """Env action that moves the measured hand to the goal in `action[:3]`; the jaw passes through.

    A goal farther than one step can travel is clipped to the step limit, so the hand heads for it
    at full speed and the next step re-aims from where it got to.

    Args:
        action: (4,) policy output: world hand goal xyz [m] and the jaw command.
        ee_pos: (3,) hand position measured now [m].
        max_delta: Hand travel per unit action [m].

    Returns:
        (4,) float32 env action in [-1, 1].
    """
    converted = np.array(action, dtype=np.float64)
    converted[:3] = np.clip((converted[:3] - ee_pos) / max_delta, -1.0, 1.0)
    return converted.astype(np.float32)
