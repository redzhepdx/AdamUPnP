"""What the IL policy sees: proprioception + camera images, never the nut or target pose.

Shared by the dataset export and by VLA inference, so training and deployment cannot disagree.
"""

from typing import Any

import numpy as np

from adamu_pnp.sim.env import STATE_DIM, STATE_LAYOUT

TASK_PROMPT = "pick up the hex nut and place it on the green target"
IMITATION_STATE_NAMES = [
    *[f"arm_q{i}" for i in range(7)],
    "ee_x",
    "ee_y",
    "ee_z",
    "jaw",
]
ACTION_NAMES = ["dx", "dy", "dz", "jaw"]
EPISODE_TYPES = {
    "normal": 0,
    "collector": 0,
    "recovery": 1,
    "handover": 2,
}  # "collector" = a clean collector episode, same id as "normal"


def imitation_state(state: np.ndarray) -> np.ndarray:
    """(11,) float32 IL state from the 31-d privileged state.

    Keeps arm joint angles, hand position and jaw travel. Drops joint velocities, the nut pose,
    the target xy and the previous action: the IL policy must find the nut and the target
    marker in the images.

    Args:
        state: Privileged state (31,) or a batch (T, 31); only the leading 18 entries are read.
    """
    parts = [
        state[..., STATE_LAYOUT["arm_qpos"]],
        state[..., STATE_LAYOUT["ee_pos"]],
        state[..., STATE_LAYOUT["jaw"]],
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def lerobot_features(
    cameras: list[str], image_size: int, privileged_dim: int = STATE_DIM, use_videos: bool = False
) -> dict[str, dict[str, Any]]:
    """LeRobotDataset feature spec: one image (or video) stream per camera, the IL state, the action, extras.

    The extra columns (`privileged_state`, `xy_err_mm`, `episode_type`, `agent_id`, `seed`) carry no
    `observation.` prefix on purpose: LeRobot turns every `observation.*` key into a policy input,
    and these must never be one. `agent_id` is the per-frame actor (0 collector, 1 recovery, 2
    scripted retreat); `episode_type` is per episode (0 normal, 1 recovery, 2 handover).

    Args:
        cameras: Camera names; stored as observation.images.<camera>.
        image_size: Square image side [px].
        privileged_dim: Length of the privileged state stored for analysis only.
        use_videos: False (default) stores each camera as lossless PNG images; True as lossy AV1 video.
    """
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(IMITATION_STATE_NAMES),),
            "names": IMITATION_STATE_NAMES,
        },
        "action": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
        "privileged_state": {"dtype": "float32", "shape": (privileged_dim,), "names": None},
        "xy_err_mm": {"dtype": "float32", "shape": (1,), "names": None},
        "episode_type": {"dtype": "int64", "shape": (1,), "names": None},
        "agent_id": {"dtype": "int64", "shape": (1,), "names": None},
        "seed": {"dtype": "int64", "shape": (1,), "names": None},
    }

    for camera in cameras:
        features[f"observation.images.{camera}"] = {
            "dtype": "video" if use_videos else "image",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channels"],
        }

    return features
