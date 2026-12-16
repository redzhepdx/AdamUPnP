"""Scene settings a dataset stores next to its task: randomization preset and camera key mapping.

`scene.json` (written by tools/build_libero_dataset.py) names the randomization preset the demos
were collected under and maps env camera names to the dataset's image keys (front -> image,
wrist -> wrist_image). Older datasets have no such file; they keep the config's preset and use the
env camera names as image keys.
"""

import json
from pathlib import Path
from typing import Any

from adamu_pnp.imitation.dataset import read_task

SCENE_FILE = "scene.json"
SCENE_KEY = "scene"  # entry of an eval task dict that carries the scene settings below
SCENE_FIELDS = ("randomization", "camera_to_dataset_key")


def read_scene(root: Path) -> dict[str, Any]:
    """The scene settings of a dataset; empty when it predates `scene.json`.

    Args:
        root: Dataset directory.
    """
    path = Path(root) / SCENE_FILE

    if not path.exists():
        return {}

    with open(path) as handle:
        stored = json.load(handle)

    return {k: stored[k] for k in SCENE_FIELDS if k in stored}


def read_eval_task(root: Path) -> dict[str, Any]:
    """`task.json` plus the dataset's scene settings under SCENE_KEY, as the eval workers take it.

    Args:
        root: Dataset directory.
    """
    task = read_task(root)
    scene = read_scene(root)
    return {**task, SCENE_KEY: scene} if scene else task


def split_scene(task: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate the scene settings from the TaskConfig fields of an eval task dict.

    Args:
        task: Output of `read_eval_task` (or a plain stored task, or None).

    Returns:
        (task without SCENE_KEY, the scene settings; empty when there are none).
    """
    fields = dict(task or {})
    scene = fields.pop(SCENE_KEY, {})
    return fields, scene
