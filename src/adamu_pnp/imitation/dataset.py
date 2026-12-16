"""One LeRobotDataset for all IL demos, plus split index lists instead of nested datasets.

Episodes are appended in memory-sized pieces (`ImitationDatasetWriter.add_episode`). Which episodes a
training run sees is decided later by `splits.json` in the dataset root: `{"train": [...], "val":
[...]}`, where `train` is ordered so that its first n entries are the n-demo split (the splits are
nested). LeRobot trains on a subset with `dataset.episodes=[...]`; `subset_stats` recomputes the
normalisation statistics for that subset, because LeRobot would otherwise reuse the full dataset's.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.compute_stats import aggregate_stats

from adamu_pnp.imitation.features import (
    EPISODE_TYPES,
    TASK_PROMPT,
    imitation_state,
    lerobot_features,
)
from adamu_pnp.sim.env import STATE_LAYOUT

SPLITS_FILE = "splits.json"
EPISODE_INFO_FILE = "il_episodes.jsonl"
TASK_FILE = "task.json"


def xy_err_mm_from_state(state: np.ndarray) -> np.ndarray:
    """(T,) nut-to-target xy distance [mm] read from the privileged state.

    Args:
        state: (T, 31) privileged states.
    """
    nut_xy = state[..., STATE_LAYOUT["nut_pos"]][..., :2]
    target_xy = state[..., STATE_LAYOUT["target_xy"]]
    return (1000.0 * np.linalg.norm(nut_xy - target_xy, axis=-1)).astype(np.float32)


class ImitationDatasetWriter:
    """Write episodes of (images, IL state, action, extras) as one LeRobotDataset v3 dataset."""

    def __init__(
        self,
        root: Path,
        cameras: list[str],
        image_size: int,
        fps: int = 20,
        repo_id: str = "local/adamu_pnp",
        overwrite: bool = False,
        use_videos: bool = False,
    ) -> None:
        """Create the empty dataset.

        Args:
            root: Dataset directory; must not exist unless `overwrite`.
            cameras: Camera names, stored as observation.images.<camera> mp4 streams.
            image_size: Square image side [px]; every episode must match it.
            fps: Control rate of the env [Hz].
            repo_id: LeRobot repo id; only a label for a local dataset.
            overwrite: Delete an existing `root` first.
            use_videos: False (default) writes lossless PNG files; True encodes lossy AV1 video,
                so by default a training frame equals the sim render.
        """
        self.root = Path(root)
        self.cameras = list(cameras)

        if overwrite and self.root.exists():
            shutil.rmtree(self.root)

        self.dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            features=lerobot_features(self.cameras, image_size, use_videos=use_videos),
            root=self.root,
            robot_type="adam_u_right_arm",
            use_videos=use_videos,
            image_writer_threads=0 if use_videos else 4 * len(self.cameras),
        )
        self.episode_info: list[dict[str, Any]] = []

    def add_episode(self, episode: dict[str, Any]) -> int:
        """Encode one in-memory episode and append it.

        Args:
            episode: Dict with "images" ({camera: (T, H, W, 3) uint8}), "state" (T, 31 privileged),
                "action" (T, 4) the command to imitate, "xy_err_mm" (T,) optional (derived from
                the state when absent), "episode_type" ("normal" | "recovery" | "handover"),
                "agent_id" (T,) optional per-frame actor (0 collector, 1 recovery, 2 script; zeros
                when absent), "seed" int, "params" dict of episode randomization draws, "success" bool optional,
                "task" prompt optional.

        Returns:
            The episode index inside the dataset.
        """
        state = np.asarray(episode["state"], dtype=np.float32)
        action = np.asarray(episode["action"], dtype=np.float32)
        length = len(action)
        xy_err = episode.get("xy_err_mm")
        xy_err = xy_err_mm_from_state(state) if xy_err is None else np.asarray(xy_err, np.float32)
        episode_type = EPISODE_TYPES[episode["episode_type"]]
        task = episode.get("task", TASK_PROMPT)
        imitation_states = imitation_state(state)
        agent_id = episode.get("agent_id")
        agent_id = np.zeros(length, np.int64) if agent_id is None else np.asarray(agent_id, np.int64)

        for t in range(length):
            frame = {
                "observation.state": imitation_states[t],
                "action": action[t],
                "privileged_state": state[t],
                "xy_err_mm": xy_err[t : t + 1],
                "episode_type": np.array([episode_type], dtype=np.int64),
                "agent_id": agent_id[t : t + 1],
                "seed": np.array([episode["seed"]], dtype=np.int64),
                "task": task,
            }

            for camera in self.cameras:
                frame[f"observation.images.{camera}"] = episode["images"][camera][t]

            self.dataset.add_frame(frame)

        self.dataset.save_episode()
        index = len(self.episode_info)
        self.episode_info.append(
            {
                "episode_index": index,
                "episode_type": episode["episode_type"],
                "seed": int(episode["seed"]),
                "success": bool(episode.get("success", False)),
                "length": length,
                "params": episode.get("params", {}),
            }
        )
        return index

    def finalize(self) -> None:
        """Flush the parquet and video writers and write the per-episode sidecar file."""
        self.dataset.finalize()
        with open(self.root / EPISODE_INFO_FILE, "w") as handle:
            for row in self.episode_info:
                handle.write(json.dumps(row) + "\n")


def write_task(root: Path, task: dict[str, Any]) -> None:
    """Store the TaskConfig fields the demos were collected with next to the dataset.

    Args:
        root: Dataset directory.
        task: TaskConfig field values (limiter, autoretreat, ...), as stored in the raw shards.
    """
    with open(Path(root) / TASK_FILE, "w") as handle:
        json.dump(task, handle)


def read_task(root: Path) -> dict[str, Any]:
    """TaskConfig fields of the demos; empty when the dataset predates `task.json`.

    An empty dict makes `task_from_stored` use the legacy (off) values, which is what such a
    dataset was collected with.

    Args:
        root: Dataset directory.
    """
    path = Path(root) / TASK_FILE

    if not path.exists():
        return {}

    with open(path) as handle:
        return json.load(handle)


def write_splits(root: Path, train: list[int], val: list[int]) -> None:
    """Write the split index lists next to the dataset.

    Args:
        root: Dataset directory.
        train: Episode indices in priority order; a run with n demos uses `train[:n]`.
        val: Held-out episode indices, the same for every n.
    """
    with open(Path(root) / SPLITS_FILE, "w") as handle:
        json.dump({"train": [int(i) for i in train], "val": [int(i) for i in val]}, handle)


def read_splits(root: Path) -> dict[str, list[int]]:
    """Read `splits.json` from a dataset root.

    Args:
        root: Dataset directory.
    """
    with open(Path(root) / SPLITS_FILE) as handle:
        return json.load(handle)


def subset_stats(root: Path, episodes: list[int]) -> dict[str, Any]:
    """State and action normalisation statistics aggregated over the chosen episodes only.

    LeRobot loads the full dataset's `stats.json` whatever `episodes=` says; the per-episode rows
    in `meta/episodes/*.parquet` let the subset's own statistics be rebuilt exactly (mean, std,
    min, max; quantiles become envelopes).

    Args:
        root: Dataset directory.
        episodes: Episode indices to aggregate.
    """
    rows = pd.concat(
        [pd.read_parquet(f) for f in sorted(Path(root).glob("meta/episodes/*/*.parquet"))]
    )
    rows = rows.set_index("episode_index").loc[episodes]
    stats = {}

    for feature in ("observation.state", "action"):
        columns = [c for c in rows.columns if c.startswith(f"stats/{feature}/")]
        per_episode = []

        for _, row in rows.iterrows():
            per_episode.append(
                {feature: {c.rsplit("/", 1)[1]: np.atleast_1d(np.asarray(row[c])) for c in columns}}
            )

        stats[feature] = aggregate_stats(per_episode)[feature]

    return stats
