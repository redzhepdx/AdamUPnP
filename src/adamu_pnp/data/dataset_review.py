"""Episodes, flags and split removal for the dataset reviewer (no window code).

The dataset is a LeRobot v3 dataset with the camera frames stored as PNG bytes in the data parquet.
Flagging only records episode numbers. Removing takes the flagged episodes out of `splits.json`, so
training no longer samples them while episode numbering and every per-episode file stay valid.
"""

import io
import json
import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

FPS = 20  # dataset frame rate [Hz]
CAMERAS = ("image", "wrist_image", "top")
SIGNALS = ["action_delta", "observation.state", "agent_id"]
FILTERS = {"all": None, "manual": "manual", "corrections": "review_policy", "flagged": "flagged"}


@dataclass
class Episode:
    """One episode's frames and signals.

    Args:
        index: Episode index in the dataset.
        frames: {camera: (T, H, W, 3) uint8}.
        action: (T, 4) executed dx, dy, dz, jaw.
        state: (T, 11) arm_q0..6, ee_x, ee_y, ee_z, jaw.
        agent_id: (T,) who acted at each step.
    """

    index: int
    frames: dict[str, np.ndarray]
    action: np.ndarray
    state: np.ndarray
    agent_id: np.ndarray


class ReviewDataset:
    """Reads the dataset's tables once and decodes episodes on demand, with a prefetch cache."""

    def __init__(self, root: Path, cache_size: int = 5) -> None:
        """Load the episode records, splits and per-step signals.

        Args:
            root: Dataset root (il_episodes.jsonl, splits.json, data/).
            cache_size: Decoded episodes kept in memory.
        """
        self.root = Path(root)

        with open(self.root / "il_episodes.jsonl") as handle:
            self.records = {}

            for line in handle:
                record = json.loads(line)
                self.records[record["episode_index"]] = record

        splits = json.loads((self.root / "splits.json").read_text())
        self.split_of = {i: name for name, indices in splits.items() for i in indices}
        self.files: dict[int, Path] = {}
        parts = []

        for path in sorted((self.root / "data").glob("*/*.parquet")):
            table = pd.read_parquet(path, columns=["episode_index", *SIGNALS])
            self.files.update({int(i): path for i in table["episode_index"].unique()})
            parts.append(table)

        self.rows = dict(tuple(pd.concat(parts).groupby("episode_index")))
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.cache: dict[int, Future] = {}
        self.cache_size = cache_size

    def decode(self, index: int) -> Episode:
        """Read and decode one episode.

        Args:
            index: Episode index.
        """
        keys = [f"observation.images.{camera}" for camera in CAMERAS]
        table = pq.read_table(
            self.files[index], columns=keys, filters=[("episode_index", "=", index)]
        )
        frames = {}

        for camera, key in zip(CAMERAS, keys):
            images = []

            for cell in table.column(key).to_pylist():
                images.append(np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB")))

            frames[camera] = np.stack(images)

        part = self.rows[index]
        return Episode(
            index=index,
            frames=frames,
            action=np.stack(part["action_delta"].to_numpy()),
            state=np.stack(part["observation.state"].to_numpy()),
            agent_id=np.array([int(np.ravel(value)[0]) for value in part["agent_id"]]),
        )

    def prefetch(self, index: int) -> None:
        """Start decoding an episode in the background.

        Args:
            index: Episode index.
        """

        if index not in self.cache:
            self.cache[index] = self.pool.submit(self.decode, index)

            while len(self.cache) > self.cache_size:
                self.cache.pop(next(iter(self.cache)))

    def get(self, index: int) -> Episode:
        """The decoded episode, waiting for it if needed.

        Args:
            index: Episode index.
        """
        self.prefetch(index)
        return self.cache[index].result()


def filter_indices(records: dict[int, dict], mode: str, flagged: set[int]) -> list[int]:
    """Episode indices that pass a filter, in dataset order.

    Args:
        records: {episode index: row of il_episodes.jsonl}.
        mode: A key of FILTERS.
        flagged: Flagged episode indices.
    """
    wanted = FILTERS[mode]

    if wanted is None:
        return sorted(records)

    if wanted == "flagged":
        return sorted(flagged & set(records))

    return sorted(i for i, record in records.items() if record["params"].get("source") == wanted)


def read_flags(path: Path) -> set[int]:
    """Read the flagged episode indices.

    Args:
        path: JSON list file; a missing file means none.
    """

    if not path.exists():
        return set()

    return set(json.loads(path.read_text()))


def write_flags(path: Path, flagged: set[int]) -> None:
    """Write the flagged episode indices.

    Args:
        path: JSON list file.
        flagged: Episode indices.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(flagged)))


def remove_from_splits(root: Path, flagged: set[int]) -> dict[str, int]:
    """Take episodes out of every split of `splits.json`.

    The file as it was before the first removal is kept as `splits.json.bak`.

    Args:
        root: Dataset root.
        flagged: Episode indices to remove.

    Returns:
        {split name: episodes removed from it}.
    """
    path = Path(root) / "splits.json"
    backup = path.with_name("splits.json.bak")

    if not backup.exists():
        shutil.copy(path, backup)

    splits = json.loads(path.read_text())
    removed = {}

    for name, indices in splits.items():
        splits[name] = [i for i in indices if i not in flagged]
        removed[name] = len(indices) - len(splits[name])

    path.write_text(json.dumps(splits))
    return removed
