"""Replay raw demo episodes with cameras and write the LeRobot dataset plus nested splits.

A raw episode is a start snapshot and the commanded actions. Replaying them in a camera env must
reproduce the stored states and the final MuJoCo state exactly (the snapshot restores the action
noise generator too); a mismatch means the raw copy and the images would disagree, so it is an error.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from adamu_pnp.data.collection import list_shards, read_shard
from adamu_pnp.imitation.dataset import ImitationDatasetWriter, write_splits, write_task
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.task import task_from_stored

SPLIT_MODES = ("normal", "recovery", "handover")


def replay_episode(env: AdamUPickPlaceEnv, episode: dict[str, Any]) -> dict[str, np.ndarray]:
    """Replay one raw episode in a camera env and return the images.

    Args:
        env: Env built with the cameras and the collection's TaskConfig.
        episode: Raw episode dict (start_snapshot, action, state, final_mj_state, meta).

    Returns:
        {camera: (T, H, W, 3) uint8}: frame t is rendered before action t.

    Raises:
        AssertionError: If any replayed state, or the final MuJoCo state, differs from the stored one.
    """
    env.task.max_steps = int(episode["meta"]["max_steps"])
    obs, _ = env.reset_to_snapshot(episode["start_snapshot"], fresh_budget=True)
    frames: dict[str, list[np.ndarray]] = {camera: [] for camera in env.cameras}

    for t, action in enumerate(episode["action"]):
        assert np.array_equal(obs["state"], episode["state"][t]), f"state mismatch at step {t}"

        for camera in env.cameras:
            frames[camera].append(obs[camera])

        obs, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            assert t == len(episode["action"]) - 1, "replay ended before the stored actions did"

    assert np.array_equal(env.get_snapshot()["mj_state"], episode["final_mj_state"]), (
        "final MuJoCo state differs"
    )
    return {camera: np.stack(images) for camera, images in frames.items()}


def diverse_order(cells: Sequence[tuple], rng: np.random.Generator) -> list[int]:
    """Order indices so every prefix covers as many different cells as possible.

    Takes one episode from each cell (cells in random order), then a second from each, and so on.

    Args:
        cells: Cell key of each episode.
        rng: Shuffles episodes and cells.
    """
    by_cell: dict[tuple, list[int]] = {}

    for index in rng.permutation(len(cells)):
        by_cell.setdefault(tuple(cells[int(index)]), []).append(int(index))

    keys = list(by_cell)
    queues = [by_cell[keys[int(i)]] for i in rng.permutation(len(keys))]
    order: list[int] = []
    depth = 0

    while len(order) < len(cells):
        for queue in queues:
            if depth < len(queue):
                order.append(queue[depth])

        depth += 1

    return order


def interleave_modes(orders: dict[str, list[int]]) -> tuple[list[tuple[str, int]], int]:
    """Round-robin the per-mode orders so every prefix has near-equal mode counts.

    Every prefix of the balanced part holds each mode's count within 1 of the others (a prefix of
    10 is 4/3/3). When the shortest mode runs out, the others' remainders are appended and the
    balanced length says where the balance ends.

    Args:
        orders: {mode: dataset-local episode indices in priority order}.

    Returns:
        (list of (mode, index), balanced length).
    """
    queues = {mode: list(order) for mode, order in orders.items()}
    merged: list[tuple[str, int]] = []
    depth = 0
    shortest = min(len(order) for order in queues.values())

    while depth < shortest:
        for mode in queues:
            merged.append((mode, queues[mode][depth]))

        depth += 1

    balanced = len(merged)

    for mode in queues:
        merged.extend((mode, index) for index in queues[mode][shortest:])

    return merged, balanced


def split_episodes(
    metas: dict[str, list[dict[str, Any]]], val_per_mode: int, rng: np.random.Generator
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], int]:
    """Choose val episodes per mode, then order the rest into a balanced, cell-diverse train list.

    Args:
        metas: {mode: metas of the usable episodes of that mode, with `cell`}.
        val_per_mode: Random held-out episodes per mode.
        rng: Randomness for val choice and ordering.

    Returns:
        (train as (mode, index), val as (mode, index), balanced train prefix length).
    """
    train_orders: dict[str, list[int]] = {}
    val: list[tuple[str, int]] = []

    for mode, mode_metas in metas.items():
        permutation = [int(i) for i in rng.permutation(len(mode_metas))]
        held = sorted(permutation[:val_per_mode])
        val.extend((mode, i) for i in held)
        rest = permutation[val_per_mode:]
        order = diverse_order([tuple(mode_metas[i].get("cell") or ()) for i in rest], rng)
        train_orders[mode] = [rest[i] for i in order]

    train, balanced = interleave_modes(train_orders)
    return train, val, balanced


def directory_bytes(root: Path) -> int:
    """Total size of all files under a directory.

    Args:
        root: Directory to measure.
    """
    return sum(path.stat().st_size for path in Path(root).rglob("*") if path.is_file())


def load_usable_episodes(
    raw_root: Path, modes: Sequence[str], require_success: bool
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Read every accepted episode of each mode from `raw_root/<mode>/shard_*.npz`.

    Args:
        raw_root: Collection directory with one subdirectory per mode.
        modes: Modes to read.
        require_success: Drop episodes whose meta says they failed.

    Returns:
        ({mode: episodes}, task dict of the collection).
    """
    episodes: dict[str, list[dict[str, Any]]] = {}
    task: dict[str, Any] = {}

    for mode in modes:
        kept = []

        for shard in list_shards(raw_root / mode):
            shard_episodes, task = read_shard(shard)

            for episode in shard_episodes:
                meta = episode["meta"]

                if require_success and not meta["success"]:
                    continue

                kept.append(episode)

        episodes[mode] = kept

    return episodes, task


def build_dataset(
    raw_root: Path,
    out_root: Path,
    modes: Sequence[str],
    cameras: list[str],
    image_size: int,
    val_per_mode: int,
    seed: int,
    require_success: bool,
    n_videos: int,
    video_dir: Path,
) -> dict[str, Any]:
    """Replay every usable episode with cameras and write the dataset, splits and sidecar.

    Args:
        raw_root: Raw collection directory (one subdirectory per mode).
        out_root: LeRobot dataset root (overwritten).
        modes: Modes to include.
        cameras: Camera names, e.g. ["top", "wrist"].
        image_size: Square image side [px].
        val_per_mode: Held-out episodes per mode.
        seed: Seed of the split shuffle.
        require_success: Drop failed episodes (False only for smoke runs).
        n_videos: Example mp4 files written (top camera, first episodes of each mode).
        video_dir: Where the example videos go.

    Returns:
        Report: episodes per mode, frames, bytes, bytes per 100 episodes, train/val sizes, video paths.
    """
    episodes, task_fields = load_usable_episodes(raw_root, modes, require_success)
    task = task_from_stored(task_fields)
    env = AdamUPickPlaceEnv(task, cameras=cameras, image_size=image_size)
    writer = ImitationDatasetWriter(out_root, cameras, image_size, overwrite=True)
    dataset_index: dict[tuple[str, int], int] = {}
    videos: list[Path] = []
    frames = 0

    try:
        for mode in modes:
            for i, episode in enumerate(episodes[mode]):
                images = replay_episode(env, episode)
                meta = episode["meta"]
                dataset_index[(mode, i)] = writer.add_episode(
                    {
                        "images": images,
                        "state": episode["state"],
                        "action": episode["action"],
                        "xy_err_mm": episode["xy_err_mm"],
                        "episode_type": meta["episode_type"],
                        "agent_id": episode.get("agent_id"),
                        "seed": meta["seed"],
                        "params": {
                            "failure_type": meta["failure_type"],
                            "cell": meta.get("cell"),
                        },  # manual episodes have no cell
                        "success": meta["success"],
                    }
                )
                frames += len(episode["action"])

                if i < n_videos:
                    video_dir.mkdir(parents=True, exist_ok=True)
                    path = video_dir / f"{mode}_{i}.mp4"
                    imageio.mimsave(path, list(images[cameras[0]]), fps=20)
                    videos.append(path)
    finally:
        env.close()

    writer.finalize()
    write_task(out_root, task_fields)
    metas = {mode: [e["meta"] for e in episodes[mode]] for mode in modes}
    train, val, balanced = split_episodes(metas, val_per_mode, np.random.default_rng(seed))
    write_splits(
        out_root,
        [dataset_index[item] for item in train],
        [dataset_index[item] for item in val],
    )
    with open(Path(out_root) / "split_report.json", "w") as handle:
        json.dump(
            {"balanced_train_prefix": balanced, "n_train": len(train), "n_val": len(val)}, handle
        )
    total = sum(len(v) for v in episodes.values())
    size = directory_bytes(out_root)
    return {
        "episodes": {mode: len(episodes[mode]) for mode in modes},
        "frames": frames,
        "bytes": size,
        "bytes_per_100_episodes": size / max(total, 1) * 100,
        "n_train": len(train),
        "n_val": len(val),
        "balanced_train_prefix": balanced,
        "videos": [str(p) for p in videos],
    }
