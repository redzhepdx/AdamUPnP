"""Overfit test of an IL policy on a few demonstrations: open-loop and closed-loop checks.

The policy is trained on N demos only. Two checks then run on those same demos:
  * open loop (teacher forced): every frame of the demo is fed to the policy through the same
    chunk wrapper the sim eval uses, and the action it returns is compared with the stored action;
  * closed loop: the policy drives the sim from each demo's start (the stored start snapshot, as
    the render step replays it) with the action noise off, and the hand path is compared with the
    demo's hand path.
A noise-free replay of the stored actions is the control: it shows what the demo itself reaches.
"""

import json
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from lerobot.datasets import LeRobotDataset

from adamu_pnp.data.collection import list_shards, read_shard
from adamu_pnp.data.render import SPLIT_MODES, load_usable_episodes
from adamu_pnp.imitation.action_space import is_absolute_goal, to_delta_action
from adamu_pnp.imitation.dataset import read_splits, read_task
from adamu_pnp.imitation.evaluation import save_video, success_at_tolerances
from adamu_pnp.imitation.relabel import GOALS_FILE, PREV_ACTION_START, REPLAY_TOLERANCE
from adamu_pnp.imitation.sim_eval import IMAGE_PREFIX, BatchedChunkPolicy, dataset_camera_spec
from adamu_pnp.imitation.sim_workers import EnvWorkers, eval_overrides, make_eval_env, noise_free
from adamu_pnp.paths import resolve_data_path
from adamu_pnp.sim.env import STATE_LAYOUT
from adamu_pnp.sim.task import TaskConfig

ACTION_DIMS = ("dx", "dy", "dz", "jaw")
ENV_RANDOMIZATION = "none"  # the render step builds its env with the default (all off) Randomization
EPISODE_TYPE_NAMES = {0: "normal", 1: "recovery", 2: "handover"}
SOURCE_MAP = "source_episodes.json"  # written by tools/build_libero_dataset.py: dataset episode -> raw episode
N_ERROR_STEPS = 10  # closed-loop steps whose action error against the label is reported


def raw_by_dataset_index(root: Path, raw_root: Path) -> dict[int, tuple[str, dict[str, Any]]]:
    """Map every dataset episode to its raw (mode, episode).

    A dataset with a `source_episodes.json` (a subset built from one raw mode, in shard order,
    without a success filter) is mapped through it and checked against the stored seed. Any other
    dataset is the full render of the successful raw episodes, matched by position.

    Args:
        root: LeRobotDataset root.
        raw_root: Raw demo collection (one subdirectory per mode).
    """
    source_path = root / SOURCE_MAP

    if not source_path.exists():
        raw, _ = load_usable_episodes(raw_root, SPLIT_MODES, require_success=True)
        positioned = [(mode, episode) for mode in SPLIT_MODES for episode in raw[mode]]
        return dict(enumerate(positioned))

    with open(source_path) as handle:
        source = json.load(handle)
    shards: dict[str, list[dict[str, Any]]] = {}
    mapped = {}

    for index, entry in source.items():
        # Datasets of tools/build_libero_dataset.py name their raw shard directory and position; a missing
        # `raw_dir` means the `normal` shard directory under the raw root.
        directory = entry.get("raw_dir", str(raw_root / "normal"))

        if directory not in shards:
            shards[directory] = [
                e for s in list_shards(resolve_data_path(directory)) for e in read_shard(s)[0]
            ]

        episode = shards[directory][entry.get("raw_index", entry.get("demos_v1_normal_index"))]
        assert int(episode["meta"]["seed"]) == int(entry["seed"]), f"episode {index}: source seed"
        mapped[int(index)] = (entry.get("type", "normal"), episode)

    return mapped


def with_limiter(task: dict[str, Any], limiter_on: bool) -> dict[str, Any]:
    """Copy of the stored task fields with the executed-action rate limiter kept or switched off.

    "Kept" means the stored setting: a dataset whose task.json has `eval_overrides` (executed-action
    labels) still runs limiter-off and noise-free in `make_eval_env`.

    Only the eval env's TaskConfig changes (`action_rate_limit` = 0 means no limit); the scripted
    retreat then ramps with `retreat_ramp`, as the env defines.

    Args:
        task: The dataset's task.json contents.
        limiter_on: False sets `action_rate_limit` to 0.
    """
    return dict(task) if limiter_on else {**task, "action_rate_limit": 0.0}


def success_within(task_tilt_deg: float, info: dict[str, Any], tolerance_mm: float) -> bool:
    """Placed, flat and within `tolerance_mm` of the target at the episode's end.

    Args:
        task_tilt_deg: Largest tilt that counts as flat [deg].
        info: Info of the episode's last step.
        tolerance_mm: xy tolerance [mm].
    """
    return bool(
        info["placed"] and info["xy_err_mm"] <= tolerance_mm and info["tilt_deg"] <= task_tilt_deg
    )


def load_demos(root: Path, raw_root: Path, n_demos: int) -> list[dict[str, Any]]:
    """The first `n_demos` train episodes: dataset frames plus the raw start snapshots.

    A raw episode is matched to its dataset episode (see `raw_by_dataset_index`) and checked
    against it: same seed, same states.

    Args:
        root: LeRobotDataset root.
        raw_root: Raw demo collection (one subdirectory per mode).
        n_demos: Number of leading `splits.json` train episodes.

    Returns:
        One dict per episode: index, mode, seed, images {camera: (T, H, W, 3) uint8}, state (T, 31),
        action (T, 4), start_snapshot, max_steps.
    """
    indices = read_splits(root)["train"][:n_demos]

    return load_demos_at(root, raw_by_dataset_index(root, raw_root), indices)


def load_demos_at(
    root: Path, raw_by_index: dict[int, tuple[str, dict[str, Any]]], indices: list[int]
) -> list[dict[str, Any]]:
    """Decode the dataset frames of the given train episodes and join them to their raw episodes.

    Args:
        root: LeRobotDataset root.
        raw_by_index: Output of `raw_by_dataset_index`.
        indices: Dataset episode indices to load, in the order returned.

    Returns:
        One dict per index, as in `load_demos`.
    """
    cameras, _ = dataset_camera_spec(root)
    dataset = LeRobotDataset("local/adamu_pnp", root=root, episodes=indices)
    frames: dict[int, list[dict[str, Any]]] = {index: [] for index in indices}

    for item in dataset:
        frames[int(item["episode_index"])].append(item)

    demos = []

    for index in indices:
        mode, episode = raw_by_index[index]
        items = frames[index]
        state = np.stack([i["privileged_state"].numpy() for i in items])
        assert np.array_equal(state, episode["state"]), f"episode {index}: states differ from raw"
        assert int(items[0]["seed"]) == int(episode["meta"]["seed"]), f"episode {index}: seed"
        images = {
            camera: np.stack(
                [
                    (i[f"{IMAGE_PREFIX}{camera}"].numpy() * 255).round().astype(np.uint8)
                    for i in items
                ]
            ).transpose(0, 2, 3, 1)
            for camera in cameras
        }
        demos.append(
            {
                "index": index, "mode": mode, "seed": int(episode["meta"]["seed"]),
                "images": images, "state": state,
                "action": np.stack([i["action"].numpy() for i in items]),
                "start_snapshot": episode["start_snapshot"],
                "max_steps": int(episode["meta"]["max_steps"]),
            }
        )  # fmt: skip

    return demos


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two vectors; nan when one is constant.

    Args:
        a: (N,) values.
        b: (N,) values.
    """

    if a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])


def action_agreement(predicted: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Per-dimension correlation and normalised MSE (MSE over the target's variance).

    Args:
        predicted: (N, 4) policy actions.
        target: (N, 4) dataset actions.
    """
    result = {}

    for dim, name in enumerate(ACTION_DIMS):
        result[f"corr_{name}"] = pearson(predicted[:, dim], target[:, dim])
        result[f"nmse_{name}"] = float(
            np.mean((predicted[:, dim] - target[:, dim]) ** 2) / max(target[:, dim].var(), 1e-12)
        )

    return result


def open_loop_check(
    policy: BatchedChunkPolicy, demos: list[dict[str, Any]], cameras: list[str]
) -> dict[str, Any]:  # fmt: skip
    """Teacher-forced run: each demo frame goes through the chunk wrapper, one slot per demo.

    The wrapper queries when a slot's queue is empty, exactly as in the sim eval, so with
    n_action_steps = k the action at frame t is element (t mod k) of the chunk asked at the last
    multiple of k.

    Args:
        policy: Loaded wrapper (its n_action_steps is the one under test).
        demos: Output of `load_demos`.
        cameras: Camera names.

    Returns:
        {"all": agreement over every frame, <mode>: agreement per mode, "predicted": list of (T, 4)}.
    """

    for slot, demo in enumerate(demos):
        policy.reset_slot(slot, demo["seed"])

    predicted = [np.zeros_like(d["action"]) for d in demos]

    for t in range(max(len(d["action"]) for d in demos)):
        observations = {}

        for slot, demo in enumerate(demos):
            if t < len(demo["action"]):
                observations[slot] = {"state": demo["state"][t]} | {
                    camera: demo["images"][camera][t] for camera in cameras
                }

        for slot, action in policy.act_batch(observations).items():
            predicted[slot][t] = action

    result: dict[str, Any] = {
        "all": action_agreement(
            np.concatenate(predicted), np.concatenate([d["action"] for d in demos])
        ),
        "predicted": predicted,
    }

    for mode in SPLIT_MODES:
        rows = [i for i, d in enumerate(demos) if d["mode"] == mode]

        if not rows:
            continue

        result[mode] = action_agreement(
            np.concatenate([predicted[i] for i in rows]),
            np.concatenate([demos[i]["action"] for i in rows]),
        )

    return result


def replay_control(demos: list[dict[str, Any]], task: dict[str, Any], cameras: list[str],
                   image_size: int, limiter_on: bool = True) -> list[dict[str, Any]]:  # fmt: skip
    """Run each demo's stored actions in the sim, once with its noise and once without.

    The stored actions are the commands before noise. The noisy run therefore reproduces the
    demo: it must match the stored states exactly (a check of the instrument) and it is the
    control for success. The noise-free run drops the noise the teacher corrected for, so it
    drifts off the target; it is kept as a separate, informational measurement.

    Args:
        demos: Output of `load_demos`.
        task: The dataset's task.json contents.
        cameras: Camera names.
        image_size: Square camera side [px].
        limiter_on: False replays with the rate limiter off. For labels that are the executed
            action the control is the noise-free replay with the limiter off.

    Returns:
        Per demo: exact (bool); success_2mm, xy_err_mm, tilt_deg and ended of the noisy replay;
        the same four with a "noise_free_" prefix for the noise-free replay.
    """
    env = make_eval_env(ENV_RANDOMIZATION, cameras, image_size, with_limiter(task, limiter_on))
    results = []

    try:
        for demo in demos:
            env.task.max_steps = demo["max_steps"]
            observation, _ = env.reset_to_snapshot(demo["start_snapshot"], fresh_budget=True)
            exact = True
            info = {}

            for t, action in enumerate(demo["action"]):
                exact &= bool(np.array_equal(observation["state"], demo["state"][t]))
                observation, _, terminated, truncated, info = env.step(action)

                if terminated or truncated:
                    break

            row = {"index": demo["index"], "mode": demo["mode"], "exact_with_noise": exact}
            row["success_2mm"] = bool(success_at_tolerances(env, info)[2]) if info else False
            row["xy_err_mm"] = float(info["xy_err_mm"])
            row["tilt_deg"] = float(info["tilt_deg"])
            row["ended"] = bool(terminated or truncated)
            observation, _ = env.reset_to_snapshot(noise_free(demo["start_snapshot"]), True)
            info = {}

            for action in demo["action"]:
                observation, _, terminated, truncated, info = env.step(action)

                if terminated or truncated:
                    break

            row["noise_free_success_2mm"] = (
                bool(success_at_tolerances(env, info)[2]) if info else False
            )
            row["noise_free_xy_err_mm"] = float(info["xy_err_mm"])
            row["noise_free_tilt_deg"] = float(info["tilt_deg"])

            for tolerance in (5, 10):
                row[f"noise_free_success_{tolerance}mm"] = success_within(
                    env.task.success_max_tilt_deg, info, tolerance
                )

            row["noise_free_ended"] = bool(terminated or truncated)
            results.append(row)
    finally:
        env.close()

    return results


def label_control(
    demos: list[dict[str, Any]], task: dict[str, Any], root: Path, exact_goals: bool,
    extra_steps: int = 60,
) -> list[dict[str, Any]]:  # fmt: skip
    """Replay the dataset's labels as the eval does: noise and limiter off, goals converted per step.

    For a delta dataset the labels go to the env as they are. For an absolute-goal dataset every
    label goes through `to_delta_action` with the hand measured at that step. The labels end where
    the demo's scripted retreat ended, so the run may need extra zero steps to finish.

    Args:
        demos: Output of `load_demos`.
        task: The dataset's task.json contents (its `eval_overrides` switch limiter and noise off).
        root: Dataset root (holds `goals_f64.npz` of an absolute-goal dataset).
        exact_goals: Absolute-goal dataset: use the float64 goals instead of the float32 column.
        extra_steps: Zero commands allowed after the labels while the episode runs on.

    Returns:
        Per demo: success_2mm_strict (the episode ended inside the labels), success_2mm,
        xy_err_mm, state_err (largest |state - stored state| over the first 27 entries up to the
        scripted retreat), exact (state_err <= REPLAY_TOLERANCE), n_exact_steps.
    """
    absolute = is_absolute_goal(task)
    goals64 = np.load(Path(root) / GOALS_FILE) if absolute and exact_goals else None
    env = make_eval_env(ENV_RANDOMIZATION, [], 256, task)
    results = []

    try:
        for demo in demos:
            labels = demo["action"].astype(np.float64)

            if goals64 is not None:
                labels[:, :3] = goals64[f"episode_{demo['index']}"]

            env.task.max_steps = demo["max_steps"]
            observation, _ = env.reset_to_snapshot(noise_free(demo["start_snapshot"]), True)
            state_err, retreat, ended, info, strict = 0.0, False, False, {}, False

            for t in range(len(labels) + extra_steps):
                if t < len(labels):
                    action = labels[t]
                else:
                    action = np.array([0.0, 0.0, 0.0, -1.0])

                    if absolute:
                        action[:3] = env.ee_pos()

                if absolute:
                    action = to_delta_action(action, env.ee_pos(), env.task.max_delta)

                if not retreat and t < len(demo["state"]):
                    error = np.abs(observation - demo["state"][t])[:PREV_ACTION_START].max()
                    state_err = max(state_err, float(error))

                observation, _, terminated, truncated, info = env.step(action)
                retreat |= bool(info["scripted"] or info["script_next"])
                ended = bool(terminated or truncated)

                if ended:
                    strict = t < len(labels)
                    break

            ok = ended and bool(success_at_tolerances(env, info)[2])
            results.append({
                "index": demo["index"], "success_2mm_strict": strict and ok, "success_2mm": ok,
                "xy_err_mm": float(info["xy_err_mm"]), "state_err": state_err,
                "exact": state_err <= REPLAY_TOLERANCE,
            })  # fmt: skip
    finally:
        env.close()

    return results


def closed_loop_check(
    policy: BatchedChunkPolicy, demos: list[dict[str, Any]], task: dict[str, Any],
    cameras: list[str], image_size: int, n_workers: int, noise_off: bool, limiter_on: bool = True,
    codec: bool = False,
) -> list[dict[str, Any]]:  # fmt: skip
    """Drive the sim from every demo's start with the policy; keep the hand path.

    Args:
        policy: Loaded wrapper (its n_action_steps is the one under test).
        demos: Output of `load_demos`.
        task: The dataset's task.json contents (limiter, retreat, max_steps of the env).
        cameras: Camera names.
        image_size: Square camera side [px].
        n_workers: Env processes; episodes queue over them.
        noise_off: True sets the action noise to zero; False keeps the demo's noise level and its
            stored generator state, so the noise draws are the ones the demo saw.
        limiter_on: False runs the env with the rate limiter off.
        codec: True sends the sim frames through the dataset's video codec (`codec_roundtrip`).

    Returns:
        Per demo: the episode metrics, "success_at_mm", "frames" (T, H, 2W, 3), "hand" (T+1, 3)
        and "actions" (T, 4), the policy action at every step.
    """
    workers = EnvWorkers(
        min(n_workers, len(demos)),
        ENV_RANDOMIZATION,
        cameras,
        image_size,
        with_limiter(task, limiter_on),
        codec,
    )
    pending = deque(range(len(demos)))
    running: dict[int, int] = {}
    observations: dict[int, Any] = {}
    hand: dict[int, list[np.ndarray]] = {}
    commanded: dict[int, list[np.ndarray]] = {}
    results: list[Any] = [None] * len(demos)
    ee = STATE_LAYOUT["ee_pos"]

    try:
        while pending or running:
            starts = {}

            for slot in range(len(workers)):
                if slot not in running and pending:
                    job = pending.popleft()
                    running[slot] = job
                    snapshot = demos[job]["start_snapshot"]
                    snapshot = noise_free(snapshot) if noise_off else snapshot
                    starts[slot] = (demos[job]["seed"], snapshot, True)

            for slot, observation in workers.reset(starts).items():
                job = running[slot]
                policy.reset_slot(slot, demos[job]["seed"])
                observations[slot] = observation
                hand[job] = [observation["state"][ee].copy()]
                commanded[job] = []

            actions = policy.act_batch({slot: observations[slot] for slot in running})

            for slot, action in actions.items():
                commanded[running[slot]].append(np.asarray(action, dtype=np.float32).copy())

            for slot, (observation, result) in workers.step(actions).items():
                observations[slot] = observation
                hand[running[slot]].append(observation["state"][ee].copy())

                if result is not None:
                    result["hand"] = np.stack(hand[running[slot]])
                    result["actions"] = np.stack(commanded[running[slot]])
                    results[running.pop(slot)] = result
    finally:
        workers.close()

    return results


def summarize_closed_loop(
    demos: list[dict[str, Any]], results: list[dict[str, Any]]
) -> dict[str, Any]:
    """Success at 2 mm, final xy error and tilt, per episode and per mode.

    Args:
        demos: Output of `load_demos`.
        results: Output of `closed_loop_check`.
    """
    tilt_limit = TaskConfig().success_max_tilt_deg
    episodes = [
        {
            "index": d["index"], "mode": d["mode"], "success_2mm": bool(r["success_at_mm"][2]),
            "success_5mm": success_within(tilt_limit, r, 5), "success_10mm": success_within(tilt_limit, r, 10),
            "xy_err_mm": float(r["xy_err_mm"]), "tilt_deg": float(r["tilt_deg"]),
            "episode_len": int(r["episode_len"]), "demo_len": len(d["action"]),
            "grasped": bool(r["grasped"]), "carried": bool(r["carried"]), "placed": bool(r["placed"]),
        }
        for d, r in zip(demos, results)
    ]  # fmt: skip
    summary: dict[str, Any] = {"episodes": episodes}

    for mode in (*SPLIT_MODES, "all"):
        rows = [e for e in episodes if mode in (e["mode"], "all")]

        if not rows:
            continue

        summary[mode] = {
            "n": len(rows),
            "success_2mm": float(np.mean([e["success_2mm"] for e in rows])),
            "success_5mm": float(np.mean([e["success_5mm"] for e in rows])),
            "success_10mm": float(np.mean([e["success_10mm"] for e in rows])),
            "grasped": float(np.mean([e["grasped"] for e in rows])),
            "carried": float(np.mean([e["carried"] for e in rows])),
            "mean_xy_err_mm": float(np.mean([e["xy_err_mm"] for e in rows])),
            "mean_tilt_deg": float(np.mean([e["tilt_deg"] for e in rows])),
        }

    return summary


def hand_deviation(
    demos: list[dict[str, Any]], results: list[dict[str, Any]]
) -> dict[str, np.ndarray]:
    """Hand distance to the demo's hand at each step, averaged over the episodes still running.

    Args:
        demos: Output of `load_demos`.
        results: Output of `closed_loop_check`.

    Returns:
        {"mean_mm": (T,), "n_alive": (T,)} where an episode counts at step t while both the
        rollout and the demo have a hand position at t.
    """
    ee = STATE_LAYOUT["ee_pos"]
    longest = max(len(d["state"]) for d in demos)
    total = np.zeros(longest)
    count = np.zeros(longest)

    for demo, result in zip(demos, results):
        length = min(len(demo["state"]), len(result["hand"]))
        distance = np.linalg.norm(result["hand"][:length] - demo["state"][:length, ee], axis=-1)
        total[:length] += distance * 1000.0
        count[:length] += 1

    return {"mean_mm": total / np.maximum(count, 1), "n_alive": count}


def action_error_by_step(demos: list[dict[str, Any]], results: list[dict[str, Any]],
                         n_steps: int = N_ERROR_STEPS) -> dict[str, list[float]]:  # fmt: skip
    """Mean |policy action - label| over the demos at each of the first closed-loop steps.

    Step 0 sees the demo's own first observation, so its error is the policy's error alone; later
    steps see the rollout's own (drifted) states.

    Args:
        demos: Output of `load_demos`.
        results: Output of `closed_loop_check`.
        n_steps: Number of leading steps.

    Returns:
        {"xyz": (n_steps,) mean abs error over xyz, "jaw": (n_steps,), "n": (n_steps,) demos counted}.
    """
    xyz, jaw, count = np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps)

    for demo, result in zip(demos, results):
        length = min(n_steps, len(demo["action"]), len(result["actions"]))
        error = np.abs(result["actions"][:length] - demo["action"][:length])
        xyz[:length] += error[:, :3].mean(axis=1)
        jaw[:length] += error[:, 3]
        count[:length] += 1

    safe = np.maximum(count, 1)
    return {"xyz": (xyz / safe).tolist(), "jaw": (jaw / safe).tolist(), "n": count.tolist()}


def delta_action_error_by_step(demos: list[dict[str, Any]], results: list[dict[str, Any]],
                               max_delta: float, n_steps: int = N_ERROR_STEPS) -> dict[str, list[float]]:  # fmt: skip
    """`action_error_by_step` in env-delta units for an absolute-goal dataset.

    The policy's goal is converted with the rollout's hand at that step and the label's goal with
    the demo's hand at that step, so a step whose hand has drifted compares two different moves.
    Step 0 starts from the same hand and is the policy's own error.

    Args:
        demos: Output of `load_demos` (actions are hand goals).
        results: Output of `closed_loop_check` (actions are hand goals, "hand" is the rollout's hand).
        max_delta: Hand travel per unit action [m].
        n_steps: Number of leading steps.

    Returns:
        {"xyz": (n_steps,) mean abs error over xyz, "n": (n_steps,) demos counted}.
    """
    ee = STATE_LAYOUT["ee_pos"]
    xyz, count = np.zeros(n_steps), np.zeros(n_steps)

    for demo, result in zip(demos, results):
        length = min(n_steps, len(demo["action"]), len(result["actions"]))
        predicted = np.clip(
            (result["actions"][:length, :3] - result["hand"][:length]) / max_delta, -1, 1
        )
        label = np.clip(
            (demo["action"][:length, :3] - demo["state"][:length, ee]) / max_delta, -1, 1
        )
        xyz[:length] += np.abs(predicted - label).mean(axis=1)
        count[:length] += 1

    return {"xyz": (xyz / np.maximum(count, 1)).tolist(), "n": count.tolist()}


def label_frames(frames: np.ndarray, text: str) -> np.ndarray:
    """Burn a text label into the top-left corner of every frame.

    Args:
        frames: (T, H, W, 3) uint8.
        text: Label.
    """
    labelled = frames.copy()

    for frame in labelled:
        cv2.putText(frame, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    return labelled


def side_by_side(
    demo_frames: np.ndarray, rollout_frames: np.ndarray, label: str, path: Path
) -> None:
    """Write the demo (left) and the rollout (right); the shorter one holds its last frame.

    Args:
        demo_frames: (T, H, W, 3) demo frames, cameras side by side.
        rollout_frames: (T', H, W, 3) rollout frames.
        label: Model name for the rollout label.
        path: Output mp4.
    """
    length = max(len(demo_frames), len(rollout_frames))
    padded = []

    for frames in (demo_frames, rollout_frames):
        pad = np.repeat(frames[-1:], length - len(frames), axis=0)
        padded.append(np.concatenate([frames, pad]))

    left, right = label_frames(padded[0], "demo"), label_frames(padded[1], label)
    save_video(np.concatenate([left, right], axis=2), path)


def run_checks(
    checkpoint: Path, demos: list[dict[str, Any]], root: Path, n_action_steps_list: list[int],
    n_workers: int, video_dir: Path, label: str, limiters: tuple[str, ...] = ("on",),
    noises: tuple[str, ...] = ("off", "demo"), control_limiter_on: bool = True,
    codec: bool = False, task_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Open-loop and closed-loop checks of one checkpoint for each n_action_steps.

    Args:
        checkpoint: `<run>/checkpoints/<step>/pretrained_model`.
        demos: Output of `load_demos`.
        root: LeRobotDataset root (camera spec and task.json).
        n_action_steps_list: Values to sweep; each gets a fresh policy.
        n_workers: Env processes of the closed loop.
        video_dir: Side-by-side videos of the first demo of each mode go here.
        label: Model name, for labels and file names.
        limiters: "on" and/or "off": rate-limiter settings of the closed-loop env.
        noises: "off" and/or "demo": action-noise settings of the closed loop.
        control_limiter_on: False runs the control replay with the limiter off.
        codec: True sends the closed-loop sim frames through the dataset's video codec.
        task_overrides: TaskConfig fields set on top of the dataset's task for the control and
            the closed loop (eval-only env variants such as goal_mode); None = the data's env.

    Returns:
        {"control": ..., "by_n": {k: {"open_loop", "closed": {key: {"summary", "deviation",
        "action_error", "videos"}}}}}; key is the noise ("off" | "demo"), suffixed "_limiter_off"
        when the limiter is off.
    """
    cameras, image_size = dataset_camera_spec(root)
    task = {**read_task(root), **(task_overrides or {})}
    absolute = is_absolute_goal(task)

    if eval_overrides(task):
        # Executed-action labels: the env runs limiter-off and noise-free, so the label replay is the control.
        control = {"label_f32": label_control(demos, task, root, False)}

        if absolute:
            control["label_f64"] = label_control(demos, task, root, True)
    else:
        control = replay_control(demos, task, cameras, image_size, control_limiter_on)

    output: dict[str, Any] = {"control": control, "by_n": {}}

    for k in n_action_steps_list:
        policy = BatchedChunkPolicy(checkpoint, cameras, n_action_steps=k)
        open_loop = open_loop_check(policy, demos, cameras)
        closed: dict[str, Any] = {}

        for limiter, noise in ((li, n) for li in limiters for n in noises):
            noise_off = noise == "off"
            key = noise if limiter == "on" else f"{noise}_limiter_off"
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(0)
                results = closed_loop_check(
                    policy, demos, task, cameras, image_size, n_workers, noise_off, limiter == "on", codec
                )  # fmt: skip
            videos = {}

            for mode in sorted({d["mode"] for d in demos}):
                row = next(i for i, d in enumerate(demos) if d["mode"] == mode)
                demo_frames = np.concatenate([demos[row]["images"][c] for c in cameras], axis=2)
                path = video_dir / f"{label}_n{k}_noise{key}_{mode}.mp4"
                title = f"{label} n_action_steps={k} noise={noise} limiter={limiter}"
                side_by_side(demo_frames, results[row]["frames"], title, path)
                videos[mode] = str(path)

            deviation = hand_deviation(demos, results)
            closed[key] = {
                "summary": summarize_closed_loop(demos, results),
                "deviation": {name: value.tolist() for name, value in deviation.items()},
                "action_error": action_error_by_step(demos, results),
                **(
                    {
                        "action_error_delta": delta_action_error_by_step(
                            demos, results, task["max_delta"]
                        )
                    }
                    if absolute
                    else {}
                ),
                "videos": videos,
            }

        output["by_n"][k] = {
            "open_loop": {key: value for key, value in open_loop.items() if key != "predicted"},
            "closed": closed,
        }
        del policy
        torch.cuda.empty_cache()

    return output
