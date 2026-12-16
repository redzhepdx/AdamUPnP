"""Build a LIBERO-keyed, lossless LeRobot v3 dataset with absolute hand-goal actions from raw manual shards.

python3 tools/build_libero_dataset.py --name manual \
    --source experiments/data/manual/batch_1 --source experiments/data/manual/batch_2

Each `--source` is a directory of `shard_*.npz`, optionally suffixed `@<randomization preset>`
(default `toppled_no_edge`). Sources of one preset form a scene and must carry the same task fields;
sources of different presets may differ in task (step budget, success tolerance, ...). Replays and
label checks run in the episode's own scene. `task.json` / `scene.json` at the dataset root are those
of `--eval-scene` (default: the first source's scene) and are what the in-training eval reads; every
scene is also stored under `scenes/<preset>/`, and every episode names its scene in
`il_episodes.jsonl` and `source_episodes.json`. The stages are:

1. Static filter on the stored arrays: exactly one close event (rising edge of action[3] > 0), one
   grasp segment, at most one lift segment, `dropped` never set, final nut xy error <= `--max-xy-mm`.
2. Camera replay of each survivor (`data.render.replay_episode`: seeded, every state and the final
   MuJoCo state must match bit for bit). An episode with no scripted-retreat step must also end with
   the jaw open and the nut at rest. Failing episodes are dropped with their deviation reported.
3. Labels: the absolute hand goal of every executed step (`imitation.relabel.applied_goals`), stored as
   `action` next to the executed delta `action_delta`. Replaying the labels as the sim eval does
   (goal -> `to_delta_action` -> env, limiter and noise off) is checked for every kept episode.
4. Dataset, `splits.json` (held-out episodes drawn with `--seed`), `task.json`, `scene.json`.

Review sources (`imitation.review_policy` episodes, merged by `tools/merge_review_batches.py`) mix policy and
human steps and may hold several grasps, so the stage-1 filter does not fit them. List them with
`--success-only-source <dir>`: they keep every episode whose meta says `success` and skip stage 1;
stages 2 and 3 still apply. `--eval-task-override key=<json>` changes fields of the task.json / scene.json
files that the eval reads (not of the replays): e.g. `success_any_resting_pose=true`, `success_xy_tol=0.01`.

Image keys follow LIBERO (`image` = front camera, `wrist_image`) plus `top`. `observation.state` is
the 11-d `imitation_state` the sim eval builds (7 arm joint angles, hand xyz, jaw travel). The previous
executed action is left out: a policy given it can copy it instead of reading the scene. The nut
pose and the target are never in the state.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.datasets import LeRobotDataset

from adamu_pnp.data.collection import list_shards, read_shard
from adamu_pnp.data.episodes import count_rising_edges, static_reasons
from adamu_pnp.data.manual import MANUAL_ID
from adamu_pnp.data.render import directory_bytes, replay_episode
from adamu_pnp.imitation.action_space import ABSOLUTE_HAND_GOAL, to_delta_action
from adamu_pnp.imitation.dataset import TASK_FILE, write_splits, write_task
from adamu_pnp.imitation.features import IMITATION_STATE_NAMES, imitation_state
from adamu_pnp.imitation.relabel import (
    GOALS_FILE,
    PREV_ACTION_START,
    REPLAY_TOLERANCE,
    applied_goals,
)
from adamu_pnp.imitation.sim_workers import affordable_workers, make_eval_env, noise_free
from adamu_pnp.paths import DATA, data_relative
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.task import ACTION_SPACE_KEY, EVAL_OVERRIDES_KEY, TaskConfig, task_from_stored

EVAL_OVERRIDES = {"action_rate_limit": 0.0, "action_noise_std": 0.0}
LANGUAGE_TASK = "pick up the nut and place it on the red target"
RANDOMIZATION = "toppled_no_edge"
CAMERA_TO_KEY = {"front": "image", "wrist": "wrist_image", "top": "top"}
ACTION_NAMES = ["goal_x", "goal_y", "goal_z", "jaw"]
DELTA_NAMES = ["dx", "dy", "dz", "jaw"]
IMAGE_SIZE = 256
RETREAT_AGENT = 2  # agent_id of the scripted retreat
EXTRA_STEPS = 60  # zero-goal steps a label replay may run after the labels end
STATE_COMPARE = slice(0, PREV_ACTION_START)  # state entries a replay must reproduce


@dataclass
class RawEpisode:
    """One raw episode and where it came from.

    Args:
        source: Raw shard directory.
        batch: Name of the source directory, or the batch tag of the episode's meta when it has one.
        shard: Shard file name.
        raw_index: Index among all episodes of the source directory, in shard order.
        data: Episode dict of `data.collection.read_shard`.
        scene: Randomization preset of the scene the episode was collected in.
    """

    source: Path
    batch: str
    shard: str
    raw_index: int
    data: dict[str, Any]
    scene: str


def parse_source(text: str) -> tuple[Path, str]:
    """Split `<dir>[@<randomization preset>]`.

    Args:
        text: Value of one `--source`.
    """
    path, _, scene = text.partition("@")
    return Path(path), scene or RANDOMIZATION


def load_sources(
    sources: list[tuple[Path, str]],
) -> tuple[list[RawEpisode], dict[str, dict[str, Any]]]:
    """Read every episode of every source directory.

    Args:
        sources: (directory holding `shard_*.npz`, scene preset) per source.

    Returns:
        (episodes in source and shard order, task fields per scene).

    Raises:
        ValueError: If two shards of one scene were collected with different task fields.
    """
    episodes: list[RawEpisode] = []
    scene_tasks: dict[str, dict[str, Any]] = {}

    for source, scene in sources:
        raw_index = 0

        for shard in list_shards(source):
            shard_episodes, shard_task = read_shard(shard)

            if scene in scene_tasks and shard_task != scene_tasks[scene]:
                raise ValueError(f"{shard}: task fields differ within scene {scene}")

            scene_tasks[scene] = shard_task

            for data in shard_episodes:
                batch = data["meta"].get(
                    "batch_tag", source.name
                )  # merged review folders tag their origin
                episodes.append(RawEpisode(source, batch, shard.name, raw_index, data, scene))
                raw_index += 1

    return episodes, scene_tasks


_WORKER: dict[str, AdamUPickPlaceEnv] = {}


def start_render_worker(
    scene_tasks: dict[str, dict[str, Any]], cameras: list[str], image_size: int
) -> None:
    """Pool initializer: build the worker's camera env of every scene once.

    Args:
        scene_tasks: Raw task fields of the demos per scene.
        cameras: Camera names to render.
        image_size: Square image side [px].
    """

    for scene, task_fields in scene_tasks.items():
        _WORKER[scene] = AdamUPickPlaceEnv(
            task_from_stored(task_fields), cameras=cameras, image_size=image_size
        )


def measure_replay_deviation(env: AdamUPickPlaceEnv, episode: dict[str, Any]) -> dict[str, float]:
    """Largest state and final-MuJoCo-state deviation of a replay, without asserting.

    Args:
        env: Camera env of the demos.
        episode: Raw episode dict.
    """
    env.task.max_steps = int(episode["meta"]["max_steps"])
    obs, _ = env.reset_to_snapshot(episode["start_snapshot"], fresh_budget=True)
    state_dev = 0.0

    for t, action in enumerate(episode["action"]):
        state_dev = max(state_dev, float(np.abs(obs["state"] - episode["state"][t]).max()))
        obs, *_ = env.step(action)

    final = env.get_snapshot()["mj_state"]
    return {
        "state_dev": state_dev,
        "mj_state_dev": float(np.abs(final - episode["final_mj_state"]).max()),
    }


def replay_with_cameras(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Pool task: replay one episode with cameras and measure its end state.

    Args:
        job: (scene preset, raw episode dict).

    Returns:
        {"ok", "error", "images" ({camera: (T, H, W, 3)}), "state_dev", "mj_state_dev",
        "xy_err_mm", "jaw_travel", "nut_speed", "nut_ang_speed", "nut_pos_dev" (largest
        |replayed - stored| of the final nut qpos)}.
    """
    scene, episode = job
    env = _WORKER[scene]
    result: dict[str, Any] = {"ok": True, "error": "", "images": None}

    try:
        result["images"] = replay_episode(env, episode)
        result["state_dev"], result["mj_state_dev"] = 0.0, 0.0
    except AssertionError as error:
        result.update(ok=False, error=str(error), **measure_replay_deviation(env, episode))

    nut = env._nut_qpos_idx
    stored_nut = episode["final_mj_state"].reshape(-1)[1 + nut : 1 + nut + 7]
    result.update(
        xy_err_mm=1000.0 * float(env.xy_err()),
        jaw_travel=env.jaw_travel(),
        nut_speed=env.nut_speed(),
        nut_ang_speed=env.nut_ang_speed(),
        nut_pos_dev=float(np.abs(env.data.qpos[nut : nut + 7] - stored_nut).max()),
    )
    return result


def resting_reasons(result: dict[str, Any], episode: dict[str, Any], task: TaskConfig) -> list[str]:
    """Why an episode with no scripted retreat does not end released and at rest.

    Args:
        result: Output of `replay_with_cameras`.
        episode: Raw episode dict (agent_id).
        task: The demos' TaskConfig (jaw, speed limits).
    """

    if (episode["agent_id"] == RETREAT_AGENT).any():
        return []

    reasons = []

    if result["jaw_travel"] > task.success_jaw_open:
        reasons.append(f"human_only_jaw_not_open={result['jaw_travel']:.4f}")

    if result["nut_speed"] > task.success_speed or result["nut_ang_speed"] > task.success_ang_speed:
        reasons.append("human_only_nut_moving")

    return reasons


def replay_labels(
    env: AdamUPickPlaceEnv, episode: dict[str, Any], goals: np.ndarray
) -> dict[str, float]:
    """Replay absolute-goal labels as the sim eval does and compare with the demo.

    Args:
        env: Eval env (`make_eval_env`: limiter and noise off, no cameras).
        episode: Raw episode dict (start_snapshot, state, applied_action, meta).
        goals: (T, 3) hand goals [m] to send; float64 for the exact check.

    Returns:
        state_err (largest |replay - stored state| over the first 27 entries until the scripted
        retreat), final_xy_diff_mm (|replayed - stored final xy error|) and ended_in_labels.
    """
    labels = np.concatenate([goals, episode["applied_action"][:, 3:4].astype(np.float64)], axis=1)
    env.task.max_steps = int(episode["meta"]["max_steps"])
    observation, _ = env.reset_to_snapshot(noise_free(episode["start_snapshot"]), True)
    state_err, retreat, ended_in_labels, ended = 0.0, False, False, False

    for t in range(len(labels) + EXTRA_STEPS):
        label = labels[t] if t < len(labels) else np.append(env.ee_pos(), -1.0)

        if not retreat and t < len(episode["state"]):
            error = np.abs(observation - episode["state"][t])[STATE_COMPARE].max()
            state_err = max(state_err, float(error))

        action = to_delta_action(label, env.ee_pos(), env.task.max_delta)
        observation, _, terminated, truncated, info = env.step(action)
        retreat |= bool(info["scripted"] or info["script_next"])
        ended = bool(terminated or truncated)

        if ended:
            ended_in_labels = t < len(labels)
            break

    return {
        "state_err": state_err,
        "final_xy_diff_mm": abs(1000.0 * float(env.xy_err()) - episode["meta"]["final_xy_err_mm"]),
        "ended_in_labels": float(ended_in_labels and ended),
    }


def check_label_replay(
    scene_tasks: dict[str, dict[str, Any]],
    scenes: list[str],
    episodes: list[dict[str, Any]],
    goals64: list[np.ndarray],
) -> dict[str, Any]:
    """Label replay of every kept episode, with float64 goals and with their float32 rounding.

    Args:
        scene_tasks: Each scene's task.json contents.
        scenes: Scene of each kept episode.
        episodes: Kept raw episode dicts.
        goals64: Per episode (T, 3) float64 goals.

    Returns:
        Per scene and precision: episodes checked, episodes with state_err <= REPLAY_TOLERANCE,
        worst state_err, worst final_xy_diff_mm, episodes that ended inside the labels.
    """
    report: dict[str, Any] = {}

    for scene, task in scene_tasks.items():
        env = make_eval_env("none", [], IMAGE_SIZE, task)
        members = [n for n, name in enumerate(scenes) if name == scene]
        report[scene] = {}

        try:
            for name, cast in (("float64", np.float64), ("float32", np.float32)):
                rows = [
                    replay_labels(env, episodes[n], goals64[n].astype(cast).astype(np.float64))
                    for n in members
                ]
                report[scene][name] = {
                    "n": len(rows),
                    "exact": sum(r["state_err"] <= REPLAY_TOLERANCE for r in rows),
                    "max_state_err": max((r["state_err"] for r in rows), default=0.0),
                    "max_final_xy_diff_mm": max((r["final_xy_diff_mm"] for r in rows), default=0.0),
                    "ended_in_labels": int(sum(r["ended_in_labels"] for r in rows)),
                }
        finally:
            env.close()

    return report


def lerobot_features() -> dict[str, dict[str, Any]]:
    """Feature spec of the dataset: LIBERO image keys, 11-d IL state, goal action and extras."""
    features: dict[str, dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": (11,), "names": IMITATION_STATE_NAMES},
        "action": {"dtype": "float32", "shape": (4,), "names": ACTION_NAMES},
        "action_delta": {"dtype": "float32", "shape": (4,), "names": DELTA_NAMES},
        "target_xy": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "hand_goal_mouse": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
        "privileged_state": {"dtype": "float32", "shape": (31,), "names": None},
        "xy_err_mm": {"dtype": "float32", "shape": (1,), "names": None},
        "agent_id": {"dtype": "int64", "shape": (1,), "names": None},
        "intervention": {"dtype": "int64", "shape": (1,), "names": None},
        "seed": {"dtype": "int64", "shape": (1,), "names": None},
    }

    for key in CAMERA_TO_KEY.values():
        features[f"observation.images.{key}"] = {
            "dtype": "image",
            "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
            "names": ["height", "width", "channels"],
        }

    return features


def add_episode(
    dataset: LeRobotDataset, episode: dict[str, Any], goals64: np.ndarray, images: dict[str, Any]
) -> None:
    """Append one episode to the dataset.

    Args:
        dataset: Open dataset.
        episode: Raw episode dict.
        goals64: (T, 3) hand goals [m].
        images: {camera: (T, H, W, 3) uint8} from the replay.
    """
    state = episode["state"].astype(np.float32)
    length = len(state)
    meta = episode["meta"]
    jaw = episode["applied_action"][:, 3:4]
    action = np.concatenate([goals64, jaw], axis=1).astype(np.float32)
    mouse = np.asarray(meta.get("goal_xyz", goals64), dtype=np.float32)  # RL demos: no mouse goal
    target = np.asarray(meta["start_layout"]["target_xy"], dtype=np.float32)
    observed = imitation_state(state)

    assert mouse.shape == (length, 3), f"goal_xyz shape {mouse.shape}, expected ({length}, 3)"

    for t in range(length):
        frame = {
            "observation.state": observed[t],
            "action": action[t],
            "action_delta": episode["applied_action"][t].astype(np.float32),
            "target_xy": target,
            "hand_goal_mouse": mouse[t],
            "privileged_state": state[t],
            "xy_err_mm": episode["xy_err_mm"][t : t + 1].astype(np.float32),
            "agent_id": episode["agent_id"][t : t + 1].astype(np.int64),
            "intervention": np.array([int(episode["agent_id"][t] == MANUAL_ID)], dtype=np.int64),
            "seed": np.array([meta["seed"]], dtype=np.int64),
            "task": LANGUAGE_TASK,
        }

        for camera, key in CAMERA_TO_KEY.items():
            frame[f"observation.images.{key}"] = images[camera][t]

        dataset.add_frame(frame)

    dataset.save_episode()


def write_selection_csv(path: Path, rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Write the per-episode selection table and count kept/dropped per batch.

    Args:
        path: CSV file to write.
        rows: One dict per raw episode (batch, shard, kept, reason, plus measurements).

    Returns:
        {batch: {"kept": n, "dropped": n}}.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, dict[str, int]] = {}

    for row in rows:
        entry = counts.setdefault(row["batch"], {"kept": 0, "dropped": 0})
        entry["kept" if row["kept"] else "dropped"] += 1

    return counts


def success_reasons(episode: dict[str, Any]) -> list[str]:
    """Why a review episode is dropped: only an episode whose meta says `success` is kept.

    Args:
        episode: Raw episode dict (meta).
    """
    return [] if episode["meta"]["success"] else ["not_success"]


def scene_task_json(task_fields: dict[str, Any]) -> dict[str, Any]:
    """The task.json contents of a scene: raw task fields plus the action space and eval overrides.

    Args:
        task_fields: Raw task fields of the scene's demos.
    """
    return {**task_fields, ACTION_SPACE_KEY: ABSOLUTE_HAND_GOAL, EVAL_OVERRIDES_KEY: EVAL_OVERRIDES}


def choose_val(
    raw: list[RawEpisode],
    kept: list[int],
    val_fraction: float,
    seed: int,
    fixed_val_root: Path | None,
    val_per_new_scene: int,
) -> set[int]:
    """Dataset-episode indices of the held-out split.

    Without `fixed_val_root`: `val_fraction` of the kept episodes, by permutation. With it: the
    episodes whose (raw dir, seed) is held out in that dataset, plus `val_per_new_scene` episodes
    from every scene that dataset does not cover, half edge-standing starts and half flat ones.

    Args:
        raw: All raw episodes.
        kept: Indices into `raw` of the dataset episodes, in dataset order.
        val_fraction: Share held out when there is no fixed split.
        seed: Seed of the permutations.
        fixed_val_root: Dataset whose `splits.json` / `source_episodes.json` fix part of the split.
        val_per_new_scene: Held-out episodes per scene not covered by `fixed_val_root`.

    Raises:
        ValueError: If a held-out episode of `fixed_val_root` is missing here.
    """
    rng = np.random.default_rng(seed)

    if fixed_val_root is None:
        n_val = max(1, round(val_fraction * len(kept)))
        return {int(n) for n in rng.permutation(len(kept))[:n_val]}

    with open(fixed_val_root / "splits.json") as handle:
        old_val = set(json.load(handle)["val"])

    with open(fixed_val_root / "source_episodes.json") as handle:
        old_sources = json.load(handle)

    fixed = {(old_sources[str(n)]["raw_dir"], old_sources[str(n)]["seed"]) for n in old_val}
    old_dirs = {entry["raw_dir"] for entry in old_sources.values()}
    val = {
        n for n, i in enumerate(kept)
        if (data_relative(raw[i].source), int(raw[i].data["meta"]["seed"])) in fixed
    }  # fmt: skip

    if len(val) != len(fixed):
        raise ValueError(f"{len(fixed) - len(val)} held-out episodes of {fixed_val_root} not found")

    new_scenes = sorted({raw[i].scene for i in kept if data_relative(raw[i].source) not in old_dirs})

    for scene in new_scenes:
        members = [n for n, i in enumerate(kept) if raw[i].scene == scene and n not in val]
        edge = [n for n in members if raw[kept[n]].data["meta"]["start_layout"].get("nut_on_side")]
        flat = [n for n in members if n not in edge]
        half = val_per_new_scene // 2

        for group, count in ((edge, half), (flat, val_per_new_scene - half)):
            val |= {int(group[j]) for j in rng.permutation(len(group))[:count]}

    return val


def build_dataset(
    sources: list[tuple[Path, str]],
    root: Path,
    selection_csv: Path,
    max_xy_mm: float,
    val_fraction: float,
    seed: int,
    workers: int,
    eval_scene: str | None,
    fixed_val_root: Path | None,
    val_per_new_scene: int,
    success_only: frozenset[Path] = frozenset(),
    eval_task_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Filter, replay, label and write the dataset; returns the report.

    Args:
        sources: (raw shard directory, scene preset) per source.
        root: Dataset root to create (an existing one is an error).
        selection_csv: Where the per-episode selection table goes.
        max_xy_mm: Final nut xy error limit [mm].
        val_fraction: Share of kept episodes held out, by episode (no fixed split).
        seed: Seed of the train/val permutations.
        workers: Render processes (capped by free RAM).
        eval_scene: Scene whose task.json / scene.json become the dataset's; None = the first source's.
        fixed_val_root: Dataset that fixes part of the held-out split, see `choose_val`.
        val_per_new_scene: Held-out episodes per scene `fixed_val_root` does not cover.
        success_only: Source directories filtered by `meta["success"]` alone (review sources).
        eval_task_overrides: Task fields set in the written task.json / scene.json files; the
            replays and the label check keep the fields the episodes were recorded with.
    """
    assert not root.exists(), f"{root} exists"
    raw, scene_tasks = load_sources(sources)
    eval_scene = eval_scene or sources[0][1]
    tasks = {scene: task_from_stored(fields) for scene, fields in scene_tasks.items()}
    reasons = [
        success_reasons(r.data)
        if r.source.resolve() in success_only
        else static_reasons(r.data, max_xy_mm)
        for r in raw
    ]
    candidates = [i for i, why in enumerate(reasons) if not why]
    task_jsons = {scene: scene_task_json(fields) for scene, fields in scene_tasks.items()}
    goals: dict[int, np.ndarray] = {}
    stored_hand_steps: dict[int, int] = {}

    for scene, task_json in task_jsons.items():
        env = make_eval_env("none", [], IMAGE_SIZE, task_json)

        try:
            for i in candidates:
                if raw[i].scene == scene:
                    goals[i], stored_hand_steps[i] = applied_goals(
                        env, raw[i].data, tasks[scene].max_delta
                    )
        finally:
            env.close()

    cameras = list(CAMERA_TO_KEY)
    context = get_context("spawn")
    n_workers = min(workers, affordable_workers(workers))
    dataset = LeRobotDataset.create(
        repo_id="local/adamu_pnp",
        fps=int(tasks[eval_scene].ctrl_hz),
        features=lerobot_features(),
        root=root,
        robot_type="adam_u_right_arm",
        use_videos=False,
        image_writer_threads=12,
    )
    kept: list[int] = []
    measured: dict[int, dict[str, Any]] = {}

    with context.Pool(n_workers, start_render_worker, (scene_tasks, cameras, IMAGE_SIZE)) as pool:
        results = pool.imap(replay_with_cameras, [(raw[i].scene, raw[i].data) for i in candidates])

        for i, result in zip(candidates, results):
            measured[i] = {k: v for k, v in result.items() if k != "images"}
            why = [] if result["ok"] else [f"replay_mismatch: {result['error']}"]
            why += resting_reasons(result, raw[i].data, tasks[raw[i].scene]) if result["ok"] else []
            reasons[i] = why

            if not why:
                add_episode(dataset, raw[i].data, goals[i], result["images"])
                kept.append(i)

    dataset.finalize()
    written_tasks = {s: {**f, **(eval_task_overrides or {})} for s, f in scene_tasks.items()}
    write_task(root, scene_task_json(written_tasks[eval_scene]))
    val = choose_val(raw, kept, val_fraction, seed, fixed_val_root, val_per_new_scene)
    train = [n for n in range(len(kept)) if n not in val]
    order = [int(j) for j in np.random.default_rng(seed).permutation(len(train))]
    write_splits(root, sorted(train[j] for j in order), sorted(val))
    np.savez(root / GOALS_FILE, **{f"episode_{n}": goals[i] for n, i in enumerate(kept)})
    write_sidecars(root, raw, kept, written_tasks, eval_scene, val)
    rows = selection_rows(raw, reasons, measured)
    counts = write_selection_csv(selection_csv, rows)
    kept_scenes = [raw[i].scene for i in kept]
    report = {
        "counts_per_batch": counts,
        "n_kept": len(kept),
        "n_kept_per_scene": {s: kept_scenes.count(s) for s in scene_tasks},
        "n_frames": int(sum(len(raw[i].data["action"]) for i in kept)),
        "n_val": len(val),
        "n_val_per_scene": {s: sum(kept_scenes[n] == s for n in val) for s in scene_tasks},
        "replay": replay_summary(measured, kept),
        "label_replay": check_label_replay(
            task_jsons, kept_scenes, [raw[i].data for i in kept], [goals[i] for i in kept]
        ),
        "stored_hand_steps_max": max((stored_hand_steps[i] for i in kept), default=0),
        "bytes": directory_bytes(root),
        "root": str(root),
    }

    with open(root / "build_report.json", "w") as handle:
        json.dump(report, handle, indent=2)

    return report


def scene_json(scene: str, task_fields: dict[str, Any]) -> dict[str, Any]:
    """The scene.json contents of one scene.

    Args:
        scene: Randomization preset of the scene.
        task_fields: Raw task fields of the scene's demos.
    """
    return {
        "randomization": scene,
        "task_json": TASK_FILE,
        "target_radius": task_fields.get("target_radius"),
        "success_xy_tol": task_fields.get("success_xy_tol"),
        "table_rgba": task_fields.get("table_rgba"),
        "target_rgba": task_fields.get("target_rgba"),
        "max_steps": task_fields.get("max_steps"),
        "camera_to_dataset_key": CAMERA_TO_KEY,
        "language_task": LANGUAGE_TASK,
        "state_layout": IMITATION_STATE_NAMES,
        "action_layout": ACTION_NAMES,
        "note": (
            "task.json is read by task_from_stored, so the scene preset and the camera "
            "mapping live here. Sim eval must render the env cameras under the dataset keys "
            "(image=front, wrist_image=wrist) and build observation.state with imitation_state()."
        ),
    }


def write_sidecars(
    root: Path,
    raw: list[RawEpisode],
    kept: list[int],
    scene_tasks: dict[str, dict[str, Any]],
    eval_scene: str,
    val: set[int],
) -> None:
    """Write source_episodes.json, il_episodes.jsonl, scene.json and scenes/<preset>/ next to the dataset.

    Args:
        root: Dataset root.
        raw: All raw episodes.
        kept: Indices into `raw` of the dataset episodes, in dataset order.
        scene_tasks: Raw task fields per scene.
        eval_scene: Scene whose files become the dataset-level task.json / scene.json.
        val: Dataset-episode indices of the held-out split.
    """
    source_map = {}

    with open(root / "il_episodes.jsonl", "w") as handle:
        for n, i in enumerate(kept):
            meta = raw[i].data["meta"]
            source_map[n] = {
                "type": meta.get("source", "manual"),
                "scene": raw[i].scene,
                "raw_dir": data_relative(raw[i].source),
                "raw_index": raw[i].raw_index,
                "shard": raw[i].shard,
                "seed": int(meta["seed"]),
                "split": "val" if n in val else "train",
            }
            row = {
                "episode_index": n,
                "episode_type": meta["episode_type"],
                "seed": int(meta["seed"]),
                "success": bool(meta["success"]),
                "length": len(raw[i].data["action"]),
                "params": {
                    "batch": raw[i].batch,
                    "failure_type": meta["failure_type"],
                    "scene": raw[i].scene,
                    "source": meta.get("source", "manual"),
                },
            }
            handle.write(json.dumps(row) + "\n")

    with open(root / "source_episodes.json", "w") as handle:
        json.dump(source_map, handle)

    for scene, fields in scene_tasks.items():
        directory = root / "scenes" / scene
        directory.mkdir(parents=True, exist_ok=True)
        write_task(directory, scene_task_json(fields))

        with open(directory / "scene.json", "w") as handle:
            json.dump(scene_json(scene, fields), handle, indent=2)

    with open(root / "scene.json", "w") as handle:
        json.dump(
            {**scene_json(eval_scene, scene_tasks[eval_scene]), "scenes": sorted(scene_tasks)},
            handle,
            indent=2,
        )


def selection_rows(
    raw: list[RawEpisode], reasons: list[list[str]], measured: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """One CSV row per raw episode.

    Args:
        raw: All raw episodes.
        reasons: Per episode, why it was dropped (empty = kept).
        measured: Per replayed episode, the output of `replay_with_cameras` without images.
    """
    rows = []

    for i, episode in enumerate(raw):
        meta = episode.data["meta"]
        result = measured.get(i, {})
        rows.append(
            {
                "batch": episode.batch,
                "scene": episode.scene,
                "shard": episode.shard,
                "kept": int(not reasons[i]),
                "reason": ";".join(reasons[i]) if reasons[i] else "ok",
                "length": len(episode.data["action"]),
                "n_close": count_rising_edges(episode.data["action"][:, 3] > 0),
                "final_xy_err_mm": round(float(meta["final_xy_err_mm"]), 3),
                "final_tilt_deg": round(float(meta["final_tilt_deg"]), 3),
                "scripted_retreat": int((episode.data["agent_id"] == RETREAT_AGENT).any()),
                "replay_state_dev": result.get("state_dev", ""),
                "replay_final_state_dev": result.get("mj_state_dev", ""),
            }
        )

    return rows


def replay_summary(measured: dict[int, dict[str, Any]], kept: list[int]) -> dict[str, Any]:
    """Replay statistics over all replayed candidates.

    Args:
        measured: Per replayed episode, the output of `replay_with_cameras` without images.
        kept: Indices of the kept episodes.
    """
    return {
        "replayed": len(measured),
        "replay_failed": sum(not m["ok"] for m in measured.values()),
        "max_state_dev_all": max((m["state_dev"] for m in measured.values()), default=0.0),
        "max_final_mj_state_dev_all": max(
            (m["mj_state_dev"] for m in measured.values()), default=0.0
        ),
        "max_final_nut_qpos_dev_kept": max((measured[i]["nut_pos_dev"] for i in kept), default=0.0),
    }


def main() -> None:
    """Parse the arguments, build the dataset and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", required=True, help="dataset directory name under imitation_datasets"
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="<dir>[@<randomization preset>], repeatable",
    )
    parser.add_argument(
        "--selection-csv", type=Path, default=None,
        help="per-episode keep/drop table; default <out-root>/<name>_selection.csv",
    )  # fmt: skip
    parser.add_argument("--out-root", type=Path, default=DATA / "imitation_datasets")
    parser.add_argument("--max-xy-mm", type=float, default=15.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-scene", default=None, help="preset of the dataset-level task.json")
    parser.add_argument(
        "--fixed-val-from", type=Path, default=None, help="dataset fixing part of val"
    )
    parser.add_argument("--val-per-new-scene", type=int, default=10)
    parser.add_argument(
        "--success-only-source", action="append", default=[], type=Path,
        help="source dir kept by meta success alone (review sources), repeatable",
    )  # fmt: skip
    parser.add_argument(
        "--eval-task-override", action="append", default=[],
        help="key=<json> task field of the written task.json / scene.json, repeatable",
    )  # fmt: skip
    args = parser.parse_args()
    overrides = {}

    for text in args.eval_task_override:
        key, _, value = text.partition("=")
        overrides[key] = json.loads(value)

    report = build_dataset(
        [parse_source(text) for text in args.source],
        args.out_root / args.name,
        args.selection_csv or args.out_root / f"{args.name}_selection.csv",
        args.max_xy_mm,
        args.val_fraction,
        args.seed,
        args.workers,
        args.eval_scene,
        args.fixed_val_from,
        args.val_per_new_scene,
        frozenset(p.resolve() for p in args.success_only_source),
        overrides,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
