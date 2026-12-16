"""Build the RLPD offline buffer: replay stored demos and RL episodes in the target env.

Every episode is replayed twice from its start snapshot (see `rlpd.replay`): once in an env built
from the episode's own stored task, to prove the replay is exact and to find which stored action
field is the env input; once in the target task's env, which gives the observations, rewards,
terminal and truncation flags, and success flags of the target task.
"""

import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from adamu_pnp.data.collection import read_shard
from adamu_pnp.rlpd.replay import (
    ACTION_FIELDS,
    check_exact_replay,
    relabel_episode,
    scripted_rows,
)
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig, task_from_stored

# Source env fields that change the dynamics or the end of an episode; the rest is reward shaping.
SUCCESS_FIELDS = ("success_xy_tol", "success_z_tol", "success_any_resting_pose", "max_steps")
_ENV_CACHE: dict[str, AdamUPickPlaceEnv] = {}


def parse_sources(specs: list[str]) -> dict[str, list[Path]]:
    """Shard files per source, from `name=dir` specs.

    A directory with no `shard_*.npz` of its own is searched below (review sessions keep their
    shards in `<run>/<scene>/`; symlinked folders are followed).

    Args:
        specs: Entries `name=dir`, e.g. `manual=experiments/data/manual/batch_1`.

    Raises:
        ValueError: If an entry has no `=`, a name repeats or a directory holds no shards.
    """
    sources: dict[str, list[Path]] = {}

    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"source {spec!r} is not name=dir")

        name, directory = spec.split("=", 1)

        if name in sources:
            raise ValueError(f"source name {name} given twice")

        shards = []

        for current, _, files in sorted(os.walk(directory, followlinks=True)):
            shards += [
                Path(current) / f
                for f in sorted(files)
                if f.startswith("shard_") and f.endswith(".npz")
            ]

        if not shards:
            raise ValueError(f"no shard_*.npz under {directory}")

        sources[name] = shards

    return sources


def target_task_for_replay(task: TaskConfig) -> TaskConfig:
    """The target task as the eval env runs it: no held start, no edge rule.

    Args:
        task: Target task from the config.
    """
    return replace(task, p_start_held=0.0, edge_rule=False)


def task_differences(stored: dict[str, Any], target: TaskConfig) -> dict[str, list[Any]]:
    """Fields where a stored task differs from the target: field -> [source, target].

    Args:
        stored: Task dict stored in the shard.
        target: Target task.
    """
    source = {k: _as_tuple(v) for k, v in asdict(task_from_stored(stored)).items()}
    wanted = {k: _as_tuple(v) for k, v in asdict(target).items()}
    return {k: [source[k], wanted[k]] for k in source if source[k] != wanted[k]}


def _as_tuple(value: Any) -> Any:
    """Lists as tuples, so a JSON round trip does not read as a difference.

    Args:
        value: A TaskConfig field value.
    """
    return tuple(value) if isinstance(value, list) else value


def _cached_env(key: str, task: TaskConfig, randomization: Randomization) -> AdamUPickPlaceEnv:
    """One env per (role, task) per worker process.

    Args:
        key: Cache key, a JSON of the task and the role.
        task: Task of the env.
        randomization: Randomization of the env.
    """

    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = AdamUPickPlaceEnv(task, randomization)

    return _ENV_CACHE[key]


def process_shard(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: replay every episode of one shard in both passes.

    Args:
        job: {"path", "target_task" (TaskConfig fields), "randomization", "action_field",
            "check_fields_episodes" (episodes checked with all three action fields)}.

    Returns:
        {"task": stored task dict, "episodes": per-episode dicts with the relabelled arrays and the
        exactness numbers, "field_check": per action field list of max_state_dev}.
    """
    episodes, stored_task = read_shard(Path(job["path"]))
    randomization = Randomization(**job["randomization"])
    target_task = TaskConfig(**job["target_task"])
    source_task = task_from_stored(stored_task)
    source_env = _cached_env(
        "src" + json.dumps(stored_task, sort_keys=True), source_task, randomization
    )
    target_env = _cached_env(
        "tgt" + json.dumps(job["target_task"], sort_keys=True), target_task, randomization
    )
    results, field_check = [], defaultdict(list)

    for index, episode in enumerate(episodes):
        exact = check_exact_replay(source_env, episode, job["action_field"])

        if index < job["check_fields_episodes"]:
            for field in ACTION_FIELDS:
                check = check_exact_replay(source_env, episode, field)
                field_check[field].append(check["max_state_dev"])

        relabelled = relabel_episode(target_env, episode, job["action_field"])
        relabelled.update(
            {
                "exact": exact,
                "stored_success": bool(episode["meta"].get("success", False)),
                "stored_final_xy_err_mm": float(episode["meta"].get("final_xy_err_mm", np.nan)),
                "stored_length": len(episode["action"]),
                "script_rows": scripted_rows(episode),
                "stored_reward_sum": float(episode["reward"].sum()),
            }
        )
        results.append(relabelled)

    return {"task": stored_task, "episodes": results, "field_check": dict(field_check)}


def build_offline_buffer(
    sources: dict[str, list[Path]],
    target_task: TaskConfig,
    randomization: Randomization,
    out_path: Path,
    workers: int = 2,
    action_field: str = "action",
    check_fields_episodes: int = 2,
    max_shards_per_source: int | None = None,
) -> dict[str, Any]:
    """Replay all sources, write the compressed npz and return the report dict.

    Args:
        sources: Source name -> shard paths (see `parse_sources`).
        target_task: Task whose reward and success rules relabel the data.
        randomization: Randomization used to construct the envs (episodes restore their own params).
        out_path: Output .npz.
        workers: Worker processes (each holds two envs, about 2 GB RSS in total).
        action_field: Stored array used as the env input and saved as the buffer action.
        check_fields_episodes: Episodes per shard also replayed with every action field.
        max_shards_per_source: Cap for smoke builds; None replays every shard.

    Returns:
        Report: per source counts, success rates, replay deviations, task differences, reward stats.
    """
    replay_task = target_task_for_replay(target_task)
    jobs, job_source = [], []

    for name, shards in sources.items():
        for path in shards[:max_shards_per_source]:
            jobs.append(
                {
                    "path": str(path),
                    "target_task": asdict(replay_task),
                    "randomization": asdict(randomization),
                    "action_field": action_field,
                    "check_fields_episodes": check_fields_episodes,
                }
            )
            job_source.append(name)

    if not jobs:
        raise ValueError("no shards to replay")

    names = list(sources)
    columns: dict[str, list[np.ndarray]] = defaultdict(list)
    per_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stored_tasks: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    field_checks: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    episode_id = 0

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for name, result in zip(job_source, pool.map(process_shard, jobs)):
            stored_tasks[name][json.dumps(result["task"], sort_keys=True)] = result["task"]

            for field, values in result["field_check"].items():
                field_checks[name][field] += values

            for episode in result["episodes"]:
                n = len(episode["reward"])
                columns["obs"].append(episode["obs"])
                columns["actions"].append(episode["action"])
                columns["rewards"].append(episode["reward"])
                columns["next_obs"].append(episode["next_obs"])
                columns["terminals"].append(episode["terminal"])
                columns["truncations"].append(episode["truncated"])
                columns["episode_id"].append(np.full(n, episode_id, np.int32))
                columns["step_in_episode"].append(np.arange(n, dtype=np.int32))
                columns["source_tag"].append(np.full(n, names.index(name), np.int8))
                episode_id += 1
                per_source[name].append(episode)

    arrays = {key: np.concatenate(value) for key, value in columns.items()}
    arrays["source_names"] = np.array(names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    report = summarise_sources(per_source, stored_tasks, field_checks, replay_task, arrays)
    report["output"] = str(out_path)
    report["action_field"] = action_field
    report["target_task"] = asdict(replay_task)
    return report


def summarise_sources(
    per_source: dict[str, list[dict[str, Any]]],
    stored_tasks: dict[str, dict[str, dict[str, Any]]],
    field_checks: dict[str, dict[str, list[float]]],
    target_task: TaskConfig,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Per-source statistics for the JSON report.

    Args:
        per_source: Source name -> relabelled episode dicts from `process_shard`.
        stored_tasks: Source name -> distinct stored task dicts.
        field_checks: Source name -> action field -> max state dev per checked episode.
        target_task: The relabelling task.
        arrays: The saved arrays (for reward statistics).
    """
    report: dict[str, Any] = {"sources": {}}

    for tag, (name, episodes) in enumerate(per_source.items()):
        rewards = arrays["rewards"][arrays["source_tag"] == tag]
        n_episodes = len(episodes)
        entry: dict[str, Any] = {
            "episodes": n_episodes,
            "transitions": int(sum(len(e["reward"]) for e in episodes)),
            "stored_success_rate": float(np.mean([e["stored_success"] for e in episodes])),
            "target_replay_exact": {
                "max_state_dev": float(max(e["exact"]["max_state_dev"] for e in episodes)),
                "max_final_state_dev": float(max(e["exact"]["final_state_dev"] for e in episodes)),
                "max_reward_dev_vs_stored": float(
                    max(e["exact"]["max_reward_dev"] for e in episodes)
                ),
                "episodes_not_ended_at_last_row": int(
                    sum(not e["exact"]["ended"] for e in episodes)
                ),
            },
            "target_pass_max_aligned_dev": float(max(e["max_aligned_dev"] for e in episodes)),
            "target_script_started": int(sum(e["target_script"] for e in episodes)),
            "source_script_rows_total": int(sum(e["script_rows"] for e in episodes)),
            "truncated_at_data_end": int(sum(e["data_end_truncated"] for e in episodes)),
            "terminal_transitions": int(sum(e["terminal"][-1] for e in episodes)),
            "task_differences_vs_target": [
                task_differences(t, target_task) for t in stored_tasks[name].values()
            ],
            "reward": {
                "mean": float(rewards.mean()),
                "std": float(rewards.std()),
                "min": float(rewards.min()),
                "max": float(rewards.max()),
                "episode_return_mean": float(np.mean([e["reward"].sum() for e in episodes])),
                "stored_episode_return_mean": float(
                    np.mean([e["stored_reward_sum"] for e in episodes])
                ),
            },
            "action_field_max_state_dev": {f: float(max(v)) for f, v in field_checks[name].items()},
        }

        for tol in (2, 3, 5, 10, 15):
            key = f"success_{tol}mm"
            entry[f"target_{key}_rate"] = float(np.mean([e[key] for e in episodes]))

        report["sources"][name] = entry

    return report


def write_report(report: dict[str, Any], path: Path) -> None:
    """Write the report JSON next to the buffer.

    Args:
        report: Output of `build_offline_buffer`.
        path: Output .json.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str))
