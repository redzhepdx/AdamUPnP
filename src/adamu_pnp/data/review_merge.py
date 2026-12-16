"""Merge review batches into one raw-shard folder and re-record every episode under one success rule.

A review episode (`imitation.review_policy`) is a raw manual-format shard of one episode plus a `steps_<n>.npz`
sidecar. Batches recorded under different success rules cannot be pooled as they are: under a flat-only
rule the env never ends an episode whose nut rests on a side face, so the operator ended it by hand and
the stored arrays stop before the scripted retreat. `rerecord_episode` replays the stored actions from the
start snapshot in an env with the target rule (any resting pose, `success_xy_tol`). The env's own
autoretreat then ends the episode, and the stored actions that follow its start are dropped, because the
retreat ignores them. The re-recorded arrays, meta and sidecar are exact for the target task, so the
dataset builder's bit-exact replay holds. `check_stored_replay` first proves the replay itself is exact
under the unchanged stored rule.
"""

import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from adamu_pnp.data.collection import ShardWriter, list_shards, read_shard
from adamu_pnp.data.episodes import (
    COLLECTOR_ID,
    EpisodeRecorder,
    _finish_episode,
    count_rising_edges,
    jsonable,
)
from adamu_pnp.data.manual import MANUAL_ID
from adamu_pnp.imitation.evaluation import SUCCESS_TOLERANCES_MM, success_at_tolerances
from adamu_pnp.imitation.review_policy import STEPS_PREFIX
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.task import TaskConfig, task_from_stored

EXTRA_STEPS = (
    60  # most zero steps run after the stored actions while a scripted retreat is still going
)
CSV_COLUMNS = (
    "episode", "batch", "orig_shard", "seed", "steps", "human_step_fraction", "n_interventions",
    "start_pose", "ended_by", "success_10mm", "success_5mm", "final_xy_mm", "final_tilt_deg",
    "orig_ended_by", "orig_success_15mm", "orig_final_xy_mm", "orig_steps", "diverged_at",
)  # fmt: skip


def start_pose(meta: dict[str, Any]) -> str:
    """Start pose of the nut in words.

    Args:
        meta: Episode meta with `start_layout` (nut_on_side, nut_flipped).

    Returns:
        "side", "flipped" or "flat".
    """
    layout = meta["start_layout"]

    if layout.get("nut_on_side"):
        return "side"

    if layout.get("nut_flipped"):
        return "flipped"

    return "flat"


def target_task(stored: dict[str, Any], xy_tol_mm: float) -> TaskConfig:
    """The stored task with the target success rule: any resting pose within `xy_tol_mm`.

    Args:
        stored: Task dict stored in the source shards.
        xy_tol_mm: Success gate [mm]; also the radius at which the env's autoretreat starts.
    """
    return task_from_stored(
        {**stored, "success_any_resting_pose": True, "success_xy_tol": xy_tol_mm / 1000.0}
    )


def check_stored_replay(
    env: AdamUPickPlaceEnv, episode: dict[str, Any], steps: dict[str, Any]
) -> dict[str, Any]:
    """Replay an episode under the task it was recorded with and compare with the stored arrays.

    Args:
        env: Env built from the shard's own stored task.
        episode: Episode dict of `read_shard`.
        steps: Contents of the `steps_<n>.npz` sidecar.

    Returns:
        max_state_dev (observation vs stored state), max_mj_dev (physics state after every step vs the
        sidecar), final_dev (final physics state vs `final_mj_state`), ended (the env ended the
        episode at the last stored step) and success_at_mm of that final step ({} when not ended).
    """
    env.task.max_steps = int(episode["meta"]["max_steps"])
    obs, _ = env.reset_to_snapshot(episode["start_snapshot"], fresh_budget=True)
    state_dev, mj_dev, ended, info = 0.0, 0.0, False, {}

    for t, action in enumerate(episode["action"]):
        state_dev = max(state_dev, float(np.abs(obs - episode["state"][t]).max()))
        obs, _, terminated, truncated, info = env.step(action)
        mj_dev = max(
            mj_dev, float(np.abs(env.get_snapshot()["mj_state"] - steps["mj_state"][t + 1]).max())
        )
        ended = bool(terminated or truncated)

    final = env.get_snapshot()["mj_state"]
    return {
        "max_state_dev": state_dev,
        "max_mj_dev": mj_dev,
        "final_dev": float(np.abs(final - episode["final_mj_state"]).max()),
        "ended": ended,
        "success_at_mm": success_at_tolerances(env, info) if ended else {},
    }


def rerecord_episode(
    env: AdamUPickPlaceEnv, episode: dict[str, Any], batch: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Replay the stored actions in the target env and record the episode again.

    Args:
        env: Env with the target task (limiter and noise as recorded).
        episode: Episode dict of `read_shard` (needs the review meta lists `actor`).
        batch: Batch tag stored in the new meta.

    Returns:
        (raw episode dict for `ShardWriter`, sidecar arrays of `steps_<n>.npz`, report row with
        success, final xy, ended_by, diverged_at and the stored values).
    """
    meta = episode["meta"]
    task = env.task
    task.max_steps = int(meta["max_steps"])
    snapshot = episode["start_snapshot"]
    obs, info = env.reset_to_snapshot(snapshot, fresh_budget=True)
    recorder = EpisodeRecorder(info)
    stored_length = len(episode["action"])
    mj_states, next_states, terminals, truncateds = [snapshot["mj_state"]], [], [], []
    goals, actors, diverged_at = [], [], -1
    ended, script_next, t = False, False, 0

    while t < stored_length + EXTRA_STEPS and not ended:
        if t < stored_length:
            action, command, actor = episode["action"][t], episode["command"][t], meta["actor"][t]

            if diverged_at < 0 and float(np.abs(obs - episode["state"][t]).max()) > 0.0:
                diverged_at = t
        elif script_next:
            action, command, actor = np.zeros(4, np.float32), np.zeros(4, np.float32), "policy"
        else:
            break

        hand = env.ee_pos()
        recorder.add(obs, command, MANUAL_ID if actor == "human" else COLLECTOR_ID)
        obs, reward, terminated, truncated, info = env.step(action)
        recorder.after(info, reward)
        goals.append(
            np.clip(hand + info["executed_action"][:3] * task.max_delta, task.ee_low, task.ee_high)
        )
        actors.append(actor)
        mj_states.append(env.get_snapshot()["mj_state"])
        next_states.append(obs)
        terminals.append(bool(terminated))
        truncateds.append(bool(truncated))
        script_next = bool(info["script_next"])
        ended = bool(terminated or truncated)
        t += 1

    human = np.array([a == "human" for a in actors], dtype=bool)
    new_meta = {
        **{k: v for k, v in meta.items() if k not in ("success_at_mm", "success")},
        "batch_tag": batch,
        "success_any_resting_pose": True,
        "n_interventions": count_rising_edges(human),
        "human_step_fraction": float(human.mean()),
        "ended_by": "env" if ended else "operator",
        "success_at_mm": success_at_tolerances(env, info)
        if ended
        else dict.fromkeys(SUCCESS_TOLERANCES_MM, False),
        "grasped": bool(info["grasped"]),
        "placed": bool(info["placed"]),
        "actor": actors,
        "intervention": human.tolist(),
        "goal_xyz": np.round(np.array(goals), 5).tolist(),
        "stored": {
            "ended_by": meta["ended_by"],
            "length": stored_length,
            "success_at_mm": meta["success_at_mm"],
            "final_xy_err_mm": meta["final_xy_err_mm"],
            "success": meta["success"],
        },
        "diverged_at": diverged_at,
    }
    raw = _finish_episode(env, recorder, snapshot, info, new_meta)
    gate_mm = task.success_xy_tol * 1000
    raw["meta"]["success"] = bool(
        ended
        and info["placed"]
        and info["xy_err_mm"] <= gate_mm
        and info["tilt_deg"] <= task.success_tilt_limit_deg
    )
    raw["meta"] = jsonable(raw["meta"])
    sidecar = {
        "mj_state": np.stack(mj_states),
        "next_state": np.stack(next_states).astype(np.float32),
        "terminal": np.array(terminals, dtype=bool),
        "truncated": np.array(truncateds, dtype=bool),
    }
    return raw, sidecar, raw["meta"]


def merge_review_batches(
    batches: dict[str, Path], out_dir: Path, xy_tol_mm: float, csv_path: Path
) -> list[dict[str, Any]]:
    """Merge the batch folders into `out_dir` as one folder of single-episode shards plus sidecars.

    Every episode is checked (`check_stored_replay`, stored rule) and re-recorded (target rule).
    Shards and sidecars are numbered together in batch order.

    Args:
        batches: Batch tag -> directory with `shard_<n>.npz` and `steps_<n>.npz`, in output order.
        out_dir: New folder; must not hold shards.
        xy_tol_mm: Target success gate [mm].
        csv_path: Per-episode table written here.

    Returns:
        The table rows.

    Raises:
        ValueError: If a shard has no sidecar, holds more than one episode, or the stored-rule
            replay is not bit-exact.
    """
    out_dir = Path(out_dir)

    if list_shards(out_dir):
        raise ValueError(f"{out_dir} already holds shards")

    rows: list[dict[str, Any]] = []
    writer: ShardWriter | None = None
    stored_env: AdamUPickPlaceEnv | None = None
    target_env: AdamUPickPlaceEnv | None = None

    for batch, directory in batches.items():
        for shard in list_shards(directory):
            sidecar_path = shard.with_name(shard.name.replace("shard_", f"{STEPS_PREFIX}_"))

            if not sidecar_path.exists():
                raise ValueError(f"{shard}: no sidecar {sidecar_path.name}")

            episodes, stored_task = read_shard(shard)

            if len(episodes) != 1:
                raise ValueError(f"{shard}: {len(episodes)} episodes, expected 1")

            if writer is None:
                new_task = target_task(stored_task, xy_tol_mm)
                writer = ShardWriter(out_dir, 1, asdict(new_task))
                stored_env = AdamUPickPlaceEnv(task_from_stored(stored_task))
                target_env = AdamUPickPlaceEnv(new_task)

            with np.load(sidecar_path) as stored_sidecar:
                steps = {key: stored_sidecar[key] for key in stored_sidecar.files}

            episode = episodes[0]
            check = check_stored_replay(stored_env, episode, steps)

            if max(check["max_state_dev"], check["max_mj_dev"], check["final_dev"]) > 0.0:
                raise ValueError(f"{shard}: stored-rule replay is not exact: {check}")

            raw, sidecar, meta = rerecord_episode(target_env, episode, batch)
            index = writer.shards_written
            meta["orig_shard"] = f"{batch}/{shard.name}"
            writer.add(raw)
            np.savez_compressed(out_dir / f"{STEPS_PREFIX}_{index:05d}.npz", **sidecar)
            rows.append(table_row(index, batch, shard.name, meta))

    for env in (stored_env, target_env):
        if env is not None:
            env.close()

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", newline="") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    return rows


def table_row(index: int, batch: str, shard: str, meta: dict[str, Any]) -> dict[str, Any]:
    """One row of the per-episode table.

    Args:
        index: Episode (= shard) number in the merged folder.
        batch: Batch tag.
        shard: Shard file name in the batch folder.
        meta: Re-recorded episode meta.
    """
    stored = meta["stored"]
    return {
        "episode": index,
        "batch": batch,
        "orig_shard": shard,
        "seed": meta["seed"],
        "steps": meta["length"],
        "human_step_fraction": round(meta["human_step_fraction"], 4),
        "n_interventions": meta["n_interventions"],
        "start_pose": start_pose(meta),
        "ended_by": meta["ended_by"],
        "success_10mm": int(meta["success_at_mm"]["10"]),
        "success_5mm": int(meta["success_at_mm"]["5"]),
        "final_xy_mm": round(meta["final_xy_err_mm"], 3),
        "final_tilt_deg": round(meta["final_tilt_deg"], 2),
        "orig_ended_by": stored["ended_by"],
        "orig_success_15mm": int(stored["success_at_mm"]["15"]),
        "orig_final_xy_mm": round(stored["final_xy_err_mm"], 3),
        "orig_steps": stored["length"],
        "diverged_at": meta["diverged_at"],
    }
