import pickle
from collections import deque
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from lerobot.utils.feature_utils import dataset_to_policy_features

from adamu_pnp.imitation import sim_eval as imitation_sim_eval
from adamu_pnp.imitation.dataset import read_task, write_task
from adamu_pnp.imitation.features import lerobot_features
from adamu_pnp.imitation.scene import SCENE_KEY, read_eval_task, split_scene
from adamu_pnp.imitation.sim_eval import (
    BatchedChunkPolicy,
    episode_rows,
    final_evaluation,
    run_batched_episodes,
    summarize_with_intervals,
)
from adamu_pnp.imitation.sim_workers import (
    EnvWorkers,
    affordable_workers,
    make_eval_env,
    rename_cameras,
)
from adamu_pnp.imitation.training import EarlyStop, WandbLogger
from adamu_pnp.paths import DATA, OUTPUTS


class ZeroPolicy:
    """Duck-typed batched policy: holds still and records which slots were reset, in order."""

    def __init__(self) -> None:
        self.resets: list[int] = []

    def reset_slot(self, slot: int, seed: int = 0) -> None:
        self.resets.append(slot)

    def act_batch(self, observations: dict) -> dict:
        return {slot: np.zeros(4, np.float32) for slot in observations}


class CountingPolicy(BatchedChunkPolicy):
    """Real queue logic, fake network: the chunk row of a slot is its slot index, repeated."""

    def __init__(self, n_action_steps: int, n_obs_steps: int) -> None:
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.action_queues, self.histories = {}, {}
        self.episode_seeds, self.query_counts = {}, {}
        self.policy_seconds, self.n_queries, self.n_env_steps = 0.0, 0, 0
        self.queried: list[list[int]] = []

    def _query(self, slots: list[int]) -> torch.Tensor:
        self.queried.append(list(slots))
        rows = [torch.full((self.n_action_steps, 4), float(s)) for s in slots]
        return torch.stack(rows)


def _observation(value: float) -> dict:
    return {"state": np.full(31, value, np.float32)}


def test_each_slot_has_its_own_chunk_and_history() -> None:
    policy = CountingPolicy(n_action_steps=2, n_obs_steps=2)

    for slot in (0, 1):
        policy.reset_slot(slot)

    first = policy.act_batch({0: _observation(1), 1: _observation(1)})
    assert policy.queried == [[0, 1]]
    assert first[0][0] == 0 and first[1][0] == 1
    # Slot 1 finishes its episode and restarts; slot 0 is mid-chunk and must not be re-queried.
    policy.reset_slot(1)
    policy.act_batch({0: _observation(2), 1: _observation(9)})
    assert policy.queried == [[0, 1], [1]]
    # The new episode's history is filled with its first observation only.
    assert [o["state"][0] for o in policy.histories[1]] == [9, 9]
    assert [o["state"][0] for o in policy.histories[0]] == [1, 2]
    policy.act_batch({0: _observation(3), 1: _observation(9)})
    assert policy.queried == [[0, 1], [1], [0]]


def test_jobs_run_once_and_in_order_whatever_the_worker_count() -> None:
    jobs = [(seed, None) for seed in range(7000, 7005)]
    outcomes = []

    for n_workers in (1, 2):
        workers = EnvWorkers(n_workers, "collector", ["top"], 32)

        try:
            policy = ZeroPolicy()
            results = run_batched_episodes(workers, policy, jobs, n_videos=1)
        finally:
            workers.close()

        assert len(policy.resets) == len(jobs)
        assert results[0]["frames"] is not None and results[1]["frames"] is None
        outcomes.append([round(r["xy_err_mm"], 3) for r in results])

    assert outcomes[0] == outcomes[1]
    assert len(set(outcomes[0])) > 1  # different seeds really gave different episodes


def test_worker_count_is_capped_by_ram() -> None:
    assert 1 <= affordable_workers(8) <= 8
    assert affordable_workers(1) == 1


def _logger(tmp_path: Path, val: dict, sim: dict) -> WandbLogger:
    logger = WandbLogger.__new__(WandbLogger)
    logger.val_loss_by_step = val
    logger.sim_by_step = {s: {"sim/success_2mm": v} for s, v in sim.items()}
    logger.best_step, logger.last_step, logger.kept, logger.sim = None, None, {}, None
    logger.select_by, logger.early_stop = ["success_2mm"], None
    logger.metric_best, logger.evals_without_gain = {}, 0
    logger.output_dir, logger.eval_every, logger.total_steps = None, 0, 0
    logger.last_eval_step, logger.pending_eval = None, None

    for step in val:
        (tmp_path / f"{step:06d}").mkdir()

    return logger


def test_best_is_highest_sim_success_then_lower_val_loss_and_only_last_and_best_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("adamu_pnp.imitation.training.KEEP_RESUME_CHECKPOINTS", 1)
    val = {10: 0.5, 20: 0.4, 30: 0.3, 40: 0.35, 50: 0.2}
    sim = {10: 0.2, 20: 0.4, 30: 0.4, 40: 0.1, 50: 0.3}
    logger = _logger(tmp_path, val, sim)

    for step in val:
        logger.log_policy(tmp_path / f"{step:06d}")

    assert logger.best_step == 30  # ties with step 20 on 0.4; lower val loss wins
    assert sorted(logger.kept) == [30, 50]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["000030", "000050"]


def test_summary_has_wilson_interval_on_every_rate() -> None:
    flags = dict(grasped=True, carried=True, dropped=False, placed=True, left_flipped=False)
    episodes = [
        {
            **flags, "xy_err_mm": 1.0, "tilt_deg": 0.0, "episode_len": 100,
            "mean_action_change": 0.1, "success_at_mm": {2: i < 6, 3: i < 8, 5: True, 10: True, 15: True},
        }
        for i in range(10)
    ]  # fmt: skip
    summary = summarize_with_intervals(episodes)
    assert summary["n_episodes"] == 10 and summary["success_2mm"] == 0.6

    for name in ("grasped_rate", "dropped_rate", "left_flipped_rate", "success_5mm"):
        assert summary[f"{name}_ci_low"] - 1e-9 <= summary[name] <= summary[f"{name}_ci_high"] + 1e-9

    assert summary["dropped_rate_ci_low"] < 1e-9 and summary["dropped_rate_ci_high"] > 0.0


def _record_evaluate_jobs(
    seen: list[tuple[str, list[int], list[Any]]],
    policy: object,
    randomization: str,
    jobs: list[tuple[int, Any]],
    *args: Any,
) -> dict[str, dict]:
    """Stand-in for `evaluate_jobs`: record the randomization and the (seed, snapshot) jobs.

    Args:
        seen: Receives one (randomization, seeds, snapshots) row per call.
        policy: The policy handed to the evaluation, ignored.
        randomization: Name of the randomization set being evaluated.
        jobs: (seed, snapshot or None) pairs.
        *args: Remaining evaluation arguments, ignored.
    """
    seen.append((randomization, [seed for seed, _ in jobs], [snap for _, snap in jobs]))
    return {"summary": {}, "timing": {}}


def test_final_eval_skips_recovery_without_file_and_uses_held_out_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, list[int], list[Any]]] = []
    monkeypatch.setattr(imitation_sim_eval, "BatchedChunkPolicy", lambda *a, **k: object())
    monkeypatch.setattr(imitation_sim_eval, "evaluate_jobs", partial(_record_evaluate_jobs, seen))
    common = dict(
        checkpoint=tmp_path, cameras=["top"], image_size=32, first_seeds={"collector": 100},
        n_episodes=3, recovery_randomization="heavy", recovery_max=2, max_workers=1,
        n_videos=0, out_dir=tmp_path,
    )  # fmt: skip
    missing = final_evaluation(snapshot_file=str(tmp_path / "none.pkl"), **common)
    assert "skipped" in missing["recovery"]
    assert seen == [("collector", [100, 101, 102], [None] * 3)]

    entries = [
        {"seed": i, "snapshot": {"id": i}, "split": "held_out" if i % 2 else "train"}
        for i in range(8)
    ]
    path = tmp_path / "buffer.pkl"
    path.write_bytes(pickle.dumps({"entries": entries}))
    seen.clear()
    final_evaluation(snapshot_file=str(path), **common)
    recovery_seeds = seen[-1][1]
    assert seen[-1][0] == "heavy" and len(recovery_seeds) == 2
    assert all(seed % 2 == 1 for seed in recovery_seeds)  # only held-out entries
    assert deque(seen[-1][2])[0] == {"id": recovery_seeds[0]}


def test_eval_env_takes_its_task_from_the_stored_dataset_task(tmp_path: Path) -> None:
    write_task(tmp_path, {"action_rate_limit": 0.25, "autoretreat": True})
    env = make_eval_env("collector", ["top"], 32, read_task(tmp_path))
    legacy = make_eval_env("collector", ["top"], 32, read_task(tmp_path / "missing"))

    try:
        assert env.task.action_rate_limit == 0.25 and env.task.autoretreat
        assert not legacy.task.autoretreat
    finally:
        env.close()
        legacy.close()


def test_eval_env_honours_the_stored_eval_overrides(tmp_path: Path) -> None:
    overrides = {"action_rate_limit": 0.0, "action_noise_std": 0.0}
    write_task(tmp_path, {"action_rate_limit": 0.25, "eval_overrides": overrides})
    env = make_eval_env("heavy", ["top"], 32, read_task(tmp_path))

    try:
        env.reset(seed=0)
        assert env.task.action_rate_limit == 0.0
        assert env.episode_params["action_noise_std"] == 0.0
    finally:
        env.close()


def test_policy_inputs_exclude_agent_id_episode_type_and_privileged_columns() -> None:
    features = lerobot_features(["top", "wrist"], 32)
    assert {"agent_id", "episode_type", "privileged_state", "seed"} <= set(features)
    seen = set(dataset_to_policy_features(features))
    assert seen == {
        "observation.state",
        "action",
        "observation.images.top",
        "observation.images.wrist",
    }


class NoisyNet:
    """Stand-in network whose chunk is pure global-RNG noise (as a diffusion sampler's is)."""

    def predict_action_chunk(self, batch: dict) -> torch.Tensor:
        return torch.randn(batch["observation.state"].shape[0], 3, 4, device="cuda")


def _noisy_policy() -> BatchedChunkPolicy:
    policy = BatchedChunkPolicy.__new__(BatchedChunkPolicy)
    policy.n_obs_steps, policy.n_action_steps, policy.stack_time = 1, 3, False
    policy.stochastic, policy.cameras, policy.task = True, [], ""
    policy.policy, policy.preprocessor, policy.postprocessor = (
        NoisyNet(),
        (lambda b: b),
        (lambda c: c),
    )
    policy.action_queues, policy.histories, policy.episode_seeds, policy.query_counts = (
        {},
        {},
        {},
        {},
    )

    for slot, seed in ((0, 500_000), (1, 500_001), (2, 500_002)):
        policy.reset_slot(slot, seed)
        policy.histories[slot].append(_observation(float(slot)))

    return policy


def test_sampling_noise_belongs_to_the_episode_not_the_batch() -> None:
    together = _noisy_policy()._query([0, 1, 2])
    alone = _noisy_policy()._query([2])
    swapped = _noisy_policy()._query([2, 0])
    assert torch.equal(together[2], alone[0]) and torch.equal(together[2], swapped[0])
    assert not torch.equal(together[0], together[1])  # different episodes draw different noise
    policy = _noisy_policy()
    first = policy._query([1])
    second = policy._query([1])  # the next query of the same episode gets fresh noise
    assert not torch.equal(first, second)


ACT_CHECKPOINT = OUTPUTS / "imitation/act_n100_absgoal/checkpoints/020000/pretrained_model"
DEMOS_V2 = DATA / "lerobot/demos_v2"


@pytest.mark.skipif(
    not (ACT_CHECKPOINT.exists() and DEMOS_V2.exists()), reason="no pilot checkpoint"
)
def test_real_checkpoint_chunk_of_an_episode_is_the_same_alone_or_in_a_batch() -> None:
    # Policy side of "same episode with 1 or 3 workers". A whole rollout is not compared: the EGL
    # render differs by one gray level between processes, and the closed loop amplifies that.
    task = read_task(DEMOS_V2)
    cameras, size = imitation_sim_eval.dataset_camera_spec(DEMOS_V2)
    env = make_eval_env("collector", cameras, size, task)
    policy = BatchedChunkPolicy(ACT_CHECKPOINT, cameras)

    for slot in range(3):
        observation, _ = env.reset(seed=imitation_sim_eval.SELECTION_FIRST_SEED + slot)

        for _ in range(10):
            observation, *_ = env.step(np.zeros(4, np.float32))

        policy.reset_slot(slot, imitation_sim_eval.SELECTION_FIRST_SEED + slot)
        policy.histories[slot].append(observation)

    together = policy._query([0, 1, 2])

    for slot in range(3):
        assert torch.equal(together[slot], policy._query([slot])[0])

    env.close()


def test_scene_is_read_from_the_dataset_and_kept_out_of_the_task_config(tmp_path: Path) -> None:
    write_task(tmp_path, {"max_steps": 123})
    (tmp_path / "scene.json").write_text(
        '{"randomization": "toppled_no_edge", "camera_to_dataset_key": {"front": "image"}, "x": 1}'
    )
    task = read_eval_task(tmp_path)
    fields, scene = split_scene(task)
    assert scene == {
        "randomization": "toppled_no_edge",
        "camera_to_dataset_key": {"front": "image"},
    }
    assert fields == {"max_steps": 123}
    assert read_eval_task(tmp_path / "missing") == {}
    env = make_eval_env("collector", ["front"], 32, task)
    assert env.task.max_steps == 123
    env.close()


def test_camera_observations_take_the_dataset_keys() -> None:
    observation = {"state": 0, "front": 1, "wrist": 2, "top": 3}
    renamed = rename_cameras(observation, {"front": "image", "wrist": "wrist_image", "top": "top"})
    assert renamed == {"state": 0, "image": 1, "wrist_image": 2, "top": 3}
    assert rename_cameras(observation, None) is observation


def test_workers_serve_dataset_camera_keys() -> None:
    task = {SCENE_KEY: {"camera_to_dataset_key": {"front": "image", "top": "top"}}}
    workers = EnvWorkers(1, "collector", ["image", "top"], 32, task)

    try:
        observation = workers.reset({0: (100_000, None, False)})[0]
        assert {"state", "image", "top"} == set(observation)
        assert observation["image"].shape == (32, 32, 3)
    finally:
        workers.close()


def test_episode_rows_hold_seed_flags_success_and_xy_error() -> None:
    episode = {
        "seed": 100_001, "grasped": True, "carried": True, "dropped": False, "placed": True,
        "left_flipped": False, "xy_err_mm": 4.0, "episode_len": 300,
        "success_at_mm": {5: True, 10: True, 15: True},
    }  # fmt: skip
    row = episode_rows([episode])[0]
    assert row["seed"] == 100_001 and row["success_5mm"] and row["success_15mm"]
    assert row["xy_err_mm"] == 4.0 and row["placed"] is True


def test_retention_keeps_newest_five_plus_best_and_last_eval(tmp_path: Path) -> None:
    steps = [1000 * i for i in range(1, 10)]
    sim = {4000: 0.9, 8000: 0.5}
    logger = _logger(tmp_path, {s: 0.1 for s in steps}, sim)
    logger.sim = {"video_dir": str(tmp_path)}
    logger.eval_every, logger.total_steps = 4000, 100000
    logger._run_sim_eval = lambda step, checkpoint_dir: None

    for step in steps:
        logger.log_policy(tmp_path / f"{step:06d}")

    assert logger.best_step == 4000
    assert sorted(logger.kept) == [4000, 5000, 6000, 7000, 8000, 9000]


def _stopping_logger(tmp_path: Path, sim: dict[int, dict[str, float]]) -> WandbLogger:
    logger = _logger(tmp_path, {s: 0.1 for s in sim}, {})
    logger.sim = {"video_dir": str(tmp_path)}
    logger.sim_by_step = {s: {f"sim/{k}": v for k, v in m.items()} for s, m in sim.items()}
    logger.select_by = ["success_15mm", "success_5mm", "placed"]
    logger.early_stop = {
        "metrics": ["grasped", "placed", "success_15mm", "success_5mm"],
        "patience": 3,
    }
    logger._run_sim_eval = lambda step, checkpoint_dir: None
    return logger


def _evals(rows: list[tuple[float, float, float, float]]) -> dict[int, dict[str, float]]:
    names = ("grasped", "placed", "success_15mm", "success_5mm")
    return {10 * (i + 1): dict(zip(names, row)) for i, row in enumerate(rows)}


def test_early_stop_fires_after_three_evals_without_any_gain(tmp_path: Path) -> None:
    sim = _evals(
        [(0.5, 0.2, 0.2, 0.1), (0.5, 0.2, 0.2, 0.1), (0.4, 0.1, 0.1, 0.0), (0.5, 0.2, 0.2, 0.1)]
    )
    logger = _stopping_logger(tmp_path, sim)
    logger.log_policy(tmp_path / "000010")
    logger.log_policy(tmp_path / "000020")
    logger.log_policy(tmp_path / "000030")

    with pytest.raises(EarlyStop):
        logger.log_policy(tmp_path / "000040")


def test_a_gain_in_any_one_metric_resets_the_early_stop_count(tmp_path: Path) -> None:
    sim = _evals(
        [(0.5, 0.2, 0.2, 0.1), (0.5, 0.2, 0.2, 0.1), (0.5, 0.2, 0.2, 0.1), (0.5, 0.2, 0.2, 0.2)]
    )
    logger = _stopping_logger(tmp_path, sim)

    for step in sim:  # the last eval gains on success_5mm one step before the rule would fire
        logger.log_policy(tmp_path / f"{step:06d}")

    assert logger.evals_without_gain == 0 and logger.best_step == 40


def test_best_checkpoint_ranks_15mm_then_5mm_then_placed(tmp_path: Path) -> None:
    sim = _evals([(0.5, 0.3, 0.2, 0.1), (0.5, 0.2, 0.2, 0.2), (0.5, 0.9, 0.2, 0.2)])
    logger = _stopping_logger(tmp_path, sim)
    logger.early_stop = None

    for step in sim:
        logger.log_policy(tmp_path / f"{step:06d}")

    assert logger.best_step == 30  # 15 mm ties, 5 mm ties with step 20, placed breaks it
