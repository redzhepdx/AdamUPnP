"""Closed-loop simulation eval of IL checkpoints: N env workers, one batched policy forward.

Every env slot owns an action deque and an observation history. Each step, the slots whose deque
is empty are stacked into ONE `predict_action_chunk` call, the chunk is cut to `n_action_steps`,
un-normalised, and pushed into each slot's own deque. `select_action` is never used: its queue is
shared by the whole batch and breaks as soon as one env resets while the others run.

Seed ranges (all disjoint from every data range, which starts at 1_000_000):
    SELECTION_FIRST_SEED  500_000 ..  : in-training eval, used to pick the best checkpoint.
    final eval collector  100_000 ..  : reported numbers, never used for selection.
    final eval heavy      200_000 ..  : reported numbers, never used for selection.
    recovery              held-out entries of the failure buffer (split by source episode).
"""

import json
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adamu_pnp.data.failure_states import load_failure_entries
from adamu_pnp.imitation.evaluation import FLAG_METRICS, save_video, summarize_episodes
from adamu_pnp.imitation.features import imitation_state
from adamu_pnp.imitation.policy import ImitationPolicy
from adamu_pnp.imitation.scene import read_eval_task, split_scene
from adamu_pnp.imitation.sim_workers import EnvWorkers, affordable_workers
from adamu_pnp.rl.reachability import unreachable_reason
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import task_from_stored
from adamu_pnp.stats import wilson_interval

SELECTION_FIRST_SEED = 500_000
FINAL_FIRST_SEEDS = {"collector": 100_000, "heavy": 200_000}
IMAGE_PREFIX = "observation.images."
EVAL_SALT = 7_919  # mixes into every episode's sampling seed, so it differs from the scene seed


def dataset_camera_spec(root: Path) -> tuple[list[str], int]:
    """Camera names and square image side stored in a LeRobotDataset.

    Args:
        root: Dataset directory holding meta/info.json.
    """
    with open(Path(root) / "meta" / "info.json") as handle:
        features = json.load(handle)["features"]
    cameras = [k[len(IMAGE_PREFIX) :] for k in features if k.startswith(IMAGE_PREFIX)]
    return cameras, int(features[IMAGE_PREFIX + cameras[0]]["shape"][0])


class BatchedChunkPolicy(ImitationPolicy):
    """An `ImitationPolicy` that serves many env slots with one forward pass per step."""

    def __init__(
        self, checkpoint: Path, cameras: list[str], device: str = "cuda",
        n_action_steps: int | None = None,
    ) -> None:  # fmt: skip
        """Load the checkpoint, as `ImitationPolicy` does.

        Args:
            checkpoint: `<run>/checkpoints/<step>/pretrained_model` directory.
            cameras: Env camera names.
            device: Torch device.
            n_action_steps: Override of how many chunk actions run before the next query.
        """
        super().__init__(checkpoint, cameras, device, n_action_steps)
        self.n_obs_steps = int(getattr(self.policy.config, "n_obs_steps", 1))
        # Diffusion conditions on an observation history; the others on the current frame.
        self.stack_time = self.policy.config.type == "diffusion"
        # Diffusion and SmolVLA sample noise in every query; ACT at eval time does not.
        self.stochastic = self.policy.config.type != "act"
        self.action_queues: dict[int, deque] = {}
        self.histories: dict[int, deque] = {}
        self.episode_seeds: dict[int, int] = {}
        self.query_counts: dict[int, int] = {}
        self.policy_seconds = 0.0
        self.n_queries = 0
        self.n_env_steps = 0

    def reset_slot(self, slot: int, seed: int = 0) -> None:
        """Forget one slot's actions and observations (a new episode starts there).

        Args:
            slot: Env slot index.
            seed: Scene seed of the episode starting here; with the query count it fixes the
                policy's sampling noise, so the episode does not depend on its slot or its batch.
        """
        self.action_queues[slot] = deque()
        self.histories[slot] = deque(maxlen=self.n_obs_steps)
        self.episode_seeds[slot] = int(seed)
        self.query_counts[slot] = 0

    def reset_timing(self) -> None:
        """Zero the latency counters."""
        self.policy_seconds, self.n_queries, self.n_env_steps = 0.0, 0, 0

    def _batch_of(self, observations: Sequence[dict[str, np.ndarray]]) -> dict[str, Any]:
        """Stacked, un-normalised model input for several observations.

        Args:
            observations: Env observations, one per row.
        """
        batch: dict[str, Any] = {
            "observation.state": torch.from_numpy(
                np.stack([imitation_state(o["state"]) for o in observations])
            )
        }

        for camera in self.cameras:
            images = np.stack([o[camera] for o in observations])
            batch[f"{IMAGE_PREFIX}{camera}"] = (
                torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
            )

        batch["task"] = [self.task] * len(observations)
        return batch

    def _query(self, slots: list[int]) -> torch.Tensor:
        """One forward pass for `slots`; returns (len(slots), n_action_steps, 4) un-normalised.

        Args:
            slots: Slots with an empty action deque; their histories are non-empty.
        """
        slices = []

        for age in range(self.n_obs_steps):
            slices.append(self.preprocessor(self._batch_of([self.histories[s][age] for s in slots])))

        if self.stack_time:
            batch = {
                k: torch.stack([s[k] for s in slices], dim=1)
                for k, v in slices[0].items()
                if isinstance(v, torch.Tensor)
            }
        else:
            batch = slices[0]

        rows = []
        # One forward per episode, with cuDNN pinned to deterministic kernels: the result then does
        # not depend on which other episodes share the batch, so the worker count cannot change
        # an episode. (A batched forward differs in the last float bits, and a closed-loop
        # rollout amplifies that.)
        flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

        try:
            for row, slot in enumerate(slots):
                single = {k: v[row : row + 1] if isinstance(v, torch.Tensor) else v
                          for k, v in batch.items()}  # fmt: skip

                if not self.stochastic:
                    rows.append(self.policy.predict_action_chunk(single)[:, : self.n_action_steps])
                    continue

                # Sampling noise is drawn from the episode's own RNG state (seed, query count).
                seed = (self.episode_seeds[slot] * 1_000_003 + self.query_counts[slot]) * EVAL_SALT
                self.query_counts[slot] += 1
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(seed % (2**63))
                    rows.append(self.policy.predict_action_chunk(single)[:, : self.n_action_steps])
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags

        return self.postprocessor(torch.cat(rows))

    @torch.no_grad()
    def act_batch(self, observations: dict[int, dict[str, np.ndarray]]) -> dict[int, np.ndarray]:
        """Next action for every given slot; refills the deques of slots that ran dry in one batch.

        Args:
            observations: Slot index to its current env observation.

        Returns:
            Slot index to (4,) float32 action.
        """

        for slot, observation in observations.items():
            history = self.histories[slot]

            if not history:
                history.extend([observation] * self.n_obs_steps)
            else:
                history.append(observation)

        dry = [s for s in observations if not self.action_queues[s]]

        if dry:
            torch.cuda.synchronize()
            start = time.perf_counter()
            chunk = self._query(dry).detach().cpu().numpy()[..., :4].astype(np.float32)
            torch.cuda.synchronize()
            self.policy_seconds += time.perf_counter() - start
            self.n_queries += 1

            for row, slot in enumerate(dry):
                self.action_queues[slot].extend(chunk[row])

        self.n_env_steps += len(observations)
        return {slot: self.action_queues[slot].popleft() for slot in observations}


def run_batched_episodes(
    workers: EnvWorkers, policy: BatchedChunkPolicy,
    jobs: Sequence[tuple[int, dict[str, Any] | None]], n_videos: int,
) -> list[dict[str, Any]]:  # fmt: skip
    """Run every job once over the worker slots; a finished slot takes the next job at once.

    Args:
        workers: Started env workers.
        policy: Policy under test; its slots are the worker indices.
        jobs: (seed, snapshot or None) per episode; results keep this order.
        n_videos: The first `n_videos` jobs keep their frames.

    Returns:
        Per-episode metrics dicts (see `imitation_sim_workers.advance_env`), in job order.
    """
    pending = deque(range(len(jobs)))
    running: dict[int, int] = {}
    observations: dict[int, Any] = {}
    results: list[Any] = [None] * len(jobs)

    while pending or running:
        starts = {}

        for slot in range(len(workers)):
            if slot not in running and pending:
                job = pending.popleft()
                running[slot] = job
                seed, snapshot = jobs[job]
                starts[slot] = (seed, snapshot, job < n_videos)

        for slot, observation in workers.reset(starts).items():
            policy.reset_slot(slot, jobs[running[slot]][0])
            observations[slot] = observation

        actions = policy.act_batch({slot: observations[slot] for slot in running})

        for slot, (observation, result) in workers.step(actions).items():
            observations[slot] = observation

            if result is not None:
                job = running.pop(slot)
                result["seed"] = int(jobs[job][0])
                results[job] = result

    return results


def episode_rows(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One flat, frame-free row per episode: seed, flags, success at 5, 10 and 15 mm, final xy error.

    Args:
        episodes: Per-episode metrics from `run_batched_episodes`.
    """
    return [
        {
            "seed": e["seed"],
            **{name: bool(e[name]) for name in FLAG_METRICS},
            "success_5mm": bool(e["success_at_mm"][5]),
            "success_10mm": bool(e["success_at_mm"][10]),
            "success_15mm": bool(e["success_at_mm"][15]),
            "xy_err_mm": float(e["xy_err_mm"]),
            "episode_len": int(e["episode_len"]),
        }
        for e in episodes
    ]


def summarize_with_intervals(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """`summarize_episodes` plus a Wilson 95 % interval on every flag rate.

    Args:
        episodes: Per-episode metrics from `run_batched_episodes`.
    """
    summary = summarize_episodes(episodes)
    n = len(episodes)

    for name in FLAG_METRICS:
        low, high = wilson_interval(int(round(summary[f"{name}_rate"] * n)), n)
        summary[f"{name}_rate_ci_low"], summary[f"{name}_rate_ci_high"] = low, high

    return summary


def evaluate_episodes(
    policy: BatchedChunkPolicy, randomization: str,
    jobs: Sequence[tuple[int, dict[str, Any] | None]], cameras: list[str], image_size: int,
    max_workers: int, n_videos: int, video_path: Path | None, rng_seed: int,
    task: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """Run `jobs` with fresh env workers; deterministic given `rng_seed`.

    The torch RNG is forked and re-seeded, so training is not disturbed. Diffusion and SmolVLA
    sample noise, drawn per episode from the episode's own seed (`BatchedChunkPolicy.reset_slot`),
    so every episode is repeatable whatever the worker count or batch.

    Args:
        policy: Loaded batched policy.
        randomization: Preset name of the env (configs/randomization).
        jobs: (seed, snapshot or None) per episode.
        cameras: Camera names; must match the training dataset.
        image_size: Square camera side [px]; must match the training dataset.
        max_workers: Upper bound of env workers; lowered when RAM is short.
        n_videos: Number of leading episodes recorded.
        video_path: Where the first recorded episode is written (the others get `_<i>` before the
            suffix); None writes no file.
        rng_seed: Seed of the torch RNG during the eval.
        task: TaskConfig fields of the training demos (limiter, autoretreat); see `make_eval_env`.

    Returns:
        (per-episode metrics in job order, {"n_workers", "timing", "video", "videos"}); timing has wall_s,
        policy_ms_per_step, wall_ms_per_env_step, startup_s, n_env_steps.
    """
    n_workers = min(affordable_workers(max_workers), len(jobs))
    start = time.perf_counter()
    workers = EnvWorkers(n_workers, randomization, cameras, image_size, task)
    startup_s = time.perf_counter() - start
    policy.reset_timing()
    start = time.perf_counter()

    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(rng_seed)
            policy.policy.reset()
            episodes = run_batched_episodes(workers, policy, jobs, n_videos)
    finally:
        workers.close()

    wall_s = time.perf_counter() - start
    videos = []

    for index, episode in enumerate(episodes[:n_videos]):
        if video_path is None or episode["frames"] is None:
            break

        path = video_path if index == 0 else video_path.with_stem(f"{video_path.stem}_{index}")
        save_video(episode["frames"], path)
        videos.append(str(path))

    steps = max(policy.n_env_steps, 1)
    meta = {
        "n_workers": n_workers,
        "video": videos[0] if videos else None,
        "videos": videos,
        "timing": {
            "wall_s": wall_s,
            "startup_s": startup_s,
            "n_env_steps": policy.n_env_steps,
            "policy_ms_per_step": 1000 * policy.policy_seconds / steps,
            "policy_ms_per_query": 1000 * policy.policy_seconds / max(policy.n_queries, 1),
            "wall_ms_per_env_step": 1000 * wall_s / steps,
        },
    }
    return episodes, meta


def evaluate_jobs(
    policy: BatchedChunkPolicy, randomization: str,
    jobs: Sequence[tuple[int, dict[str, Any] | None]], cameras: list[str], image_size: int,
    max_workers: int, n_videos: int, video_path: Path | None, rng_seed: int,
    task: dict[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """`evaluate_episodes` plus the summary.

    Args:
        policy: Loaded batched policy.
        randomization: Preset name of the env (configs/randomization).
        jobs: (seed, snapshot or None) per episode.
        cameras: Camera names; must match the training dataset.
        image_size: Square camera side [px]; must match the training dataset.
        max_workers: Upper bound of env workers; lowered when RAM is short.
        n_videos: Number of leading episodes recorded (at most one file is written).
        video_path: Where the first recorded episode is written; None writes no file.
        rng_seed: Seed of the torch RNG during the eval.
        task: TaskConfig fields of the training demos (limiter, autoretreat); see `make_eval_env`.

    Returns:
        {"summary", "episodes" (one `episode_rows` row each), "n_workers", "timing", "video",
        "videos"}.
    """
    episodes, meta = evaluate_episodes(
        policy, randomization, jobs, cameras, image_size, max_workers, n_videos, video_path,
        rng_seed, task,
    )  # fmt: skip
    return {
        "summary": summarize_with_intervals(episodes), "episodes": episode_rows(episodes), **meta,
    }  # fmt: skip


def build_selection_mix(
    mix: Sequence[dict[str, Any]], task: dict[str, Any] | None, root: Path | None = None
) -> list[dict[str, Any]]:  # fmt: skip
    """Turn the config mix into fixed job lists, once per run (so every eval sees the same starts).

    A fresh-start entry has `seed_first` and `n`: seeds seed_first ... + n - 1 on its preset.
    A snapshot entry has `snapshots` (failure buffer path), `n` and `skip`: held-out entries,
    in the final eval's permutation order but after its first `skip`, so the two evals share no
    start; unreachable snapshots are dropped (`rl.reachability`) before the first `n` are kept.
    Snapshot episodes run with `fresh_budget=True` (`sim_workers`).

    An entry with `scene` runs in that scene of the dataset (`<root>/scenes/<scene>/task.json` and
    `scene.json`: step budget, success tolerance, camera mapping); an entry without it uses `task`.

    Args:
        mix: Config entries: name, randomization, n, and seed_first or snapshots (+ skip), and
            optionally scene.
        task: TaskConfig fields of the training demos; sets the hand clamp of the reachability check.
        root: Dataset directory, needed by entries with `scene`.

    Returns:
        One dict per entry: name, randomization, jobs, n_dropped (snapshot entries only), task
        (the scene's eval task or None).
    """
    built = []

    for entry in mix:
        scene_task = (
            read_eval_task(Path(root) / "scenes" / entry["scene"]) if "scene" in entry else None
        )

        if "snapshots" not in entry:
            jobs = [(int(entry["seed_first"]) + i, None) for i in range(int(entry["n"]))]
            built.append({"name": entry["name"], "randomization": entry["randomization"],
                          "jobs": jobs, "n_dropped": 0, "task": scene_task})  # fmt: skip
            continue

        entries = load_failure_entries(entry["snapshots"], "held_out")
        order = np.random.default_rng(0).permutation(len(entries))[int(entry["skip"]) :]
        env = AdamUPickPlaceEnv(task_from_stored(split_scene(task)[0]), Randomization())
        jobs, dropped = [], 0

        for index in order:
            if len(jobs) == int(entry["n"]):
                break

            if unreachable_reason(env, entries[index]["snapshot"]) is not None:
                dropped += 1
                continue

            jobs.append((int(entries[index]["seed"]), entries[index]["snapshot"]))

        env.close()
        built.append({"name": entry["name"], "randomization": entry["randomization"],
                      "jobs": jobs, "n_dropped": dropped, "task": scene_task})  # fmt: skip

    return built


def mixed_selection_eval(
    checkpoint: Path, mix: list[dict[str, Any]], cameras: list[str], image_size: int,
    max_workers: int, video_path: Path | None, task: dict[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The in-training eval over a mix of start types; the pooled summary picks the checkpoint.

    Args:
        checkpoint: `<step>/pretrained_model` directory just saved.
        mix: Output of `build_selection_mix`.
        cameras: Camera names of the dataset.
        image_size: Image side of the dataset [px].
        max_workers: Upper bound of env workers per start type (types run one after another).
        video_path: Where the first episode of the first start type is written; None for none.
        task: TaskConfig fields of the training demos (`imitation.dataset.read_task`).

    Returns:
        evaluate_jobs-style dict (pooled over every start type) plus "by_type": name to the same.
    """
    policy = BatchedChunkPolicy(checkpoint, cameras)
    pooled: list[dict[str, Any]] = []
    by_type: dict[str, dict[str, Any]] = {}
    timing: dict[str, float] = {}
    n_workers = 0

    try:
        for index, part in enumerate(mix):
            video = video_path if index == 0 else None
            first_seed = int(part["jobs"][0][0])
            episodes, meta = evaluate_episodes(
                policy, part["randomization"], part["jobs"], cameras, image_size, max_workers,
                1 if video else 0, video, first_seed, part.get("task") or task,
            )  # fmt: skip
            by_type[part["name"]] = {
                "summary": summarize_with_intervals(episodes), "episodes": episode_rows(episodes),
                **meta,
            }  # fmt: skip
            pooled += episodes
            n_workers = max(n_workers, meta["n_workers"])

            for key in ("wall_s", "startup_s", "n_env_steps"):
                timing[key] = timing.get(key, 0.0) + meta["timing"][key]
    finally:
        del policy
        torch.cuda.empty_cache()

    steps = max(timing["n_env_steps"], 1)
    timing["policy_ms_per_step"] = (
        sum(r["timing"]["policy_ms_per_step"] * r["timing"]["n_env_steps"] for r in by_type.values())
        / steps
    )
    timing["wall_ms_per_env_step"] = 1000 * timing["wall_s"] / steps
    first_video = next((r["video"] for r in by_type.values() if r["video"]), None)
    return {
        "summary": summarize_with_intervals(pooled), "episodes": episode_rows(pooled),
        "n_workers": n_workers, "video": first_video, "videos": [first_video] if first_video else [], "timing": timing, "by_type": by_type,
    }  # fmt: skip


def selection_eval(
    checkpoint: Path, randomization: str, n_episodes: int, cameras: list[str], image_size: int,
    max_workers: int, video_path: Path | None, task: dict[str, Any] | None = None,
    first_seed: int = SELECTION_FIRST_SEED, n_videos: int = 1,
) -> dict[str, Any]:  # fmt: skip
    """The in-training eval: n episodes on fixed seeds.

    Args:
        checkpoint: `<step>/pretrained_model` directory just saved.
        randomization: Preset name (the one the demos used: "collector").
        n_episodes: Episodes; seeds first_seed ... + n - 1.
        cameras: Camera names of the dataset.
        image_size: Image side of the dataset [px].
        max_workers: Upper bound of env workers.
        video_path: Where one episode video goes; None for none.
        task: TaskConfig fields of the training demos (`imitation.scene.read_eval_task`).
        first_seed: Seed of the first episode.
        n_videos: Leading episodes recorded when `video_path` is given.
    """
    policy = BatchedChunkPolicy(checkpoint, cameras)
    jobs = [(first_seed + i, None) for i in range(n_episodes)]

    try:
        return evaluate_jobs(
            policy, randomization, jobs, cameras, image_size, max_workers,
            n_videos if video_path else 0, video_path, first_seed, task,
        )  # fmt: skip
    finally:
        del policy
        torch.cuda.empty_cache()


def final_evaluation(
    checkpoint: Path, cameras: list[str], image_size: int, first_seeds: dict[str, int],
    n_episodes: int, snapshot_file: str | None, recovery_randomization: str,
    recovery_max: int, max_workers: int, n_videos: int, out_dir: Path,
    n_action_steps: int | None = None, task: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Final eval: n episodes per randomization preset, plus the recovery test.

    Args:
        checkpoint: `pretrained_model` directory to test.
        cameras: Camera names; must match the training dataset.
        image_size: Square camera side [px]; must match the training dataset.
        first_seeds: Preset name to its first seed (seeds are first ... first + n - 1).
        n_episodes: Episodes per preset.
        snapshot_file: Failure buffer pickle (see failure_states.save_failure_buffer); its
            "held_out" entries are the recovery starts. Missing file: the test is skipped.
        recovery_randomization: Preset of the env that runs the recovery episodes.
        recovery_max: Most held-out entries used (a fixed-seed sample, so the set is repeatable).
        max_workers: Upper bound of env workers.
        n_videos: 1 writes the first episode of each set as a video; 0 none.
        out_dir: Directory for the videos.
        n_action_steps: Override of the executed chunk length.
        task: TaskConfig fields of the training demos (`imitation.dataset.read_task`).

    Returns:
        Set name ("collector", "heavy", "recovery") to evaluate_jobs' dict, or {"skipped": why}.
    """
    results: dict[str, dict[str, Any]] = {}
    policy = BatchedChunkPolicy(checkpoint, cameras, n_action_steps=n_action_steps)

    try:
        for preset, first_seed in first_seeds.items():
            jobs = [(first_seed + i, None) for i in range(n_episodes)]
            video = out_dir / f"{preset}.mp4" if n_videos else None
            results[preset] = evaluate_jobs(
                policy,
                preset,
                jobs,
                cameras,
                image_size,
                max_workers,
                n_videos,
                video,
                first_seed,
                task,
            )

        if not snapshot_file or not Path(snapshot_file).exists():
            results["recovery"] = {"skipped": f"snapshot file missing: {snapshot_file}"}
            return results

        entries = load_failure_entries(snapshot_file, "held_out")

        if not entries:
            results["recovery"] = {"skipped": "no held-out entries"}
            return results

        picks = np.random.default_rng(0).permutation(len(entries))[:recovery_max]
        jobs = [(int(entries[i]["seed"]), entries[i]["snapshot"]) for i in sorted(picks)]
        video = out_dir / "recovery.mp4" if n_videos else None
        results["recovery"] = evaluate_jobs(
            policy, recovery_randomization, jobs, cameras, image_size, max_workers,
            n_videos, video, 0, task,
        )  # fmt: skip
    finally:
        del policy
        torch.cuda.empty_cache()

    return results


def summary_metrics(prefix: str, summary: dict[str, float]) -> dict[str, float]:
    """W&B-ready task metrics of one `summarize_with_intervals` summary (no timing).

    Args:
        prefix: Key prefix, e.g. "sim" or "eval".
        summary: Output of `summarize_with_intervals`.
    """
    metrics = {f"{prefix}/{k}": v for k, v in summary.items() if k.startswith("success_")}

    for name in FLAG_METRICS:
        metrics[f"{prefix}/{name}"] = summary[f"{name}_rate"]
        metrics[f"{prefix}/{name}_ci_low"] = summary[f"{name}_rate_ci_low"]
        metrics[f"{prefix}/{name}_ci_high"] = summary[f"{name}_rate_ci_high"]

    metrics[f"{prefix}/xy_err_mm"] = summary["mean_xy_err_mm"]
    metrics[f"{prefix}/tilt_deg"] = summary["mean_tilt_deg"]
    metrics[f"{prefix}/episode_len"] = summary["mean_episode_len"]
    metrics[f"{prefix}/n_episodes"] = summary["n_episodes"]
    return metrics


def sim_metrics(prefix: str, result: dict[str, Any]) -> dict[str, float]:
    """Flat W&B-ready metrics of one eval.

    Args:
        prefix: Key prefix, e.g. "sim" or "final/heavy".
        result: One `evaluate_jobs` result.
    """
    timing = result["timing"]
    metrics = summary_metrics(prefix, result["summary"])
    metrics[f"{prefix}/n_workers"] = result["n_workers"]
    metrics[f"{prefix}/eval_wall_s"] = timing["wall_s"]
    metrics[f"{prefix}/ms_per_step"] = timing["policy_ms_per_step"]
    metrics[f"{prefix}/wall_ms_per_env_step"] = timing["wall_ms_per_env_step"]
    return metrics
