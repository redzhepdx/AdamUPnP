"""Train ACT, Diffusion Policy or SmolVLA with LeRobot's own training loop, logged to W&B.

LeRobot tracks runs with Trackio and keeps every checkpoint. This module keeps its loop
(`lerobot.scripts.lerobot_train.train`) and swaps two hooks around it:
  * the Trackio logger becomes `WandbLogger`, which runs a closed-loop simulation eval of every
    new checkpoint (logged under `sim/`) and keeps only the last and the best checkpoint
    (best = highest `sim.select_by` metrics in order, default success_2mm; ties -> lower val loss
    on the held-out episodes), and can stop the run early when no metric improves any more;
  * dataset creation picks the split's episodes and recomputes the state/action normalisation
    statistics from them, so an n-demo run never sees statistics of demos it was not given.
"""

import json
import os
import shutil
import statistics
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
from lerobot.scripts import lerobot_train
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.imitation.dataset import read_splits, subset_stats
from adamu_pnp.imitation.scene import read_eval_task, read_scene
from adamu_pnp.imitation.sim_eval import (
    SELECTION_FIRST_SEED,
    build_selection_mix,
    dataset_camera_spec,
    final_evaluation,
    mixed_selection_eval,
    selection_eval,
    sim_metrics,
)
from adamu_pnp.lazy import lazy_import
from adamu_pnp.paths import wandb_dir

wandb = lazy_import("wandb")

SUMMARY_FILE = "run_summary.json"
STATE_FILE = "run_state.json"
STAGING_PREFIX = ".tmp_"
DEFAULT_SELECT_BY = ("success_2mm",)
KEEP_RESUME_CHECKPOINTS = 5


def list_checkpoints(output_dir: Path) -> dict[int, Path]:
    """Complete checkpoints of a run, by step; staging dirs and half-written dirs are skipped.

    Args:
        output_dir: Run directory; checkpoints live in `<output_dir>/checkpoints/<step>`.
    """
    found = {}
    root = output_dir / "checkpoints"

    if not root.is_dir():
        return found

    for child in root.iterdir():
        if child.name.isdigit() and (child / "training_state" / "training_step.json").is_file():
            found[int(child.name)] = child

    return found


def _fsync_tree(root: Path) -> None:
    """Flush every file under `root` and every directory in it to disk.

    Args:
        root: Directory to flush.
    """

    for current, dirs, files in os.walk(root):
        for name in files:
            descriptor = os.open(Path(current) / name, os.O_RDONLY)
            os.fsync(descriptor)
            os.close(descriptor)

        descriptor = os.open(current, os.O_RDONLY)
        os.fsync(descriptor)
        os.close(descriptor)


def _atomic_save_checkpoint(
    original: Callable[..., None], checkpoint_dir: Path, **kwargs: object
) -> None:
    """LeRobot's `save_checkpoint` into a staging dir, flushed, then renamed to its final name.

    A kill during the write leaves only a `.tmp_<step>` dir; the previous checkpoints stay valid
    and the final name never holds a half-written checkpoint.

    Args:
        original: LeRobot's own `save_checkpoint`.
        checkpoint_dir: Final checkpoint directory `<run>/checkpoints/<step>`.
        **kwargs: The remaining `save_checkpoint` arguments.
    """
    staging = checkpoint_dir.with_name(f"{STAGING_PREFIX}{checkpoint_dir.name}")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    original(checkpoint_dir=staging, **kwargs)
    _fsync_tree(staging)
    os.rename(staging, checkpoint_dir)
    descriptor = os.open(checkpoint_dir.parent, os.O_RDONLY)
    os.fsync(descriptor)
    os.close(descriptor)


class EarlyStop(Exception):
    """Raised by the logger after a checkpoint's eval when the early-stop rule fires."""


class WandbLogger:
    """Stand-in for LeRobot's TrackioLogger: same four methods, W&B backend, checkpoint pruning."""

    def __init__(
        self, train_cfg: Any, wandb_cfg: DictConfig, run_name: str, group: str,
        sim: dict[str, Any] | None = None, run: dict[str, Any] | None = None,
    ) -> None:  # fmt: skip
        """Start the W&B run.

        Args:
            train_cfg: LeRobot TrainPipelineConfig of the run; stored as the W&B config.
            wandb_cfg: Hydra `wandb` node with `project`, `mode` and optional `entity`.
            run_name: W&B run name.
            group: W&B group.
            sim: In-training sim eval settings (n_episodes, randomization, n_workers, cameras,
                image_size, video_dir, first_seed, n_videos, select_by, early_stop); None turns the
                sim eval off. `select_by` lists sim metric names ranked in order for the best
                checkpoint; `early_stop` ({"metrics": [...], "patience": n}) stops the run when
                none of the metrics beat its best so far for `patience` evals in a row.
            run: Run bookkeeping: `output_dir`, `eval_every` (steps between sim evals), `steps`
                (total) and `wandb_run_id` (None = new W&B id). A W&B run with that id is resumed;
                the eval history in `<output_dir>/run_state.json` is reloaded.
        """
        run = run or {}
        self.output_dir = Path(run["output_dir"]) if run.get("output_dir") else None
        self.eval_every = int(run.get("eval_every") or 0)
        self.total_steps = int(run.get("steps") or 0)
        self.run = wandb.init(
            id=run.get("wandb_run_id"),
            resume="allow" if run.get("wandb_run_id") else None,
            dir=wandb_dir(),
            project=wandb_cfg.project,
            entity=wandb_cfg.get("entity"),
            mode=wandb_cfg.mode,
            name=run_name,
            group=group,
            job_type="train_il",
            config=train_cfg.to_dict(),
        )

        if sim is not None:
            # The scene seeds (and snapshot source seeds) every in-training eval episode runs on.
            parts = sim["mix_jobs"] or [
                {
                    "name": "all",
                    "jobs": [(SELECTION_FIRST_SEED + i, None) for i in range(sim["n_episodes"])],
                }
            ]
            self.run.config.update(
                {"eval_seeds": {p["name"]: [int(j[0]) for j in p["jobs"]] for p in parts}}
            )

        self.history: list[dict[str, float]] = []
        self.val_loss_by_step: dict[int, float] = {}
        self.best_step: int | None = None
        self.last_step: int | None = None
        self.kept: dict[int, Path] = {}
        self.sim = sim
        self.sim_by_step: dict[int, dict[str, float]] = {}
        self.select_by = list((sim or {}).get("select_by") or DEFAULT_SELECT_BY)
        self.early_stop = (sim or {}).get("early_stop")
        self.metric_best: dict[str, float] = {}
        self.evals_without_gain = 0
        self.last_eval_step: int | None = None
        self.pending_eval: int | None = None
        self._recover()

    def _is_eval_step(self, step: int) -> bool:
        """True when the checkpoint of `step` gets a sim eval: every `eval_every` steps and the last.

        Args:
            step: Optimizer step of a checkpoint.
        """
        return self.eval_every <= 0 or step % self.eval_every == 0 or step == self.total_steps

    def _recover(self) -> None:
        """Reload the checkpoint list and eval history of an earlier attempt of this run, if any."""

        if self.output_dir is None:
            return

        self.kept = list_checkpoints(self.output_dir)
        state_path = self.output_dir / STATE_FILE

        if not self.kept or not state_path.is_file():
            return

        state = json.loads(state_path.read_text())
        self.best_step = state["best_step"]
        self.last_eval_step = state["last_eval_step"]
        self.metric_best = state["metric_best"]
        self.evals_without_gain = state["evals_without_gain"]
        self.sim_by_step = {int(k): v for k, v in state["sim_by_step"].items()}
        self.val_loss_by_step = {int(k): v for k, v in state["val_loss_by_step"].items()}
        self.last_step = max(self.kept)
        newest = self.last_step

        # The attempt died inside the sim eval of its newest checkpoint: run that eval first.
        if self.sim is not None and self._is_eval_step(newest) and newest not in self.sim_by_step:
            self.pending_eval = newest

    def _save_state(self) -> None:
        """Write the eval history next to the checkpoints (atomic replace)."""

        if self.output_dir is None:
            return

        state = {
            "best_step": self.best_step,
            "last_eval_step": self.last_eval_step,
            "metric_best": self.metric_best,
            "evals_without_gain": self.evals_without_gain,
            "sim_by_step": self.sim_by_step,
            "val_loss_by_step": self.val_loss_by_step,
        }
        staging = self.output_dir / f"{STATE_FILE}.tmp"
        staging.write_text(json.dumps(state))
        os.replace(staging, self.output_dir / STATE_FILE)

    def run_pending_eval(self) -> None:
        """Sim-eval the checkpoint whose eval an earlier attempt did not finish (resume only).

        Raises:
            EarlyStop: When that eval makes the early-stop rule fire.
        """

        if self.pending_eval is None:
            return

        step, self.pending_eval = self.pending_eval, None
        self._evaluate_and_prune(step)

    def log_dict(self, d: dict, step: int | None = None, mode: str = "train", **_: Any) -> None:
        """Log scalar metrics as `<mode>/<key>`; the val loss also feeds best-checkpoint choice.

        Args:
            d: Metric name to value; non-scalars are skipped.
            step: Optimizer step.
            mode: "train" or "eval" (eval = held-out-episode loss).
            **_: Ignored LeRobot arguments (custom_step_key).
        """
        scalars = {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}
        self.run_pending_eval()

        if mode == "eval" and "eval_loss" in scalars:
            self.val_loss_by_step[step] = scalars["eval_loss"]
            self.run.log({"val/loss": scalars["eval_loss"]}, step=step)
            return

        if mode == "train":
            self.history.append({"step": step, **scalars})

        self.run.log({f"{mode}/{k}": v for k, v in scalars.items()}, step=step)

    def log_video(self, video_path: str, step: int, mode: str = "train") -> None:
        """No-op: IL runs log no videos during training; the eval runner owns them.

        Args:
            video_path: Ignored.
            step: Ignored.
            mode: Ignored.
        """

    def log_policy(self, checkpoint_dir: Path) -> None:
        """Register a new checkpoint: sim-eval it on eval steps, then prune the old ones.

        Called by LeRobot right after it saves `checkpoint_dir`, and after that step's val loss.
        Best = highest `select_by` metrics in order; ties go to the lower val loss. Without a
        sim eval the val loss alone decides.

        Args:
            checkpoint_dir: The checkpoint just written, named by its step.

        Raises:
            EarlyStop: After the pruning, when the early-stop rule fires.
        """
        self.run_pending_eval()
        step = int(checkpoint_dir.name)
        self.kept[step] = checkpoint_dir
        self.last_step = step
        self._evaluate_and_prune(step)

    def _evaluate_and_prune(self, step: int) -> None:
        """Sim-eval the checkpoint of `step` if it is an eval step, then apply the retention rule.

        Retention keeps the newest `KEEP_RESUME_CHECKPOINTS` checkpoints (the resume points), the
        last evaluated one and the best one; the rest are deleted. The new checkpoint is complete
        before any older one goes.

        Args:
            step: Optimizer step of a kept checkpoint.

        Raises:
            EarlyStop: After the pruning, when the early-stop rule fires.
        """
        evaluated = self.sim is not None and self._is_eval_step(step)

        if evaluated:
            self._run_sim_eval(step, self.kept[step])

        if self.sim is None or evaluated:
            self.last_eval_step = step

            if self.best_step is None or self._score(step) > self._score(self.best_step):
                self.best_step = step

        keep = {self.best_step, self.last_eval_step, *sorted(self.kept)[-KEEP_RESUME_CHECKPOINTS:]}

        for old_step in list(self.kept):
            if old_step not in keep:
                shutil.rmtree(self.kept.pop(old_step), ignore_errors=True)

        stop = evaluated and self._should_stop(step)
        self._save_state()

        if stop:
            raise EarlyStop(f"no gain in {self.early_stop['patience']} evals, stopped at {step}")

    def _score(self, step: int) -> tuple[float, ...]:
        """Ranking key of a checkpoint: its `select_by` metrics, then -val loss; bigger is better.

        Args:
            step: Optimizer step of a kept checkpoint.
        """
        metrics = self.sim_by_step.get(step, {})
        ranked = tuple(metrics.get(f"sim/{name}", 0.0) for name in self.select_by)
        return (*ranked, -self.val_loss_by_step.get(step, float("inf")))

    def _should_stop(self, step: int) -> bool:
        """Update the running best of every early-stop metric; True after `patience` evals in a row
        where none of them rose above its best so far.

        Args:
            step: Optimizer step of the checkpoint just evaluated.
        """

        if not self.early_stop:
            return False

        gained = False

        for name in self.early_stop["metrics"]:
            value = self.sim_by_step[step][f"sim/{name}"]

            if value > self.metric_best.get(name, float("-inf")):
                self.metric_best[name] = value
                gained = True

        self.evals_without_gain = 0 if gained else self.evals_without_gain + 1
        return self.evals_without_gain >= int(self.early_stop["patience"])

    def _run_sim_eval(self, step: int, checkpoint_dir: Path) -> None:
        """Closed-loop eval of one checkpoint on the fixed selection seeds; log it under `sim/`.

        Args:
            step: Optimizer step of the checkpoint.
            checkpoint_dir: Its step directory (holds `pretrained_model`).
        """
        sim = self.sim
        video_path = Path(sim["video_dir"]) / f"step_{step}.mp4" if sim["n_videos"] else None

        if sim["mix_jobs"]:
            result = mixed_selection_eval(
                checkpoint_dir / "pretrained_model", sim["mix_jobs"], sim["cameras"],
                sim["image_size"], sim["n_workers"], video_path, sim["task"],
            )  # fmt: skip
        else:
            result = selection_eval(
                checkpoint_dir / "pretrained_model", sim["randomization"], sim["n_episodes"],
                sim["cameras"], sim["image_size"], sim["n_workers"], video_path, sim["task"],
                sim.get("first_seed", SELECTION_FIRST_SEED), sim["n_videos"],
            )  # fmt: skip

        metrics = sim_metrics("sim", result)

        for name, part in result.get("by_type", {}).items():
            metrics.update(sim_metrics(f"sim/{name}", part))

        self.sim_by_step[step] = metrics
        self.run.log(metrics, step=step)

        self._log_episodes(step, result)

        for index, video in enumerate(result["videos"]):
            name = "sim/video" if index == 0 else f"sim/video_{index}"
            self.run.log({name: wandb.Video(video, format="mp4")}, step=step)

    def _log_episodes(self, step: int, result: dict[str, Any]) -> None:
        """Write the per-episode rows of an eval to `sim_eval/step_<step>.json` and log them as a table.

        Args:
            step: Optimizer step of the checkpoint.
            result: One eval result; its "episodes" holds one row per episode.
        """
        rows = result.get("episodes")

        if not rows:
            return

        path = Path(self.sim["video_dir"]) / f"step_{step}_episodes.json"
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as handle:
            json.dump(rows, handle)

        columns = list(rows[0])
        table = wandb.Table(columns=columns, data=[[row[c] for c in columns] for row in rows])
        self.run.log({"sim/episodes": table}, step=step)

    def finish(self) -> None:
        """No-op: LeRobot calls this when its loop ends; `close` ends the run after the final eval."""

    def close(self) -> None:
        """Close the W&B run."""
        self.run.finish()


def _make_wandb_logger(train_cfg: Any, holder: dict[str, Any], wandb_cfg: DictConfig) -> WandbLogger:
    """Replacement for `make_trackio_logger`; records the logger in `holder` for the summary.

    Args:
        train_cfg: LeRobot TrainPipelineConfig.
        holder: Dict that receives the logger under "logger".
        wandb_cfg: Hydra `wandb` node.
    """
    logger = WandbLogger(
        train_cfg, wandb_cfg, train_cfg.job_name, holder["group"], holder["sim"], holder["run"]
    )
    holder["logger"] = logger
    return logger


def _make_split_datasets(
    train_cfg: Any, original: Any, episodes: list[int], train_episodes: list[int]
) -> tuple[Any, Any]:
    """Replacement for `make_train_eval_datasets`: fixed episode list and subset statistics.

    Args:
        train_cfg: LeRobot TrainPipelineConfig.
        original: LeRobot's own `make_train_eval_datasets`.
        episodes: Train episodes followed by the val episodes.
        train_episodes: The train episodes alone (statistics are computed over these).
    """
    train_cfg.dataset.episodes = episodes
    train_dataset, eval_dataset = original(train_cfg)
    train_dataset.meta.stats.update(subset_stats(train_cfg.dataset.root, train_episodes))
    return train_dataset, eval_dataset


def _policy_overrides(policy: DictConfig) -> list[str]:
    """CLI flags `--policy.<key>=<value>` for every entry of the Hydra `policy` node.

    Args:
        policy: Mapping of LeRobot policy config fields; `type` or `path` pick the policy.
    """
    flags = []

    for key, value in policy.items():
        if isinstance(value, bool):
            text = str(value).lower()
        elif isinstance(value, (str, int, float)):
            text = str(value)
        else:
            text = json.dumps(OmegaConf.to_container(value))

        flags.append(f"--policy.{key}={text}")

    return flags


def _unique_dir(path: Path) -> Path:
    """`path`, or `path_2`, `path_3`, ... if it already exists (LeRobot refuses an existing dir).

    Args:
        path: Wanted output directory.
    """
    candidate, counter = path, 1

    while candidate.exists():
        counter += 1
        candidate = path.with_name(f"{path.name}_{counter}")

    return candidate


def _prepare_run_dir(output_dir: Path) -> Path | None:
    """Newest complete checkpoint to resume from, after removing leftovers of a killed attempt.

    A run dir without any complete checkpoint is deleted: LeRobot refuses an existing dir on a
    fresh start, and such a dir holds nothing worth keeping.

    Args:
        output_dir: Run directory; may not exist yet.
    """

    if not output_dir.exists():
        return None

    checkpoints = list_checkpoints(output_dir)

    if not checkpoints:
        shutil.rmtree(output_dir)
        return None

    for staging in (output_dir / "checkpoints").glob(f"{STAGING_PREFIX}*"):
        shutil.rmtree(staging, ignore_errors=True)

    return checkpoints[max(checkpoints)]


def throughput_summary(history: list[dict[str, float]]) -> dict[str, float]:
    """Steady-state speed from the logged windows, dropping the first (warm-up) one.

    Args:
        history: One dict per log window with step_s, samples_per_s, dataloading_s, gpu_mem_gb.
            Empty when the run was shorter than one log window; the summary is then empty.
    """

    if not history:
        return {}

    windows = history[1:] if len(history) > 1 else history
    step_s = statistics.median(w["step_s"] for w in windows)
    summary = {
        "steps_per_s": 1.0 / step_s,
        "samples_per_s": statistics.median(w["samples_per_s"] for w in windows),
        "dataloading_s": statistics.median(w["dataloading_s"] for w in windows),
        "n_windows": len(windows),
    }

    if "gpu_mem_gb" in windows[-1]:
        summary["gpu_mem_gb"] = windows[-1]["gpu_mem_gb"]

    return summary


def _eval_settings(cfg: DictConfig, root: Path, output_dir: Path) -> dict[str, Any]:
    """In-training sim eval settings: the config's eval node, the dataset's scene and task.

    The dataset's `scene.json` (randomization preset, camera key mapping) wins over
    `eval.randomization`.

    Args:
        cfg: Hydra config of the run.
        root: Dataset directory.
        output_dir: Run directory; videos and per-episode files go to `sim_eval/`.
    """
    cameras, image_size = dataset_camera_spec(root)
    task = read_eval_task(root)
    settings = OmegaConf.to_container(cfg.eval)
    mix = settings.get("mix")
    settings["randomization"] = read_scene(root).get("randomization", settings["randomization"])
    return {
        **settings,
        "mix_jobs": build_selection_mix(mix, task, root) if mix else None,
        "cameras": cameras,
        "image_size": image_size,
        "task": task,
        "video_dir": str(output_dir / "sim_eval"),
    }


def _run_final_eval(cfg: DictConfig, logger: WandbLogger, output_dir: Path) -> dict[str, Any]:
    """Final eval of the best checkpoint (collector, heavy, recovery); logged under `final/`.

    Args:
        cfg: Hydra config of the run; `cfg.final` holds the settings.
        logger: The run's logger, after training has ended.
        output_dir: Run directory; videos go to `final_eval/`.
    """

    if not cfg.final.enabled:
        return {}

    root = Path(cfg.dataset_root)
    cameras, image_size = dataset_camera_spec(root)
    best = logger.kept[logger.best_step] / "pretrained_model"
    results = final_evaluation(
        best, cameras, image_size, OmegaConf.to_container(cfg.final.first_seeds),
        cfg.final.n_episodes, cfg.final.snapshot_file, cfg.final.recovery_randomization,
        cfg.final.recovery_max, cfg.eval.n_workers, cfg.final.n_videos, output_dir / "final_eval",
        task=read_eval_task(root),
    )  # fmt: skip
    flat: dict[str, Any] = {}

    for name, result in results.items():
        if "skipped" in result:
            logger.run.summary[f"final/{name}/skipped"] = result["skipped"]
            continue

        flat.update(sim_metrics(f"final/{name}", result))

        if result["video"]:
            flat[f"final/{name}/video"] = wandb.Video(result["video"], format="mp4")

    logger.run.log(flat, step=logger.last_step)
    return {
        name: {k: v for k, v in result.items() if k != "frames"} for name, result in results.items()
    }


def run_training(cfg: DictConfig) -> dict[str, Any]:
    """Train one IL policy on a split of a LeRobotDataset and return where the checkpoints are.

    Args:
        cfg: Hydra config of runners/train_imitation.py (configs/train_imitation.yaml + configs/imitation/<model>.yaml + the preset).

    Returns:
        Dict with output_dir, last_checkpoint, best_checkpoint (paths to `pretrained_model`
        directories), run_name, and the throughput summary.
    """
    root = Path(cfg.dataset_root)
    splits = read_splits(root)
    n_demos = cfg.n_demos or len(splits["train"])
    train_episodes = splits["train"][:n_demos]
    val_episodes = splits["val"][: cfg.n_val]
    run_name = f"{cfg.model}_n{n_demos}{cfg.get('run_suffix', '')}"
    group = cfg.get("group") or f"il-{cfg.model}"
    output_dir = Path(cfg.run_dir) if cfg.run_dir else _unique_dir(Path(cfg.out_dir) / run_name)
    latest = _prepare_run_dir(output_dir)
    n_val = len(val_episodes)
    # LeRobot holds out ceil(len * eval_split) trailing episodes; x.5 makes that exactly n_val.
    eval_split = (n_val - 0.5) / (n_demos + n_val) if n_val else 0.0
    sim = None
    check_every = cfg.eval_every

    if cfg.eval.enabled:
        # Val loss and sim eval share one cadence; the last step is always one.
        check_every = max(1, round(cfg.eval.every_frac * cfg.steps))
        sim = _eval_settings(cfg, root, output_dir)

    resume_every = min(check_every, int(cfg.resume_every))
    common = [
        f"--dataset.root={root}",
        f"--output_dir={output_dir}",
        f"--num_workers={cfg.num_workers}",
        f"--prefetch_factor={cfg.prefetch_factor}",
        f"--log_freq={cfg.log_freq}",
        f"--save_freq={resume_every}",
        f"--eval_steps={check_every if n_val else 0}",
        "--trackio.enable=false",
        "--trackio.push_to_hub=false",
    ]

    if latest is not None:
        # The checkpoint's own train_config.json restores policy, optimizer, scheduler and step.
        flags = [
            f"--config_path={latest / 'pretrained_model' / 'train_config.json'}",
            "--resume=true",
            *common,
        ]
    else:
        flags = [
            f"--dataset.repo_id={cfg.repo_id}",
            f"--dataset.eval_split={eval_split}",
            f"--job_name={run_name}",
            f"--steps={cfg.steps}",
            f"--batch_size={cfg.batch_size}",
            f"--seed={cfg.seed}",
            "--policy.push_to_hub=false",
            "--save_checkpoint_to_hub=false",
            f"--policy.device={cfg.device}",
            *common,
            *_policy_overrides(cfg.policy),
        ]

        if cfg.rename_map:
            flags.append(f"--rename_map={json.dumps(OmegaConf.to_container(cfg.rename_map))}")

    sys.argv = ["lerobot-train", *flags]

    run = {
        "output_dir": output_dir,
        "eval_every": check_every,
        "steps": cfg.steps,
        "wandb_run_id": cfg.wandb_run_id,
    }
    holder: dict[str, Any] = {"group": group, "sim": sim, "run": run}
    lerobot_train.make_trackio_logger = partial(
        _make_wandb_logger, holder=holder, wandb_cfg=cfg.wandb
    )
    lerobot_train.save_checkpoint = partial(_atomic_save_checkpoint, lerobot_train.save_checkpoint)
    lerobot_train.make_train_eval_datasets = partial(
        _make_split_datasets,
        original=lerobot_train.make_train_eval_datasets,
        episodes=train_episodes + val_episodes,
        train_episodes=train_episodes,
    )
    torch.cuda.reset_peak_memory_stats()

    try:
        lerobot_train.train()
    except EarlyStop as stop:
        print(stop)

    logger = holder["logger"]
    final = _run_final_eval(cfg, logger, output_dir)
    logger.close()
    summary = {
        "run_name": run_name,
        "output_dir": str(output_dir),
        "last_checkpoint": str(logger.kept[logger.last_step] / "pretrained_model"),
        "best_checkpoint": str(logger.kept[logger.best_step] / "pretrained_model"),
        "best_step": logger.best_step,
        "val_loss_by_step": logger.val_loss_by_step,
        "sim_by_step": logger.sim_by_step,
        "final_eval": final,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "n_train_episodes": len(train_episodes),
        **throughput_summary(logger.history),
    }
    with open(output_dir / SUMMARY_FILE, "w") as handle:
        json.dump(summary, handle, indent=1)
    return summary
