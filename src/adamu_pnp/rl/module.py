"""Recurrent PPO as a LightningModule: one epoch is one rollout plus one PPO update (manual optimization).

`trainer.max_epochs` is the number of updates. Metrics are logged against `env_steps`. Checkpoints
(`last.ckpt`, one best by eval success) come from Lightning's ModelCheckpoint callbacks, which the
runner attaches.
"""

import dataclasses
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import lightning as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from adamu_pnp.lazy import lazy_import
from adamu_pnp.paths import MODELS
from adamu_pnp.rl.envs import (
    EPISODE_KEYS,
    edge_summary,
    episode_summary,
    make_vector_env,
)
from adamu_pnp.rl.evaluation import (
    evaluate_gru_policy,
    metrics_with_intervals,
    record_video,
)
from adamu_pnp.rl.policy import GruActorCritic
from adamu_pnp.rl.ppo import GruPPOConfig, RolloutCollector, ppo_update
from adamu_pnp.sim.env import REWARD_TERMS, AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

wandb = lazy_import("wandb")

POLICY_PREFIX = "model."


class _OneItemDataset(IterableDataset):
    """Yields a single dummy item, so one Lightning epoch is exactly one training_step."""

    def __iter__(self) -> Iterator[int]:
        yield 0


def probe_env_dims(task: TaskConfig, randomization: Randomization) -> tuple[int, int]:
    """(obs_dim, act_dim) read from a throwaway env's spaces.

    Args:
        task: Task definition.
        randomization: Perturbation ranges.
    """
    env = AdamUPickPlaceEnv(task, randomization)
    dims = (
        int(np.prod(env.observation_space.shape)),
        int(np.prod(env.action_space.shape)),
    )
    env.close()
    return dims


def extract_policy_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The GruActorCritic weights of a Lightning checkpoint, or the dict itself if it is bare.

    Args:
        checkpoint: Output of torch.load on a `.ckpt` or on a saved state dict.
    """
    state = checkpoint.get("state_dict", checkpoint)
    stripped = {k[len(POLICY_PREFIX) :]: v for k, v in state.items() if k.startswith(POLICY_PREFIX)}
    return stripped or state


def load_policy(path: str | Path, device: str | torch.device = "cpu") -> GruActorCritic:
    """Rebuild a trained policy (weights and observation statistics) from a Lightning checkpoint.

    Args:
        path: `.ckpt` written by GruPPOModule.
        device: Device for the returned model.

    Raises:
        KeyError: If the checkpoint lacks the `policy_meta` entry.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    meta = checkpoint["policy_meta"]
    model = GruActorCritic(meta["obs_dim"], meta["act_dim"], **meta["model"]).to(device)
    model.load_state_dict(extract_policy_state(checkpoint))
    return model.eval()


def scheduled_value(schedule: dict[str, float], env_steps: int) -> float:
    """Value of a linear step schedule: `start` before `begin_step`, `end` from `end_step` on.

    Args:
        schedule: {"start", "end", "begin_step", "end_step"}; steps are env steps over all envs,
            end_step >= begin_step.
        env_steps: Env steps done so far.
    """
    begin, end = float(schedule["begin_step"]), float(schedule["end_step"])
    progress = float(np.clip((env_steps - begin) / max(end - begin, 1.0), 0.0, 1.0))
    return float(schedule["start"] + progress * (schedule["end"] - schedule["start"]))


class GruPPOModule(pl.LightningModule):
    """Recurrent PPO agent; `training_step` collects one rollout and runs the PPO epochs."""

    def __init__(
        self,
        config: dict[str, Any],
        task_overrides: dict[str, Any],
        randomization: dict[str, Any],
        out_dir: str = str(MODELS / "rl"),
    ) -> None:
        """Build the policy; envs start on the first update.

        Args:
            config: GruPPOConfig fields (nested `model` and `eval` dicts included).
            task_overrides: TaskConfig fields (reward, penalties, p_start_held ...).
            randomization: Randomization fields (a preset).
            out_dir: Where the eval video is written.
        """
        super().__init__()
        self.automatic_optimization = False
        self.config = GruPPOConfig(**config)
        self.task = TaskConfig(**task_overrides)
        self.randomization = Randomization(**randomization)
        self.out_dir = Path(out_dir)
        self.obs_dim, self.act_dim = probe_env_dims(self.task, self.randomization)
        self.model = GruActorCritic(self.obs_dim, self.act_dim, **self.config.model)

        self.num_updates = self.config.total_steps // (self.config.rollout_len * self.config.n_envs)
        self.env_steps = 0
        self.eval_score = -1.0
        self.next_eval_step = 0
        self.collector: RolloutCollector | None = None
        self.scene_stage = 0
        self.scene_stage_starts = [0]  # env step at which each reached scene stage began
        self.scene_placed: deque[float] = deque(
            maxlen=int((self.config.scene_curriculum or {}).get("window", 200))
        )

        if self.config.rollout_len % self.config.chunk_len:
            raise ValueError("rollout_len must be a multiple of chunk_len")

    def train_dataloader(self) -> DataLoader:
        """One item per epoch."""
        return DataLoader(_OneItemDataset(), batch_size=None)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Adam over all policy weights (the observation statistics are buffers)."""
        return torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate, eps=1e-5)

    def on_fit_start(self) -> None:
        """Seed the RNGs and give W&B an env-step x axis."""
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        run = getattr(self.logger, "experiment", None)

        if run is not None and hasattr(run, "define_metric"):
            run.define_metric("env_steps")
            run.define_metric("*", step_metric="env_steps")

    def _ensure_collector(self) -> RolloutCollector:
        if self.collector is None:
            envs = make_vector_env(self.task, self.randomization, self.config.n_envs)
            self.collector = RolloutCollector(envs, self.model, self.config, self.device)
            self._apply_action_rate_limit_schedule(self.collector)
            self._apply_scene_stage(self.collector)

        return self.collector

    def _apply_scene_stage(self, collector: RolloutCollector) -> None:
        """Send the current scene-curriculum stage's overrides to the training envs.

        Args:
            collector: The collector whose envs receive the overrides.
        """
        scene = self.config.scene_curriculum

        if not scene:
            return

        stage = scene["stages"][self.scene_stage]
        collector.set_scene(stage.get("randomization", {}), stage.get("task", {}))

    def _advance_scene(self, placed: np.ndarray, collector: RolloutCollector) -> None:
        """Record finished training episodes; move to the next scene stage when the window is good.

        Args:
            placed: (E,) 1.0 where a finished training episode ended placed.
            collector: The collector whose envs receive the next stage.
        """
        scene = self.config.scene_curriculum

        if not scene or self.scene_stage >= len(scene["stages"]) - 1:
            return

        self.scene_placed.extend(float(v) for v in placed)
        full = len(self.scene_placed) == self.scene_placed.maxlen

        if full and float(np.mean(self.scene_placed)) >= float(scene["advance_success"]):
            self.scene_stage += 1
            self.scene_stage_starts.append(self.env_steps)
            self.scene_placed.clear()
            self._apply_scene_stage(collector)

    def _apply_action_rate_limit_schedule(self, collector: RolloutCollector) -> float:
        """Set the training envs' xyz action-rate limit for the next rollout; returns it.

        Args:
            collector: The collector whose envs receive the limit.
        """
        schedule = self.config.action_rate_limit_schedule

        if not schedule:
            return self.task.action_rate_limit

        stage = schedule.get("after_scene_stage")
        steps = self.env_steps

        if stage is not None and self.scene_stage < int(stage):
            steps = 0
        elif stage is not None:
            steps = self.env_steps - self.scene_stage_starts[int(stage)]

        limit = scheduled_value(schedule, steps)
        collector.set_action_rate_limit(limit)
        return limit

    def _set_learning_rate(self, optimizer: torch.optim.Optimizer) -> float:
        """Linear anneal from learning_rate to final_lr_fraction * learning_rate.

        Args:
            optimizer: Optimizer whose param-group learning rates are set; returns the new rate.
        """
        config = self.config
        progress = min(self.current_epoch / max(self.num_updates, 1), 1.0)
        scale = 1.0 - progress * (1.0 - config.final_lr_fraction) if config.anneal_lr else 1.0
        lr = config.learning_rate * scale

        for group in optimizer.param_groups:
            group["lr"] = lr

        return lr

    def training_step(self, batch: int, batch_idx: int) -> None:
        """Collect one rollout, update the policy, log, and evaluate when due.

        Args:
            batch: Unused dummy item.
            batch_idx: Unused.
        """
        config = self.config
        optimizer = self.optimizers()
        lr = self._set_learning_rate(optimizer)
        collector = self._ensure_collector()
        start = time.time()
        self.model.eval()
        rollout = collector.collect()
        collected = time.time()
        self.model.train()
        stats = ppo_update(self.model, optimizer, rollout, config, self.manual_backward)
        self.model.eval()
        done = time.time()
        self.env_steps += config.rollout_len * config.n_envs

        metrics: dict[str, float] = {f"loss/{k}": v for k, v in stats.items()}
        metrics.update(
            {
                "lr": lr,
                "policy/log_std_mean": self.model.mean_log_std(),
                "time/sps": config.rollout_len * config.n_envs / (done - start),
                "time/collect_s": collected - start,
                "time/update_s": done - collected,
            }
        )

        if len(rollout.episodes):
            summary = episode_summary(
                rollout.episodes,
                self.task.success_tilt_limit_deg,
                self.task.success_needs_episode_end,
            )
            metrics.update({f"train/{k}": v for k, v in summary.items()})
            metrics.update(
                {
                    f"train/reward/{term}": float(
                        rollout.episodes[:, EPISODE_KEYS.index(f"reward_{term}")].mean()
                    )
                    for term in REWARD_TERMS
                }
            )

            if self.randomization.p_nut_on_side > 0:
                edge = edge_summary(
                    rollout.episodes,
                    self.task.success_tilt_limit_deg,
                    self.task.success_needs_episode_end,
                )
                metrics.update({f"train/edge_start/{k}": v for k, v in edge.items()})
                flat = edge_summary(
                    rollout.episodes,
                    self.task.success_tilt_limit_deg,
                    self.task.success_needs_episode_end,
                    edge=False,
                )
                metrics.update({f"train/flat_start/{k}": v for k, v in flat.items()})

            self._advance_scene(rollout.episodes[:, EPISODE_KEYS.index("placed")], collector)
            edge_start = rollout.episodes[:, EPISODE_KEYS.index("edge_start")]
            metrics["train/edge_start_share"] = float(np.mean(edge_start > 0.5))

        metrics["train/action_rate_limit"] = self._apply_action_rate_limit_schedule(collector)
        self._apply_scene_stage(collector)
        metrics["curriculum/scene_stage"] = self.scene_stage
        metrics["reward_std"] = collector.reward_std
        self._log_metrics(metrics)

        if self.env_steps >= self.next_eval_step or self.current_epoch + 1 >= self.num_updates:
            self._evaluate()
            self.next_eval_step = self.env_steps + config.eval["every_steps"]

        self.log(
            "ckpt/eval_score",
            self.eval_score,
            on_step=False,
            on_epoch=True,
            logger=False,
            batch_size=1,
        )

    def _log_metrics(self, metrics: dict[str, Any]) -> None:
        """Send metrics to the logger against the env-step axis, and print a short line.

        Args:
            metrics: Metric name -> value, logged at the current `env_steps`.
        """
        payload = {**metrics, "env_steps": self.env_steps}

        if self.logger is not None:
            self.logger.experiment.log(payload)

        shown = (
            "train/placed",
            "train/grasped",
            "train/carried",
            "train/toppled",
            "train/closed_on_edge",
            "train/push_distance_mm",
            "train/success_5mm",
            "train/action_rate_limit",
            "curriculum/scene_stage",
            "train/edge_start_share",
            "train/smooth/hand_move_change",
            "loss/approx_kl",
            "loss/clip_fraction",
            "loss/entropy",
            "time/collect_s",
            "time/update_s",
            "time/sps",
        )
        line = "  ".join(f"{k}={metrics[k]:.3g}" for k in shown if k in metrics)

        if line:
            print(f"[{self.env_steps}] {line}", flush=True)

    def _evaluate(self) -> None:
        """Deterministic eval on held-out seeds; logs metrics (+ one video) and sets the best-ckpt score."""
        eval_cfg = self.config.eval
        ep_vecs = evaluate_gru_policy(
            self.model,
            self.task,
            self.randomization,
            eval_cfg["episodes"],
            eval_cfg["seed_start"],
            eval_cfg["n_envs"],
        )
        metrics = metrics_with_intervals(
            ep_vecs,
            self.task.success_tilt_limit_deg,
            self.task.success_needs_episode_end,
        )
        payload: dict[str, Any] = {f"eval_new_scene/{k}": v for k, v in metrics.items()}
        edge_metrics = edge_summary(
            ep_vecs,
            self.task.success_tilt_limit_deg,
            self.task.success_needs_episode_end,
        )

        if edge_metrics["n_episodes"] > 0:  # edge-standing starts among the same eval seeds
            payload.update({f"eval_edge_start/{k}": v for k, v in edge_metrics.items()})
            flat_metrics = edge_summary(
                ep_vecs,
                self.task.success_tilt_limit_deg,
                self.task.success_needs_episode_end,
                edge=False,
            )
            payload.update({f"eval_flat_start/{k}": v for k, v in flat_metrics.items()})

        self.eval_score = float(metrics[eval_cfg["metric"]])

        if eval_cfg.get("video") and self.logger is not None:
            path = record_video(
                self.model,
                self.task,
                self.randomization,
                eval_cfg["seed_start"],
                self.out_dir / "eval_video.mp4",
            )
            payload["eval_new_scene/video"] = wandb.Video(str(path), format="mp4")

        self._log_metrics(payload)
        outcomes = "  ".join(
            f"{key}={metrics[key]:.3f}"
            for key in (
                "grasped",
                "carried",
                "hand_lift_started",
                "nut_stayed_during_lift",
                "placed",
                "success_15mm",
                "success_10mm",
                "success_5mm",
                "success_3mm",
                "success_2mm",
            )
        )
        smooth = "  ".join(
            f"{key}={metrics[key]:.3f}"
            for key in (
                "smooth/hand_move_change",
                "smooth/largest_move_change",
                "smooth/gripper_open_close_count",
                "smooth/speed_capped_share",
                "mean_action_change",
            )
        )
        print(
            f"[{self.env_steps}] EVAL_NEW_SCENE n={eval_cfg['episodes']} {outcomes}  {smooth}",
            flush=True,
        )

        if edge_metrics["n_episodes"] > 0:
            print(
                f"[{self.env_steps}] EVAL_EDGE_START n={edge_metrics['n_episodes']:.0f} "
                f"success_2mm={edge_metrics['success_2mm']:.3f} "
                f"became_flat={edge_metrics['became_flat']:.3f} "
                f"steps_to_flat={edge_metrics['steps_to_flat']:.1f} "
                f"success_5mm={edge_metrics['success_5mm']:.3f} toppled={edge_metrics['toppled']:.3f} "
                f"push_distance_mm={edge_metrics['push_distance_mm']:.1f} "
                f"closed_on_edge={edge_metrics['closed_on_edge']:.3f}",
                flush=True,
            )

            if flat_metrics["n_episodes"] > 0:
                print(
                    f"[{self.env_steps}] EVAL_FLAT_START n={flat_metrics['n_episodes']:.0f} "
                    f"success_5mm={flat_metrics['success_5mm']:.3f} "
                    f"grasped={flat_metrics['grasped']:.3f} placed={flat_metrics['placed']:.3f}",
                    flush=True,
                )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Add what `load_policy` and a resume need.

        Args:
            checkpoint: Lightning checkpoint dict, modified in place.
        """
        checkpoint["policy_meta"] = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "model": dict(self.config.model),
            "env_steps": self.env_steps,
            "eval_score": self.eval_score,
            "config": dataclasses.asdict(self.config),
            "task_overrides": dataclasses.asdict(self.task),
            "scene_stage": self.scene_stage,
            "scene_stage_starts": list(self.scene_stage_starts),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore the step counters on resume.

        Args:
            checkpoint: Lightning checkpoint dict holding `policy_meta`.
        """
        meta = checkpoint.get("policy_meta", {})
        self.env_steps = meta.get("env_steps", 0)
        self.eval_score = meta.get("eval_score", -1.0)
        self.scene_stage = meta.get("scene_stage", 0)
        self.scene_stage_starts = list(meta.get("scene_stage_starts", [0] * (self.scene_stage + 1)))
        # The eval cadence continues where it was instead of evaluating on the first resumed update.
        every = int(self.config.eval["every_steps"])
        self.next_eval_step = (self.env_steps // every + 1) * every

    def on_exception(self, exception: BaseException) -> None:
        """Close the workers so a crash does not leave processes behind.

        Args:
            exception: The error Lightning is about to re-raise.
        """
        self.on_fit_end()

    def on_fit_end(self) -> None:
        """Close the worker processes."""

        if self.collector is not None:
            self.collector.close()
            self.collector = None
