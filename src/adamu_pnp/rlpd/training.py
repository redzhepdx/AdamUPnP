"""RLPD training: online SAC steps with symmetric sampling from offline and online replay.

A hand-written loop inside `RlpdTrainer`: the update-to-data ratio (20 critic updates per env step)
and the vector-env interaction do not fit Lightning's dataloader-driven epoch, and no library
trainer exists for it.
"""

import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.lazy import lazy_import
from adamu_pnp.paths import wandb_dir
from adamu_pnp.rl.envs import episode_summary, make_vector_env
from adamu_pnp.rl.evaluation import metrics_with_intervals
from adamu_pnp.rlpd.agent import RlpdConfig, SacAgent
from adamu_pnp.rlpd.buffers import SymmetricSampler, TransitionBuffer, load_offline_buffer
from adamu_pnp.rlpd.collector import VectorCollector
from adamu_pnp.rlpd.evaluation import evaluate_actor, record_actor_video
from adamu_pnp.sim.env import STATE_DIM
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

wandb = lazy_import("wandb")
ACTION_DIM = 4
TRAIN_WINDOW = 100  # finished training episodes behind the train/* rates


def rlpd_config_from_cfg(cfg: DictConfig) -> RlpdConfig:
    """Typed learner config from the `rlpd` Hydra section.

    Args:
        cfg: Composed configs/train_rlpd.yaml.
    """
    values = OmegaConf.to_container(cfg.rlpd, resolve=True)
    values["hidden_sizes"] = tuple(values["hidden_sizes"])
    return RlpdConfig(**values)


def pick_device(name: str) -> torch.device:
    """Device from the config string.

    Args:
        name: "auto" (cuda when available), "cuda" or "cpu".
    """

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(name)


class RlpdTrainer:
    """Owns the agent, the buffers, the envs, W&B and the checkpoints of one RLPD run."""

    def __init__(self, cfg: DictConfig) -> None:
        """Build everything except the envs (created in `train`).

        Args:
            cfg: Composed configs/train_rlpd.yaml (task, randomization, rlpd, online, offline, eval).
        """
        self.cfg = cfg
        self.out_dir = Path(cfg.out_dir)
        self.device = pick_device(cfg.device)
        torch.set_num_threads(int(cfg.torch_threads))
        torch.manual_seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))
        self.task = TaskConfig(**OmegaConf.to_container(cfg.task, resolve=True))
        self.randomization = Randomization(**OmegaConf.to_container(cfg.randomization, resolve=True))
        self.config = rlpd_config_from_cfg(cfg)
        self.agent = SacAgent(STATE_DIM, ACTION_DIM, self.config, self.device)
        self.online = TransitionBuffer(int(cfg.online.capacity), STATE_DIM, ACTION_DIM, self.device)
        self.offline: TransitionBuffer | None = None
        self.offline_info: dict[str, Any] = {}

        if cfg.offline.path and self.config.offline_ratio > 0:
            sources = OmegaConf.to_container(cfg.offline.sources) if cfg.offline.sources else None
            self.offline, self.offline_info = load_offline_buffer(
                cfg.offline.path, self.device, sources
            )

            if self.config.normalize_obs:
                self.agent.obs_norm.fit(self.offline.data["obs"])

        self.sampler = SymmetricSampler(self.online, self.offline, self.config.offline_ratio)
        self.env_steps = 0
        self.update_rounds = 0
        self.best_score = -1.0
        self.train_episodes: deque[np.ndarray] = deque(maxlen=TRAIN_WINDOW)
        self.run: Any = None

    def _start_logging(self) -> None:
        """Open the W&B run (project, group, name, tags from the config)."""
        cfg = self.cfg
        self.run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.get("entity"),
            group=cfg.wandb.group,
            name=cfg.run_name,
            tags=list(cfg.wandb.tags),
            dir=wandb_dir(),
            mode=cfg.wandb.mode,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        wandb.define_metric("*", step_metric="env_steps")
        print(f"W&B run: {getattr(self.run, 'url', None)}", flush=True)

    def _log(self, metrics: dict[str, Any]) -> None:
        """Send metrics to W&B against the env-step axis.

        Args:
            metrics: Metric name -> value.
        """
        self.run.log({**metrics, "env_steps": self.env_steps})

    def save_checkpoint(self, name: str, extra: dict[str, Any] | None = None) -> Path:
        """Write `<out_dir>/checkpoints/<name>.pt` with the agent, optimisers and counters.

        Args:
            name: File stem, "best" or "last".
            extra: Additional metadata stored under "meta" (e.g. the eval metrics).
        """
        path = self.out_dir / "checkpoints" / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        agent = self.agent
        torch.save(
            {
                "agent": agent.state_dict(),
                "actor_opt": agent.actor_opt.state_dict(),
                "critic_opt": agent.critic_opt.state_dict(),
                "alpha_opt": agent.alpha_opt.state_dict(),
                "rlpd_config": asdict(self.config),
                "task": asdict(self.task),
                "env_steps": self.env_steps,
                "update_rounds": self.update_rounds,
                "meta": extra or {},
            },
            path,
        )
        return path

    def _update(self, n_rounds: int) -> dict[str, float]:
        """Run `n_rounds` update rounds (G critic updates + actor updates each); return last stats.

        Args:
            n_rounds: Rounds to run; one per collected transition.
        """
        cfg = self.config
        stats: dict[str, torch.Tensor] = {}

        for _ in range(n_rounds):
            batches = self.sampler.sample(cfg.batch_size, cfg.utd)
            stats = self.agent.update_round(batches)

            for _ in range(cfg.actor_updates - 1):
                stats.update(self.agent.update_actor(batches["obs"][-1]))

            self.update_rounds += 1

        return {k: float(v) for k, v in stats.items()}

    def _train_metrics(self) -> dict[str, float]:
        """Rates over the last finished training episodes, keys prefixed `train/`."""

        if not self.train_episodes:
            return {}

        rows = np.stack(list(self.train_episodes))
        summary = episode_summary(
            rows, self.task.success_tilt_limit_deg, self.task.success_needs_episode_end
        )
        keep = ("return", "episode_len", "grasped", "carried", "dropped", "placed", "xy_err_mm")
        keep += tuple(k for k in summary if k.startswith("success_"))
        return {f"train/{k}": summary[k] for k in keep}

    def evaluate(self) -> dict[str, float]:
        """Deterministic eval; logs eval/* (and a video), saves best.pt when the metric improves."""
        eval_cfg = self.cfg.eval
        ep_vecs = evaluate_actor(
            self.agent,
            self.task,
            self.randomization,
            int(eval_cfg.episodes),
            int(eval_cfg.seed_start),
            int(eval_cfg.n_envs),
        )
        metrics = metrics_with_intervals(
            ep_vecs, self.task.success_tilt_limit_deg, self.task.success_needs_episode_end
        )
        payload: dict[str, Any] = {f"eval/{k}": v for k, v in metrics.items()}

        if eval_cfg.video and self.cfg.wandb.mode != "disabled":
            path = record_actor_video(
                self.agent,
                self.task,
                self.randomization,
                int(eval_cfg.seed_start),
                self.out_dir / "eval_video.mp4",
            )
            payload["eval/video"] = wandb.Video(str(path), format="mp4")

        self._log(payload)
        score = float(metrics[eval_cfg.metric])

        if score > self.best_score:
            self.best_score = score
            self.save_checkpoint("best", {"eval": metrics})

        shown = (
            "grasped", "placed", "success_15mm", "success_10mm", "success_5mm", "success_3mm", "success_2mm",
        )  # fmt: skip
        line = "  ".join(f"{k}={metrics[k]:.3f}" for k in shown)
        print(f"[{self.env_steps}] EVAL n={int(metrics['n_episodes'])}  {line}", flush=True)
        return metrics

    def train(self) -> Path:
        """Run the loop for `total_steps` env steps; return the best (else last) checkpoint path."""
        cfg = self.cfg
        total = int(cfg.total_steps)
        n_envs = int(cfg.n_envs)
        self._start_logging()
        envs = make_vector_env(self.task, self.randomization, n_envs)
        collector = VectorCollector(envs, self.online, self.agent, self.device, int(cfg.seed))
        starts = int(cfg.online.learning_starts)
        random_steps = int(cfg.online.random_steps)
        next_log = int(cfg.log_every_steps)
        next_eval = int(cfg.eval.every_steps)
        next_ckpt = int(cfg.checkpoint_every_steps)
        collect_s = update_s = 0.0
        last_stats: dict[str, float] = {}
        window_start, window_steps, window_rounds = time.time(), 0, 0

        try:
            while self.env_steps < total:
                tick = time.time()
                finished = collector.step(random_action=self.env_steps < random_steps)
                collect_s += time.time() - tick
                self.env_steps += n_envs
                window_steps += n_envs

                if len(finished) > 0:
                    self.train_episodes.extend(finished)

                if len(self.online) >= starts:
                    tick = time.time()
                    last_stats = self._update(n_envs)
                    update_s += time.time() - tick
                    window_rounds += n_envs

                if self.env_steps >= next_log:
                    elapsed = time.time() - window_start
                    payload = {f"loss/{k}": v for k, v in last_stats.items()}
                    payload.update(self._train_metrics())
                    payload.update(
                        {
                            "time/env_sps": window_steps / max(collect_s, 1e-9),
                            "time/update_rounds_per_s": window_rounds / max(update_s, 1e-9),
                            "time/sps": window_steps / max(elapsed, 1e-9),
                            "buffer/online": len(self.online),
                        }
                    )

                    if self.offline is not None:
                        payload["buffer/offline"] = len(self.offline)

                    self._log(payload)
                    self._print_line(payload)
                    collect_s = update_s = 0.0
                    window_start, window_steps, window_rounds = time.time(), 0, 0
                    next_log += int(cfg.log_every_steps)

                if self.env_steps >= next_eval:
                    self.evaluate()
                    next_eval += int(cfg.eval.every_steps)

                if self.env_steps >= next_ckpt:
                    self.save_checkpoint("last")
                    next_ckpt += int(cfg.checkpoint_every_steps)
        finally:
            envs.close()

        self.save_checkpoint("last")
        best = self.out_dir / "checkpoints" / "best.pt"
        self.run.finish()
        return best if best.exists() else self.out_dir / "checkpoints" / "last.pt"

    def _print_line(self, payload: dict[str, Any]) -> None:
        """One-line console summary of the latest log window.

        Args:
            payload: Metrics just logged.
        """
        shown = (
            "train/success_5mm",
            "train/grasped",
            "train/return",
            "loss/critic_loss",
            "loss/actor_loss",
            "loss/alpha",
            "loss/q_mean",
            "loss/q_max",
            "time/env_sps",
            "time/update_rounds_per_s",
        )
        line = "  ".join(f"{k}={payload[k]:.3g}" for k in shown if k in payload)
        print(f"[{self.env_steps}] {line}", flush=True)


def train_rlpd(cfg: DictConfig) -> Path:
    """Train RLPD from a Hydra config and return the best checkpoint path.

    Args:
        cfg: Composed configs/train_rlpd.yaml (CLI overrides applied).
    """
    trainer = RlpdTrainer(cfg)
    path = trainer.train()
    print(f"best checkpoint: {path}", flush=True)
    return path
