"""Residual RLPD: a frozen Diffusion Policy plus a small SAC correction, trained online.

Three phases share one trainer (`ResidualTrainer`), each resumable from the files the previous one
left in `out_dir`:

* seed_buffer: base-only rollouts fill the online buffer (`online_seed.pt`);
* warmup: critics only, the actor frozen at its zero residual; targets use next_a_base + mean;
* online: full residual RLPD, `rlpd.offline_ratio` offline / the rest online batches, UTD critic
  updates and one actor update per env step, periodic eval against the base-only control on the
  same seeds, under the original and under the expanded failure rules.

A hand-written loop inside a class: the update-to-data ratio and the worker pool do not fit
Lightning's dataloader-driven epoch, and no library trainer exists for it (same reason as
`RlpdTrainer`).
"""

import itertools
import json
import time
from collections import deque
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.imitation.scene import read_eval_task, split_scene
from adamu_pnp.lazy import lazy_import
from adamu_pnp.paths import wandb_dir
from adamu_pnp.rlpd.agent import RlpdConfig
from adamu_pnp.rlpd.buffers import SymmetricSampler
from adamu_pnp.rlpd.residual_agent import ResidualSacAgent, ResidualSpec
from adamu_pnp.rlpd.residual_base import FrozenBase
from adamu_pnp.rlpd.residual_buffers import (
    FieldBuffer,
    load_offline_residual_buffer,
    transition_spec,
)
from adamu_pnp.rlpd.residual_collector import ResidualCollector, run_episodes
from adamu_pnp.rlpd.residual_metrics import eval_metrics, gain_metrics, rolling_metrics
from adamu_pnp.rlpd.residual_workers import ResidualEnvWorkers, task_with_overrides
from adamu_pnp.rlpd.training import pick_device
from adamu_pnp.stats import wilson_interval

wandb = lazy_import("wandb")
TRAIN_WINDOW = 50  # default finished episodes behind the train/* and seed/* rates (`train_window`)
SEED_LOG_EVERY = 2000  # default transitions between seed-phase logs
WARMUP_LOG_EVERY = 100  # default critic steps between warm-up logs
EVAL_PROGRESS_EVERY = 10  # default episodes between eval progress logs
SEED_FILE = "online_seed.json"  # episode seeds the base-only phase used
PHASES = ("seed_buffer", "warmup", "online", "all", "bench")
EVAL_RULE_SETS = (  # (config key of the rule set, metric prefix of the residual arm, of the base arm)
    ("eval_original", "eval", "eval_base"),
    ("eval_expanded", "eval_exp", "eval_base_exp"),
)


class SeedStream:
    """Consecutive episode seeds that remembers how many it handed out (for resume)."""

    def __init__(self, start: int, taken: int = 0) -> None:
        """Start the stream.

        Args:
            start: First seed of the stream.
            taken: Seeds already used by an earlier run of this stream.
        """
        self.start = start
        self.taken = taken

    def __iter__(self) -> "SeedStream":
        """The stream is its own iterator."""
        return self

    def __next__(self) -> int:
        """The next unused seed."""
        self.taken += 1
        return self.start + self.taken - 1


def success_rate(records: list[dict[str, Any]], key: str = "success_10mm") -> dict[str, float]:
    """Rate of a boolean episode field with its 95 % Wilson interval.

    Args:
        records: Episode records from the collector.
        key: Boolean field to average.
    """
    n = len(records)
    wins = int(sum(bool(r[key]) for r in records))
    low, high = wilson_interval(wins, n)
    return {"rate": wins / n, "low": low, "high": high, "n": float(n)}


class ResidualTrainer:
    """Owns the base, the agent, the buffers, the workers, W&B and the checkpoints of one run."""

    def __init__(self, cfg: DictConfig) -> None:
        """Load the frozen base, build the agent and fit its normalisers on the offline buffer.

        Args:
            cfg: Composed configs/train_residual_rlpd.yaml.
        """
        self.cfg = cfg
        self.out_dir = Path(cfg.out_dir)
        self.device = pick_device(cfg.device)
        torch.set_num_threads(int(cfg.torch_threads))
        torch.manual_seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))
        rules = OmegaConf.to_container(cfg.rules, resolve=True)
        self.rules = rules
        self.task = task_with_overrides(
            {**read_eval_task(Path(cfg.base.dataset)), **cfg.base.get("task_overrides", {})},
            {**rules["train"], "deterministic_render": float(rules["deterministic_render"])},
        )
        self.task_fields, scene = split_scene(self.task)
        self.randomization = scene["randomization"]
        self.keys = list(scene["camera_to_dataset_key"].values())
        self.base = FrozenBase(Path(cfg.base.checkpoint), self.keys, str(self.device))
        values = OmegaConf.to_container(cfg.rlpd, resolve=True)
        values["hidden_sizes"] = tuple(values["hidden_sizes"])
        self.config = RlpdConfig(**values)
        residual = OmegaConf.to_container(cfg.residual, resolve=True)
        self.spec = ResidualSpec(
            scale=tuple(residual["scale"]),
            log_std_init=float(residual["log_std_init"]),
            log_std_max=float(residual["log_std_max"]),
            target_entropy_per_dim=float(residual["target_entropy_per_dim"]),
            chunk_length=self.base.chunk_length,
            feature_dim=self.base.cond_dim,
            max_delta=float(self.task_fields["max_delta"]),
            critic_action_clip=float(residual["critic_action_clip"]),
            penalty_weight=float(residual["penalty_weight"]),
        )
        self.agent = ResidualSacAgent(
            self.spec,
            self.config,
            torch.as_tensor(self.base.action_min),
            torch.as_tensor(self.base.action_max),
            self.device,
        )
        self.offline, self.offline_info = load_offline_residual_buffer(
            Path(cfg.offline.path), self.device
        )
        self.agent.fit_normalisers(self.offline.data["obs"], self.offline.data["feat"])
        self.online = FieldBuffer(
            int(cfg.online.capacity), transition_spec(self.spec.feature_dim), self.device
        )
        self.sampler = SymmetricSampler(self.online, self.offline, self.config.offline_ratio)
        self.env_steps = 0
        self.update_rounds = 0
        self.best_score = -1.0
        self.seeds = SeedStream(int(cfg.online.train_seed_start))
        # Base-only arm per rule set, run once: {"key": [seed_start, episodes], "rate", "metrics"}.
        self.controls: dict[str, dict[str, Any]] = {}
        self.train_window = int(cfg.get("train_window", TRAIN_WINDOW))
        self.train_episodes: deque[dict[str, Any]] = deque(maxlen=self.train_window)
        self.episodes_total = 0
        self.workers: ResidualEnvWorkers | None = None
        self.run: Any = None

    # ------------------------------------------------------------------ plumbing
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
            resume="allow",
            id=cfg.wandb.get("run_id"),
        )
        wandb.define_metric("*", step_metric="env_steps")
        wandb.define_metric("warmup/*", step_metric="warmup_step")
        wandb.define_metric("seed/*", step_metric="seed_transitions")
        print(f"W&B run: {getattr(self.run, 'url', None)}", flush=True)

    def _log(self, metrics: dict[str, Any], env_steps: int | None = None) -> None:
        """Send metrics to W&B against the env-step axis.

        Args:
            metrics: Metric name -> value.
            env_steps: x value; None uses the trainer's online env-step counter.
        """
        self.run.log({**metrics, "env_steps": self.env_steps if env_steps is None else env_steps})

    def _log_eval_progress(self, arm: str, done: int, total: int) -> None:
        """Log how many episodes of an eval arm are finished.

        Args:
            arm: "eval" or "eval_base".
            done: Episodes finished.
            total: Episodes of the arm.
        """
        self._log({f"{arm}/episodes_done": done, f"{arm}/episodes_total": total})

    def _open_workers(self) -> ResidualEnvWorkers:
        """Start the env worker pool once (about 2.2 GB of RAM per worker)."""

        if self.workers is None:
            self.workers = ResidualEnvWorkers(
                int(self.cfg.n_envs), self.randomization, self.keys, int(self.cfg.base.image_size),
                self.task,
            )  # fmt: skip

        return self.workers

    def _close_workers(self) -> None:
        """Stop the worker pool if it runs."""

        if self.workers is not None:
            self.workers.close()
            self.workers = None

    def save_checkpoint(self, name: str, extra: dict[str, Any] | None = None) -> Path:
        """Write `<out_dir>/checkpoints/<name>.pt` with the agent, optimisers and counters.

        Args:
            name: File stem, e.g. "warmup", "best" or "last".
            extra: Additional metadata stored under "meta".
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
                "spec": asdict(self.spec),
                "env_steps": self.env_steps,
                "update_rounds": self.update_rounds,
                "seeds_taken": self.seeds.taken,
                "best_score": self.best_score,
                "controls": self.controls,
                "meta": extra or {},
            },
            path,
        )
        return path

    def load_checkpoint(self, path: Path) -> None:
        """Restore the agent, optimisers and counters written by `save_checkpoint`.

        Args:
            path: Checkpoint file.
        """
        stored = torch.load(path, map_location=self.device)
        agent = self.agent
        agent.load_state_dict(stored["agent"])
        agent.actor_opt.load_state_dict(stored["actor_opt"])
        agent.critic_opt.load_state_dict(stored["critic_opt"])
        agent.alpha_opt.load_state_dict(stored["alpha_opt"])
        self.env_steps = int(stored["env_steps"])
        self.update_rounds = int(stored["update_rounds"])
        self.seeds.taken = int(stored["seeds_taken"])
        self.best_score = float(stored["best_score"])
        self.controls = stored.get("controls", {})

    # ------------------------------------------------------------------ phase a
    def seed_online_buffer(self) -> Path:
        """Fill the online buffer with base-only rollouts and save it.

        Returns:
            Path of `online_seed.pt`.
        """
        target = self.cfg.online.seed_transitions
        target = len(self.offline) if target is None else int(target)
        workers = self._open_workers()
        collector = ResidualCollector(
            workers, self.base, None, self.online, self.seeds, residual=False
        )
        collector.start()
        records: list[dict[str, Any]] = []
        window: deque[dict[str, Any]] = deque(maxlen=self.train_window)
        every = int(self.cfg.get("seed_log_every", SEED_LOG_EVERY))
        next_log = every
        start = time.time()

        while len(self.online) < target and collector.active():
            finished = collector.step()
            records.extend(finished)
            window.extend(finished)

            if len(self.online) >= next_log:
                self._log_seed(window, len(records), len(self.online), time.time() - start)
                next_log = (len(self.online) // every + 1) * every

        elapsed = time.time() - start
        self._log_seed(window, len(records), len(self.online), elapsed)
        summary = success_rate(records) if records else {"rate": float("nan"), "n": 0.0}
        print(
            f"seeded {len(self.online)} transitions from {len(records)} finished episodes, "
            f"base-only success_10mm {summary['rate']:.3f}, {len(self.online) / elapsed:.1f} sps",
            flush=True,
        )
        path = self.out_dir / "online_seed.pt"
        self.online.save(path)
        (self.out_dir / SEED_FILE).write_text(json.dumps({"seeds_taken": self.seeds.taken}))
        return path

    def _log_seed(
        self, window: deque[dict[str, Any]], episodes: int, transitions: int, elapsed: float
    ) -> None:
        """Log the base-only task metrics of the seed phase on their own x axis (seed_transitions).

        Args:
            window: The last finished base-only episodes.
            episodes: Finished episodes so far.
            transitions: Online-buffer size.
            elapsed: Seconds since the phase began.
        """
        metrics = rolling_metrics("seed", list(window))
        metrics.update(
            {
                "seed/episodes_total": episodes,
                "seed/transitions": transitions,
                "seed/sps": transitions / max(elapsed, 1e-9),
            }
        )
        self.run.log({**metrics, "seed_transitions": transitions})

    # ------------------------------------------------------------------ phase b
    def warm_up_critic(self) -> Path:
        """Train the critics with the actor frozen; save `warmup.pt`.

        Returns:
            Path of the warm-up checkpoint.
        """
        seed_file = self.out_dir / "online_seed.pt"

        if len(self.online) == 0 and seed_file.exists():
            self.online.load(seed_file)
            self.seeds.taken = json.loads((self.out_dir / SEED_FILE).read_text())["seeds_taken"]

        steps = int(self.cfg.warmup.steps)
        self.agent.set_warmup(True)
        stats: dict[str, torch.Tensor] = {}
        start = time.time()

        for step in range(1, steps + 1):
            stats = self.agent.update_round(self.sampler.sample(self.config.batch_size, 1))

            if step % int(self.cfg.get("warmup_log_every", WARMUP_LOG_EVERY)) == 0 or step == steps:
                self.run.log(
                    {**{f"warmup/{k}": float(v) for k, v in stats.items()}, "warmup_step": step}
                )

            if step % 500 == 0 or step == steps:
                line = "  ".join(f"{k}={float(v):.4g}" for k, v in stats.items())
                print(f"[warmup {step}/{steps}] {line}  {step / (time.time() - start):.1f} it/s")

        self.agent.set_warmup(False)
        return self.save_checkpoint("warmup", {"warmup_steps": steps})

    # ------------------------------------------------------------------ phase c
    def _update(self, n_rounds: int) -> dict[str, float]:
        """Run `n_rounds` update rounds (UTD critic updates + one actor update each).

        Args:
            n_rounds: Rounds to run; one per collected transition.
        """
        cfg = self.config
        stats: dict[str, torch.Tensor] = {}

        for _ in range(n_rounds):
            batches = self.sampler.sample(cfg.batch_size, cfg.utd)
            stats = self.agent.update_round(batches)
            self.update_rounds += 1

        return {k: float(v) for k, v in stats.items()}

    def _evaluate_rule_set(
        self, rule_set: str, prefix: str, base_prefix: str, seeds: list[int]
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Residual arm and cached base arm under one failure-rule set, as W&B metrics.

        Args:
            rule_set: Key into `rules` of the config ("eval_original" or "eval_expanded").
            prefix: Metric prefix of the residual arm.
            base_prefix: Metric prefix of the base-only arm.
            seeds: Episode seeds, shared by both arms.

        Returns:
            (metrics, success_rate of the residual arm with its Wilson interval).
        """
        workers = self._open_workers()
        rules = self.rules[rule_set]
        progress_every = int(self.cfg.eval.get("progress_every", EVAL_PROGRESS_EVERY))
        key = [int(self.cfg.eval.seed_start), int(self.cfg.eval.episodes)]
        control = self.controls.get(prefix)

        if control is None or control["key"] != key:
            records = run_episodes(
                workers, self.base, None, seeds, residual=False, rules=rules,
                on_progress=partial(self._log_eval_progress, base_prefix),
                progress_every=progress_every,
            )  # fmt: skip
            control = {
                "key": key,
                "rate": success_rate(records),
                "metrics": eval_metrics(base_prefix, records),
            }
            self.controls[prefix] = control

        records = run_episodes(
            workers, self.base, self.agent, seeds, residual=True, rules=rules,
            on_progress=partial(self._log_eval_progress, prefix), progress_every=progress_every,
        )  # fmt: skip
        result = success_rate(records)
        base_rate = control["rate"]
        metrics = eval_metrics(prefix, records)
        metrics.update(control["metrics"])
        metrics.update(gain_metrics(prefix, base_prefix, metrics, control["metrics"]))
        metrics.update(
            {
                f"{prefix}/success_10mm_low": result["low"],
                f"{prefix}/success_10mm_high": result["high"],
                f"{prefix}/base_success_10mm": base_rate["rate"],
                f"{prefix}/base_success_10mm_low": base_rate["low"],
                f"{prefix}/base_success_10mm_high": base_rate["high"],
                f"{prefix}/gain_over_base": result["rate"] - base_rate["rate"],
                f"{prefix}/policy_steps": float(np.mean([r["length"] for r in records])),
            }
        )
        return metrics, result

    def evaluate(self) -> dict[str, float]:
        """Deterministic residual vs base-only control on the held-out seeds; saves best.pt.

        Both arms run twice on the same seeds: under the original rules (`eval/*`, `eval_base/*`;
        the headline, comparable with the IL numbers, and the `best.pt` criterion) and under the
        expanded failure rules (`eval_exp/*`, `eval_base_exp/*`).
        """
        eval_cfg = self.cfg.eval
        seeds = list(
            range(int(eval_cfg.seed_start), int(eval_cfg.seed_start) + int(eval_cfg.episodes))
        )
        metrics: dict[str, float] = {}
        rates: dict[str, dict[str, float]] = {}

        for rule_set, prefix, base_prefix in EVAL_RULE_SETS:
            part, rates[prefix] = self._evaluate_rule_set(rule_set, prefix, base_prefix, seeds)
            metrics.update(part)

        self._log(metrics)

        for _, prefix, base_prefix in EVAL_RULE_SETS:
            result, base_rate = rates[prefix], self.controls[prefix]["rate"]
            print(
                f"[{self.env_steps}] EVAL {prefix} n={int(result['n'])}  residual "
                f"{result['rate']:.3f} [{result['low']:.3f}, {result['high']:.3f}]  "
                f"base {base_rate['rate']:.3f}",
                flush=True,
            )

        if rates["eval"]["rate"] > self.best_score:
            self.best_score = rates["eval"]["rate"]
            self.save_checkpoint("best", {"eval": metrics})

        return metrics

    def _train_metrics(self) -> dict[str, float]:
        """IL metric set and residual stats over the last finished training episodes, `train/`."""
        metrics = rolling_metrics("train", list(self.train_episodes))

        if metrics:
            metrics["train/episodes_total"] = float(self.episodes_total)

        return metrics

    def train_online(self) -> Path:
        """Run the online residual RLPD loop for `total_steps` env steps.

        Returns:
            The best (else last) checkpoint path.
        """
        cfg = self.cfg
        last = self.out_dir / "checkpoints" / "last.pt"
        warmup = self.out_dir / "checkpoints" / "warmup.pt"
        seed_file = self.out_dir / "online_seed.pt"

        if cfg.resume and last.exists():
            self.load_checkpoint(last)
            self.online.load(self.out_dir / "online_buffer.pt")
        elif warmup.exists():
            self.load_checkpoint(warmup)
            self.env_steps = 0

            if len(self.online) == 0 and seed_file.exists():
                self.online.load(seed_file)
        else:
            raise FileNotFoundError(f"run the warmup phase first: {warmup} is missing")

        self.agent.set_warmup(False)
        total = int(cfg.total_steps)
        workers = self._open_workers()
        collector = ResidualCollector(workers, self.base, self.agent, self.online, self.seeds)
        collector.start()
        next_log = (self.env_steps // int(cfg.log_every_steps) + 1) * int(cfg.log_every_steps)
        next_eval = (self.env_steps // int(cfg.eval.every_steps) + 1) * int(cfg.eval.every_steps)
        next_ckpt = (self.env_steps // int(cfg.checkpoint_every_steps) + 1) * int(cfg.checkpoint_every_steps)  # fmt: skip
        collect_s = update_s = 0.0
        window_start, window_steps = time.time(), 0
        last_stats: dict[str, float] = {}

        try:
            while self.env_steps < total:
                tick = time.time()
                stepped = sum(slot is not None for slot in collector.slots)
                finished = collector.step()
                self.train_episodes.extend(finished)
                self.episodes_total += len(finished)
                collect_s += time.time() - tick
                self.env_steps += stepped
                window_steps += stepped

                if len(self.online) >= int(cfg.online.learning_starts):
                    tick = time.time()
                    last_stats = self._update(stepped)
                    update_s += time.time() - tick

                if self.env_steps >= next_log:
                    elapsed = time.time() - window_start
                    payload = {f"loss/{k}": v for k, v in last_stats.items()}
                    payload.update(self._train_metrics())

                    if "actor_std" in last_stats:
                        payload["resid/actor_std"] = last_stats["actor_std"]

                    payload.update(
                        {
                            "time/env_sps": window_steps / max(collect_s, 1e-9),
                            "time/sps": window_steps / max(elapsed, 1e-9),
                            "time/update_s_share": update_s / max(collect_s + update_s, 1e-9),
                            "buffer/online": len(self.online),
                            "buffer/offline": len(self.offline),
                        }
                    )
                    self._log(payload)
                    self._print_line(payload)
                    collect_s = update_s = 0.0
                    window_start, window_steps = time.time(), 0
                    next_log += int(cfg.log_every_steps)

                if self.env_steps >= next_eval:
                    self.evaluate()
                    collector.start()
                    next_eval += int(cfg.eval.every_steps)

                if self.env_steps >= next_ckpt:
                    self._save_resumable()
                    next_ckpt += int(cfg.checkpoint_every_steps)
        finally:
            self._close_workers()

        self._save_resumable()
        best = self.out_dir / "checkpoints" / "best.pt"
        return best if best.exists() else last

    def _save_resumable(self) -> None:
        """Write `last.pt` and the online buffer next to it."""
        self.save_checkpoint("last")
        self.online.save(self.out_dir / "online_buffer.pt")

    def _print_line(self, payload: dict[str, Any]) -> None:
        """One-line console summary of the latest log window.

        Args:
            payload: Metrics just logged.
        """
        shown = (
            "train/success_10mm", "train/mean_correction_mm", "loss/critic_loss",
            "loss/actor_loss", "loss/residual_penalty", "loss/alpha", "loss/entropy", "loss/q_mean",
            "loss/q_final_minus_base", "time/env_sps", "time/sps",
        )  # fmt: skip
        line = "  ".join(f"{k}={payload[k]:.3g}" for k in shown if k in payload)
        print(f"[{self.env_steps}] {line}", flush=True)

    # ------------------------------------------------------------------ benchmark
    def benchmark(self, steps: int) -> dict[str, float]:
        """Env steps per second of the base alone and of base + residual (untrained agent).

        Args:
            steps: Env steps per measurement (at most 500 for a micro-benchmark).
        """
        workers = self._open_workers()
        result: dict[str, float] = {"n_envs": float(len(workers))}

        for label, agent in (("base_only", None), ("base_plus_residual", self.agent)):
            collector = ResidualCollector(
                workers, self.base, agent, None, itertools.count(2_000_000_000), residual=agent is not None
            )  # fmt: skip
            collector.start()
            collector.step()
            start = time.time()
            before = collector.env_steps

            while collector.env_steps - before < steps:
                collector.step()

            result[f"{label}_env_steps_per_s"] = (collector.env_steps - before) / (
                time.time() - start
            )

        return result

    # ------------------------------------------------------------------ entry
    def run_phase(self, phase: str) -> None:
        """Run one phase, or all three in order.

        Args:
            phase: One of PHASES.
        """

        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._start_logging()

        try:
            if phase in ("seed_buffer", "all"):
                self.seed_online_buffer()

            if phase in ("warmup", "all"):
                self.warm_up_critic()

            if phase in ("online", "all"):
                print(f"best checkpoint: {self.train_online()}", flush=True)

            if phase == "bench":
                print(self.benchmark(int(self.cfg.bench_steps)), flush=True)
        finally:
            self._close_workers()
            self.run.finish()


def train_residual_rlpd(cfg: DictConfig) -> None:
    """Run the phase named in the config.

    Args:
        cfg: Composed configs/train_residual_rlpd.yaml (CLI overrides applied).
    """
    ResidualTrainer(cfg).run_phase(str(cfg.phase))
