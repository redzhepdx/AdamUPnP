"""Train a recurrent PPO agent from a Hydra config: logger, callbacks, Trainer."""

from pathlib import Path

import lightning as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.paths import wandb_dir
from adamu_pnp.rl.module import GruPPOModule


def ppo_config_dict(cfg: DictConfig) -> dict:
    """Flatten the Hydra sections into the GruPPOConfig field names.

    Args:
        cfg: Composed configs/train_rl.yaml.
    """
    ppo = OmegaConf.to_container(cfg.ppo, resolve=True)
    ppo.update(
        n_envs=int(cfg.n_envs),
        total_steps=int(cfg.total_steps),
        seed=int(cfg.seed),
        model=OmegaConf.to_container(cfg.model, resolve=True),
        eval=OmegaConf.to_container(cfg.eval, resolve=True),
        action_rate_limit_schedule=OmegaConf.to_container(
            cfg.action_rate_limit_schedule, resolve=True
        )
        if cfg.get("action_rate_limit_schedule")
        else None,
        scene_curriculum=OmegaConf.to_container(cfg.scene_curriculum, resolve=True)
        if cfg.get("scene_curriculum")
        else None,
    )
    ppo["eval"]["every_steps"] = int(ppo["eval"]["every_steps"])
    return ppo


def build_logger(cfg: DictConfig) -> WandbLogger:
    """W&B logger for the run: project, group, run name and tags from the config.

    Args:
        cfg: Composed config with a `wandb` section.
    """
    return WandbLogger(
        project=cfg.wandb.project,
        entity=cfg.wandb.get("entity"),
        group=cfg.wandb.group,
        name=cfg.run_name,
        tags=list(cfg.wandb.tags),
        save_dir=wandb_dir(),
        mode=cfg.wandb.mode,
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def train_gru_ppo(cfg: DictConfig, resume_from: str | None = None) -> Path:
    """Run training and return the path of the best checkpoint (or `last.ckpt` if none).

    Args:
        cfg: Composed configs/train_rl.yaml (CLI overrides applied).
        resume_from: A `last.ckpt` to continue from (optimizer, step counters, weights).
    """
    out_dir = Path(cfg.out_dir)
    torch.set_num_threads(int(cfg.torch_threads))
    pl.seed_everything(int(cfg.seed), workers=True)
    module = GruPPOModule(
        config=ppo_config_dict(cfg),
        task_overrides=OmegaConf.to_container(cfg.task, resolve=True),
        randomization=OmegaConf.to_container(cfg.randomization, resolve=True),
        out_dir=str(out_dir),
    )
    logger = build_logger(cfg)
    print(f"W&B run: {logger.experiment.url}", flush=True)
    ckpt_dir = out_dir / "checkpoints"
    best = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best",
        monitor="ckpt/eval_score",
        mode="max",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    last = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="last",
        monitor=None,
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
        every_n_epochs=int(cfg.ppo.checkpoint_every_updates),
        save_on_train_epoch_end=True,
    )
    trainer = pl.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        max_epochs=module.num_updates,
        logger=logger,
        callbacks=[best, last],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(out_dir),
    )
    trainer.fit(module, ckpt_path=resume_from)
    trainer.save_checkpoint(ckpt_dir / "last.ckpt")
    best_path = Path(best.best_model_path) if best.best_model_path else ckpt_dir / "last.ckpt"
    print(f"best checkpoint: {best_path}", flush=True)
    return best_path
