"""Sim eval of one IL checkpoint over a mix of dataset scenes, logged to W&B.

python3 runners/eval_imitation.py checkpoint=<run>/checkpoints/<step>/pretrained_model \
    dataset_root=experiments/data/imitation_datasets/corrected
"""

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.imitation.scene import read_eval_task
from adamu_pnp.imitation.sim_eval import (
    build_selection_mix,
    dataset_camera_spec,
    mixed_selection_eval,
    sim_metrics,
)
from adamu_pnp.lazy import lazy_import
from adamu_pnp.paths import wandb_dir

wandb = lazy_import("wandb")


@hydra.main(config_path="../configs", config_name="eval_imitation", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run the mixed eval and log pooled and per-part metrics.

    Args:
        cfg: configs/eval_imitation.yaml plus CLI overrides.
    """
    checkpoint = Path(cfg.checkpoint).resolve()
    root = Path(cfg.dataset_root)
    name = cfg.name or f"{checkpoint.parents[2].name}_{checkpoint.parent.name}"
    run = wandb.init(
        dir=wandb_dir(), project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode,
        name=name, group=cfg.group, job_type="eval_il", config=OmegaConf.to_container(cfg),
    )  # fmt: skip
    cameras, image_size = dataset_camera_spec(root)
    task = read_eval_task(root)
    mix = build_selection_mix(OmegaConf.to_container(cfg.mix), task, root)
    out_dir = Path(cfg.out_dir) / name
    video = out_dir / "video.mp4" if cfg.n_videos else None
    result = mixed_selection_eval(
        checkpoint, mix, cameras, image_size, cfg.n_workers, video, task
    )  # fmt: skip
    metrics = sim_metrics("sim", result)

    for part, part_result in result["by_type"].items():
        metrics.update(sim_metrics(f"sim/{part}", part_result))

    run.log(metrics)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=1)

    for key in (
        "sim/n_episodes",
        "sim/success_15mm",
        "sim/success_5mm",
        "sim/placed",
        "sim/grasped",
    ):
        print(key, metrics[key])

    for part in result["by_type"]:
        print(
            part,
            {
                k: round(v, 3)
                for k, v in metrics.items()
                if k.startswith(f"sim/{part}/success") and "ci" not in k
            },
        )

    run.finish()


if __name__ == "__main__":
    main()
