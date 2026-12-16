"""Evaluate a recurrent PPO checkpoint on held-out seeds; prints a table with Wilson 95 % intervals.

python3 runners/infer_rl.py checkpoint=experiments/models/rl/gru_ppo/checkpoints/best.ckpt episodes=200
"""

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.lazy import lazy_import
from adamu_pnp.paths import wandb_dir
from adamu_pnp.rl.evaluation import evaluate_gru_policy, metrics_with_intervals
from adamu_pnp.rl.module import load_policy
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import task_from_stored

wandb = lazy_import("wandb")

RATE_KEYS = (
    "hand_lift_started",
    "placed",
    "success_2mm",
    "success_3mm",
    "success_5mm",
    "grasped",
    "carried",
    "dropped",
    "left_flipped",
)
MEAN_KEYS = (
    "xy_err_mm",
    "tilt_deg",
    "episode_len",
    "mean_action_change",
    "smooth/hand_move_change",
    "smooth/largest_move_change",
    "smooth/gripper_open_close_count",
    "smooth/speed_capped_share",
    "nut_stayed_during_lift",
    "return",
)


def format_table(metrics: dict[str, float], n: int) -> str:
    """Rates with Wilson bounds, then plain means.

    Args:
        metrics: Output of `metrics_with_intervals`.
        n: Number of episodes behind every number.
    """
    lines = [f"{'metric':<16}{'rate':>8}{'ci_low':>8}{'ci_high':>9}{'n':>6}"]

    for key in RATE_KEYS:
        lines.append(
            f"{key:<16}{metrics[key]:>8.3f}{metrics[key + '_ci_low']:>8.3f}"
            f"{metrics[key + '_ci_high']:>9.3f}{n:>6d}"
        )

    lines.append("")
    lines.append(f"{'metric':<16}{'mean':>8}{'n':>6}")

    for key in MEAN_KEYS:
        lines.append(f"{key:<16}{metrics[key]:>8.3f}{n:>6d}")

    return "\n".join(lines)


@hydra.main(config_path="../configs", config_name="infer_rl", version_base=None)
def main(cfg: DictConfig) -> None:
    """Load the checkpoint, evaluate deterministically, print and log the table.

    Args:
        cfg: configs/infer_rl.yaml plus CLI overrides.
    """
    torch.set_num_threads(int(cfg.torch_threads))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_policy(cfg.checkpoint, device)
    meta = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)["policy_meta"]
    task = task_from_stored({**meta.get("task_overrides", {}), **OmegaConf.to_container(cfg.task)})
    randomization = Randomization(**OmegaConf.to_container(cfg.randomization))
    run = wandb.init(
        dir=wandb_dir(),
        project=cfg.wandb.project,
        entity=cfg.wandb.get("entity"),
        group=cfg.wandb.group,
        name=cfg.run_name,
        tags=list(cfg.wandb.tags),
        mode=cfg.wandb.mode,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    print(f"W&B run: {run.url}")
    ep_vecs = evaluate_gru_policy(
        model, task, randomization, int(cfg.episodes), int(cfg.seed_start), int(cfg.n_envs)
    )
    metrics = metrics_with_intervals(
        ep_vecs, task.success_tilt_limit_deg, task.success_needs_episode_end
    )
    print(format_table(metrics, len(ep_vecs)))
    run.log({f"eval_new_scene/{key}": value for key, value in metrics.items()})
    run.finish()


if __name__ == "__main__":
    main()
