"""Train a residual RLPD agent on a frozen Diffusion Policy.

python3 runners/train_residual_rlpd.py phase=all base.checkpoint=<pretrained_model> \
    base.dataset=<imitation dataset> offline.path=<residual npz>
Smoke: add wandb.mode=disabled run_name=residual_smoke online.seed_transitions=200 warmup.steps=50 \
    total_steps=200 eval.every_steps=200 eval.episodes=4 n_envs=2
"""

import hydra
from omegaconf import DictConfig

from adamu_pnp.rlpd.residual_training import train_residual_rlpd


@hydra.main(config_path="../configs", config_name="train_residual_rlpd", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run the configured phase.

    Args:
        cfg: configs/train_residual_rlpd.yaml plus CLI overrides.
    """
    train_residual_rlpd(cfg)


if __name__ == "__main__":
    main()
