"""Train an RLPD agent (SAC + offline data) on the pick-and-place env.

python3 runners/train_rlpd.py offline.path=experiments/data/rlpd/corrected.npz
Smoke: add total_steps=3000 n_envs=2 eval.n_envs=2 eval.episodes=4 eval.every_steps=1500 \
    wandb.mode=disabled run_name=rlpd_smoke
"""

import hydra
from omegaconf import DictConfig

from adamu_pnp.rlpd.training import train_rlpd


@hydra.main(config_path="../configs", config_name="train_rlpd", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train and print the best checkpoint path.

    Args:
        cfg: configs/train_rlpd.yaml plus CLI overrides.
    """
    train_rlpd(cfg)


if __name__ == "__main__":
    main()
