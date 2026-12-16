"""Train the recurrent (GRU) PPO agent on the pick-and-place scene from scratch.

python3 runners/train_rl.py
Continue a run (weights, optimizer, step counters; n_envs may change if n_envs x rollout_len stays):
python3 runners/train_rl.py +resume_from=<out_dir>/checkpoints/last.ckpt
"""

import hydra
from omegaconf import DictConfig

from adamu_pnp.rl.training import train_gru_ppo


@hydra.main(config_path="../configs", config_name="train_rl", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train and print the best checkpoint path.

    Args:
        cfg: configs/train_rl.yaml plus CLI overrides.
    """
    train_gru_ppo(cfg, cfg.get("resume_from"))


if __name__ == "__main__":
    main()
