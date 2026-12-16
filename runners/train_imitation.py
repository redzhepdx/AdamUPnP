"""Train an IL policy (ACT, Diffusion Policy, SmolVLA) on a split of a LeRobotDataset.

python3 runners/train_imitation.py imitation=diffusion dataset_root=experiments/data/imitation_datasets/manual
python3 runners/train_imitation.py imitation=diffusion preset=corrected dataset_root=experiments/data/imitation_datasets/corrected
"""

import hydra
from omegaconf import DictConfig

from adamu_pnp.imitation.training import run_training


@hydra.main(config_path="../configs", config_name="train_imitation", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run the training and print where the checkpoints are.

    Args:
        cfg: configs/train_imitation.yaml plus the selected configs/imitation/<model>.yaml, the preset
            and CLI overrides.
    """
    summary = run_training(cfg)
    print(summary)


if __name__ == "__main__":
    main()
