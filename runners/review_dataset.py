"""Watch every episode of a dataset in a window, flag the bad ones, then remove them from training.

python3 runners/review_dataset.py
python3 runners/review_dataset.py dataset_root=experiments/data/il_datasets/manual_plus_corrected
python3 runners/review_dataset.py remove_flagged=true

Keys: Right/N next, Left/P previous, Space pause, ,/. step a frame, Up/Down speed, F flag or unflag,
G then digits then Enter go to an episode, 0 all, 1 manual demos, 2 policy corrections, 3 flagged,
Esc quit. F only records the episode. remove_flagged=true takes the recorded episodes out of
splits.json (the old file stays as splits.json.bak) and opens no window.
"""

import os

# A GL-accelerated SDL window shows black on some X11 compositors; must precede the pygame import.
os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
os.environ.setdefault("SDL_RENDER_DRIVER", "software")

from pathlib import Path

import hydra
import pygame
from omegaconf import DictConfig

from adamu_pnp.data.dataset_review import ReviewDataset, read_flags, remove_from_splits
from adamu_pnp.data.dataset_review_view import Reviewer, ReviewWindow


@hydra.main(config_path="../configs", config_name="review_dataset", version_base=None)
def main(cfg: DictConfig) -> None:
    """Open the reviewer, or remove the flagged episodes.

    Args:
        cfg: configs/review_dataset.yaml plus CLI overrides.
    """
    root = Path(hydra.utils.to_absolute_path(cfg.dataset_root))
    review_dir = Path(hydra.utils.to_absolute_path(cfg.review_dir))
    flags_path = review_dir / f"flags_{root.name}.json"

    if cfg.remove_flagged:
        flagged = read_flags(flags_path)

        if not flagged:
            print(f"nothing flagged in {flags_path}", flush=True)
            return

        removed = remove_from_splits(root, flagged)
        print(f"flagged {sorted(flagged)}; removed per split: {removed}", flush=True)
        return

    reviewer = Reviewer(ReviewDataset(root), flags_path)
    window = ReviewWindow(reviewer, f"Dataset review: {root.name}")
    clock = pygame.time.Clock()

    while window.pump():
        reviewer.update(clock.tick(cfg.fps_cap) / 1000.0)
        window.draw()

    window.close()
    print(f"{len(reviewer.flagged)} flagged, saved in {flags_path}", flush=True)


if __name__ == "__main__":
    main()
