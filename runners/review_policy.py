"""Review a policy in a window and correct it by hand (C = human takes over, C again = policy resumes).

python3 runners/review_policy.py checkpoint=<run>/checkpoints/<step>/pretrained_model dataset_root=<dataset>
python3 runners/review_policy.py checkpoint=<...> dataset_root=<dataset> seed=8000123
MUJOCO_GL=egl python3 runners/review_policy.py checkpoint=<...> dataset_root=<...> headless=true script=<keys.json>

Keys: C take over / hand back, Space pause, Enter save, Backspace or D discard, N next random seed,
R redo the seed, E end the episode, Esc quit. Human driving: arrows x/y, W/S z, G gripper, = / - speed.
Viewer camera (big pane, human only): left-drag orbit, right-drag or Shift-drag pan, wheel zoom;
I/J/K/L orbit, U/O zoom, V next preset view. playback.sync=true runs the old synchronous loop.
"""

import os
import sys
from pathlib import Path

# Import-order hack, must stay above every mujoco / pygame import: with a window open, EGL clashes
# with SDL on X11, so mujoco renders through glfw and SDL stays on the software path.
if "headless=true" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "glfw")
    os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
    os.environ.setdefault("SDL_RENDER_DRIVER", "software")

import hydra
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.imitation.live_play import LiveSession
from adamu_pnp.imitation.review_policy import default_run_name, read_key_script, run_review


@hydra.main(config_path="../configs", config_name="review_policy", version_base=None)
def main(cfg: DictConfig) -> None:
    """Load the policy and run the review loop.

    Args:
        cfg: configs/review_policy.yaml plus CLI overrides.

    Raises:
        ValueError: If `scene` is unknown or a headless run has no key script.
    """
    checkpoint = Path(cfg.checkpoint).resolve()
    scenes = {name: Path(path) for name, path in cfg.scenes.items()}

    if cfg.scene not in scenes:
        raise ValueError(f"scene={cfg.scene} is not one of {list(scenes)}")

    if cfg.headless and not cfg.script:
        raise ValueError("headless=true needs script=<keys.json> (no window to read keys from)")

    session = LiveSession(
        checkpoint, Path(cfg.dataset_root), scenes, cfg.n_action_steps, cfg.fast_sampler,
        cfg.p_nut_on_side, cfg.success_any_resting_pose,
    )  # fmt: skip
    out_dir = Path(cfg.out_root) / (cfg.run_name or default_run_name(cfg.policy))
    saved = run_review(
        session, cfg.scene, cfg.seed, out_dir, cfg.policy, checkpoint,
        OmegaConf.to_container(cfg.keyboard), read_key_script(Path(cfg.script) if cfg.script else None),
        bool(cfg.headless), OmegaConf.to_container(cfg.playback),
    )  # fmt: skip
    session.close()
    print(f"saved {saved} episodes under {out_dir}")


if __name__ == "__main__":
    main()
