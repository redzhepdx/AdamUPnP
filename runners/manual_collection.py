"""Teleoperate the robot by hand in a pygame window and record demos.

python3 runners/manual_collection.py out_root=experiments/data/manual/batch_1 n_episodes=50
python3 runners/manual_collection.py input=keyboard

Each episode starts from a fresh scene (seed_start, seed_start + 1, ...). The task is the `task:`
block of configs/manual_collection.yaml. input=mouse (default) drags a goal circle; input=keyboard,
gamepad or auto use the keyboard and/or a gamepad. Controls are printed at start.
"""

import itertools
import os

# Import-order hack, must stay above every mujoco / pygame import. EGL clashes with the SDL window
# on X11, so mujoco renders through glfw. SDL must not use OpenGL for the window: a GL-accelerated
# SDL framebuffer next to MuJoCo's GLFW context shows a black window on X11 (mutter).
os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
os.environ.setdefault("SDL_RENDER_DRIVER", "software")

from dataclasses import replace
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from adamu_pnp.data.agents import load_agent
from adamu_pnp.data.manual import (
    KEYBOARD_HELP,
    MOUSE_HELP,
    GoalTarget,
    JoystickReader,
    KeyboardInput,
    ManualInput,
    ManualSession,
    ManualStart,
    find_joystick,
    joystick_info,
)
from adamu_pnp.data.manual_view import ManualWindow
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig


@hydra.main(config_path="../configs", config_name="manual_collection", version_base=None)
def main(cfg: DictConfig) -> None:
    """Build the env, the input and the starts, then run the session.

    Args:
        cfg: configs/manual_collection.yaml plus CLI overrides.

    Raises:
        ValueError: If `input` is unknown or no gamepad is found for input=gamepad.
    """
    task = TaskConfig(**OmegaConf.to_container(cfg.task))
    rand = Randomization(**OmegaConf.to_container(cfg.rand))
    rand = replace(rand, action_noise_std=0.0)
    seeds = cfg.seeds or itertools.count(int(cfg.seed_start))  # fresh scenes until enough are stored
    starts = (ManualStart("manual_new", int(s), None, None) for s in seeds)
    print(f"store {cfg.n_episodes} episodes, up to {task.max_steps} steps each", flush=True)

    if cfg.input not in ("mouse", "auto", "gamepad", "keyboard"):
        raise ValueError(f"input must be mouse, auto, gamepad or keyboard, got {cfg.input}")

    path = None if cfg.input in ("mouse", "keyboard") else find_joystick(cfg.joystick)

    if cfg.input == "gamepad" and path is None:
        raise ValueError("input=gamepad but no gamepad was found (see joystick=)")

    reader = JoystickReader(path) if path else None  # the keyboard stays active either way

    if path:
        print("joystick:", path, joystick_info(path), flush=True)

    keyboard = KeyboardInput(tuple(cfg.speeds), int(cfg.speed_index), float(cfg.fine_scale))
    target = GoalTarget(task.ee_low, task.ee_high) if cfg.input == "mouse" else None
    manual_input = ManualInput(
        reader, keyboard, OmegaConf.to_container(cfg.pad), float(cfg.accel_s), float(cfg.decel_s),
        task.max_delta, float(cfg.servo_gain), float(cfg.max_lag), target,
        task.action_rate_limit, float(cfg.servo_damping),
    )  # fmt: skip
    env = AdamUPickPlaceEnv(task, rand)
    window = (
        ManualWindow(
            env,
            keyboard,
            OmegaConf.to_container(cfg.camera),
            MOUSE_HELP if target else KEYBOARD_HELP,
            target,
        )
        if cfg.window
        else None
    )
    agent = load_agent(cfg.policy_checkpoint) if cfg.policy_checkpoint else None
    print(f"policy on P: {cfg.policy_checkpoint or 'disabled'}", flush=True)
    session = ManualSession(
        env, manual_input, Path(cfg.out_root), bool(cfg.save_failures), window,
        bool(cfg.realtime), float(cfg.pause_s), agent, bool(cfg.ask_save),
    )  # fmt: skip

    try:
        session.run(starts, int(cfg.n_episodes))
    finally:
        if window is not None:
            window.close()

        env.close()


if __name__ == "__main__":
    main()
