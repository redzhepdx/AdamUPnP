"""ADAM-U nut pick-and-place: MuJoCo env, randomization, teachers, demo storage and VLA wrapper."""

import gymnasium as gym

from adamu_pnp import paths  # noqa: F401  (exports EXPERIMENTS_ROOT for the Hydra configs)
from adamu_pnp.sim.env import STATE_DIM, STATE_LAYOUT, AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

__all__ = ["STATE_DIM", "STATE_LAYOUT", "AdamUPickPlaceEnv", "Randomization", "TaskConfig"]

gym.register(id="AdamUPickPlace-v0", entry_point="adamu_pnp.sim.env:AdamUPickPlaceEnv")
