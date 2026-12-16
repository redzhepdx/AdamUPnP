"""Policy wrappers and checkpoint plumbing shared by the failure-state, demo and render tools.

An agent is anything with `start(obs_history)` and `act(obs)`. `GruAgent` wraps a trained
`GruActorCritic` with its own hidden state, so one agent object serves one episode at a time on CPU.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from adamu_pnp.rl.module import load_policy
from adamu_pnp.rl.policy import GruActorCritic
from adamu_pnp.sim.task import TaskConfig, task_from_stored


class Agent(Protocol):
    """What the collection loops need from a policy."""

    def start(self, obs_history: np.ndarray | None) -> None:
        """Reset the memory, optionally warm-started on past observations.

        Args:
            obs_history: (T, 31) past raw observations to warm the memory with; None starts
                cold.
        """

    def act(self, obs: np.ndarray) -> np.ndarray:
        """(31,) raw observation -> (4,) action in [-1, 1].

        Args:
            obs: (31,) raw observation.
        """


class GruAgent:
    """A GRU policy with an explicit hidden state, acting on one observation at a time."""

    def __init__(self, model: GruActorCritic, deterministic: bool = True) -> None:
        """Wrap a policy.

        Args:
            model: Policy in eval mode, on CPU.
            deterministic: Act with the clipped mean (smooth demos) instead of sampling.
        """
        self.model = model
        self.deterministic = deterministic
        self.hidden = model.initial_state(1)

    def start(self, obs_history: np.ndarray | None) -> None:
        """Zero the state, or read `obs_history` first so a mid-episode takeover has context.

        Args:
            obs_history: (T, 31) raw observations before the one acted on next, oldest first;
                None or empty = start from zeros.

        Args:
            obs_history: (T, 31) past raw observations to warm the memory with; None starts
                cold.
        """

        if obs_history is None or len(obs_history) == 0:
            self.hidden = self.model.initial_state(1)
            return

        history = torch.as_tensor(np.asarray(obs_history), dtype=torch.float32)
        self.hidden = self.model.warm_start_hidden(history)

    def act(self, obs: np.ndarray) -> np.ndarray:
        """One step; the hidden state advances.

        Args:
            obs: (31,) raw observation.

        Args:
            obs: (31,) raw observation.
        """
        obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0)
        out = self.model.act(obs_t, self.hidden, deterministic=self.deterministic)
        self.hidden = out.hidden
        return out.action[0].numpy().astype(np.float32)


class JawDebounceAgent:
    """Holds the executed jaw command until the wrapped policy asks for the other state long enough.

    The jaw state is closed while the command is > 0. A command on the other side of 0 from the held
    state is replaced by the last executed jaw value until it has lasted `hold_steps` steps in a
    row; then the state flips and the command passes. A command on the held side passes unchanged,
    so a chatter of short opposite commands never reaches the env.
    """

    def __init__(self, agent: Agent, hold_steps: int) -> None:
        """Wrap a policy.

        Args:
            agent: Policy whose jaw command (action[3], -1 open .. +1 closed) is debounced.
            hold_steps: Consecutive steps an opposite command must last to flip the state; 0 passes
                every command through.
        """
        self.agent = agent
        self.hold_steps = hold_steps
        self._closed = False
        self._pending = 0
        self._last_jaw = -1.0

    def start(self, obs_history: np.ndarray | None) -> None:
        """Reset the wrapped policy and the jaw state (open).

        Args:
            obs_history: (T, 31) past raw observations; passed on to the wrapped policy.
        """
        self.agent.start(obs_history)
        self._closed = False
        self._pending = 0
        self._last_jaw = -1.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        """The wrapped policy's action with the debounced jaw command.

        Args:
            obs: (31,) raw observation.
        """
        action = self.agent.act(obs)

        if self.hold_steps <= 0:
            return action

        if (action[3] > 0) == self._closed:
            self._pending = 0
        else:
            self._pending += 1

            if self._pending >= self.hold_steps:
                self._closed = not self._closed
                self._pending = 0
            else:
                action[3] = self._last_jaw

        self._last_jaw = float(action[3])
        return action


def load_agent(path: str | Path, deterministic: bool = True) -> GruAgent:
    """Load a checkpoint as a CPU agent.

    Args:
        path: `.ckpt` with `policy_meta` (see rl.module.load_policy).
        deterministic: See `GruAgent`.
    """
    return GruAgent(load_policy(path, "cpu"), deterministic)


def task_for_collection(checkpoint: str | Path, overrides: dict[str, Any]) -> TaskConfig:
    """The checkpoint's training task with the curriculum off and `overrides` on top.

    A checkpoint trained before the rate limiter and the scripted retreat existed gets both off
    (see task.LEGACY_FIELDS); `overrides` can switch them on.

    Args:
        checkpoint: Policy checkpoint whose `policy_meta["task_overrides"]` seeds the task.
        overrides: TaskConfig field overrides applied last (e.g. success_xy_tol).
    """
    meta = torch.load(checkpoint, map_location="cpu", weights_only=False)["policy_meta"]
    task = task_from_stored(meta.get("task_overrides", {}))
    return replace(task, p_start_held=0.0, **overrides)
