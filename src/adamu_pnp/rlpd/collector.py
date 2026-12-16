"""Online experience: step the vector env and push correctly flagged transitions to the buffer."""

from typing import Any

import numpy as np
import torch
from gymnasium.vector import AsyncVectorEnv

from adamu_pnp.rlpd.agent import SacAgent
from adamu_pnp.rlpd.buffers import TransitionBuffer


def finalise_transitions(
    next_obs: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    info: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """True next observations and terminal flags of one vector step.

    The env resets inside the step that ends an episode, so `next_obs` already holds the next
    episode's first observation there; the true last one is `info["final_obs"]`. A time-limit
    truncation is not a terminal (the critic bootstraps); a step that is both counts as terminal.

    Args:
        next_obs: (n, obs_dim) observations returned by the vector step.
        terminated: (n,) true episode ends.
        truncated: (n,) time-limit ends.
        info: Vector-env info with `final_obs` and its mask `_final_obs` on episode ends.

    Returns:
        (true next observations (n, obs_dim), terminal flags (n,) float32).
    """
    real_next = np.array(next_obs, dtype=np.float32, copy=True)
    done = np.logical_or(terminated, truncated)

    for i in np.flatnonzero(done):
        real_next[i] = np.asarray(info["final_obs"][i], dtype=np.float32)

    return real_next, terminated.astype(np.float32)


class VectorCollector:
    """Acts in a vector env with the agent and stores every transition in the online buffer."""

    def __init__(
        self,
        envs: AsyncVectorEnv,
        buffer: TransitionBuffer,
        agent: SacAgent,
        device: torch.device,
        seed: int,
    ) -> None:
        """Reset the envs.

        Args:
            envs: Vector env built with `make_vector_env` (in-env auto-reset, scripts collapsed).
            buffer: Online replay that receives the transitions.
            agent: Policy that picks the actions.
            device: Device of the agent.
            seed: Base reset seed; env i uses seed + i.
        """
        self.envs = envs
        self.buffer = buffer
        self.agent = agent
        self.device = device
        self.n_envs = envs.num_envs
        self.obs, _ = envs.reset(seed=[seed + i for i in range(self.n_envs)])

    def step(self, random_action: bool = False) -> np.ndarray:
        """One vector step: act, step the envs, store the transitions.

        Args:
            random_action: Uniform random actions in [-1, 1] instead of the policy.

        Returns:
            (k, len(EPISODE_KEYS)) summaries of the episodes that ended in this step (k may be 0).
        """

        if random_action:
            action = np.random.uniform(-1.0, 1.0, (self.n_envs, self.buffer.data["action"].shape[1]))
        else:
            obs_t = torch.as_tensor(self.obs, dtype=torch.float32, device=self.device)
            action = self.agent.act(obs_t).cpu().numpy()

        action = action.astype(np.float32)
        next_obs, reward, terminated, truncated, info = self.envs.step(action)
        real_next, terminal = finalise_transitions(next_obs, terminated, truncated, info)
        self.buffer.add_batch(self.obs, action, reward, real_next, terminal)
        self.obs = next_obs
        done = np.flatnonzero(np.logical_or(terminated, truncated))

        if len(done) == 0:
            return np.zeros((0, 0), dtype=np.float32)

        return np.stack([np.asarray(info["ep_vec"][i], dtype=np.float32) for i in done])
