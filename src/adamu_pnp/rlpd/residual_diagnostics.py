"""Checks of a trained residual critic that need no training: does it prefer a shifted action?

A critic that has only seen demo actions deviating from the base action as successes, and base
actions as the online seed, can learn "deviation means success". `critic_shift_gap` measures that
directly: the ensemble-mean Q of `a_base + shift` against `a_base` on states of base-only rollouts.
"""

import numpy as np
import torch
from torch import Tensor

from adamu_pnp.rlpd.residual_agent import ResidualSacAgent


def random_unit_directions(count: int, generator: np.random.Generator) -> np.ndarray:
    """(count, 3) unit vectors uniform on the sphere.

    Args:
        count: Number of vectors.
        generator: Source of randomness.
    """
    vectors = generator.normal(size=(count, 3))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@torch.no_grad()
def critic_shift_gap(
    agent: ResidualSacAgent, states: dict[str, Tensor], shift_m: float, n_directions: int, seed: int
) -> dict[str, float]:
    """How much the critic prefers `a_base + shift` over `a_base`, at the same states.

    Args:
        agent: Agent whose critic is probed.
        states: Fields obs (N, 31), a_base (N, 4) and chunk (N,) of N base-only states.
        shift_m: Length of the xyz shift of the hand goal [m].
        n_directions: Random shift directions tried per state.
        seed: Seed of the directions.

    Returns:
        n_states, n_pairs, fraction_q_higher (share of (state, direction) pairs with
        Q(s, a_base + d) > Q(s, a_base), ensemble mean), mean_gap and median_gap (shifted minus
        base), fraction_states_mostly_higher (states where most directions are higher), and the
        same fraction and mean over the minimum of the ensemble.
    """
    generator = np.random.default_rng(seed)
    obs, a_base, chunk = states["obs"], states["a_base"], states["chunk"]
    size = obs.shape[0]
    critic_obs = agent.critic_input(obs, chunk)
    q_base = agent.critic(critic_obs, agent.critic_action(a_base, obs))
    directions = torch.as_tensor(
        random_unit_directions(size * n_directions, generator),
        dtype=torch.float32,
        device=obs.device,
    ).reshape(size, n_directions, 3)
    gaps, min_gaps = [], []

    for k in range(n_directions):
        shifted = a_base.clone()
        shifted[:, :3] += shift_m * directions[:, k]
        q_shift = agent.critic(critic_obs, agent.critic_action(shifted, obs))
        gaps.append(q_shift.mean(dim=0) - q_base.mean(dim=0))
        min_gaps.append(q_shift.min(dim=0).values - q_base.min(dim=0).values)

    gap = torch.stack(gaps, dim=1)
    min_gap = torch.stack(min_gaps, dim=1)
    return {
        "n_states": float(size),
        "n_pairs": float(gap.numel()),
        "fraction_q_higher": float((gap > 0).float().mean()),
        "mean_gap": float(gap.mean()),
        "median_gap": float(gap.median()),
        "fraction_states_mostly_higher": float(((gap > 0).float().mean(dim=1) > 0.5).float().mean()),
        "min_member_fraction_q_higher": float((min_gap > 0).float().mean()),
        "min_member_mean_gap": float(min_gap.mean()),
        "q_base_mean": float(q_base.mean()),
    }
