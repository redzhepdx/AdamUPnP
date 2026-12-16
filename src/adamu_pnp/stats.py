"""Small statistics helpers with no heavy imports (shared by RL and IL evaluation)."""

import numpy as np


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a success rate; well-behaved near 0 and 1.

    Args:
        successes: Number of successful episodes.
        trials: Number of episodes (> 0).
        z: Normal quantile; 1.96 gives 95 %.
    """
    rate = successes / trials
    denominator = 1 + z**2 / trials
    centre = (rate + z**2 / (2 * trials)) / denominator
    half_width = z * np.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / denominator

    return float(centre - half_width), float(centre + half_width)
