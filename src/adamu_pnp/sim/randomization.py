"""Domain randomization: per-episode physics and perception perturbations.

A `Randomization` holds the ranges. At every reset the env draws one `EpisodeParams` dict from it
(`sample_episode_params`) and applies it to the MuJoCo model. The dict is stored with each recorded
episode, so a replay can rebuild the exact same physics.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Randomization:
    """Ranges for each perturbation. A (1, 1) scale or a 0 std means "off".

    Scales multiply the nominal model value; they are sampled uniformly per episode.
    """

    nut_mass_scale: tuple[float, float] = (1.0, 1.0)
    nut_friction_scale: tuple[float, float] = (1.0, 1.0)
    pad_friction_scale: tuple[float, float] = (1.0, 1.0)
    arm_kp_scale: tuple[float, float] = (1.0, 1.0)  # arm servo stiffness (and matching damping)
    spawn_margin: float = 0.0  # widen the nut start box by this much on every side [m]
    target_margin: float = 0.0  # widen the target jitter box by this much on every side [m]
    nut_pos_bias_std: float = 0.0  # std of a per-episode offset on the observed nut xy [m]
    nut_pos_bias_max: float = 1.0  # per-axis clip of that offset [m]; 1.0 = effectively none
    # std of Gaussian noise on the xyz action, per step [action units]
    action_noise_std: float = 0.0
    # Probability the nut starts tipped 90 degrees, standing on a side face.
    p_nut_on_side: float = 0.0
    # Probability the nut starts flat but upside-down (rotated 180 deg about a horizontal axis).
    p_nut_flipped: float = 0.0
    # Optional absolute start areas [m]; None keeps the task box widened by the margins above.
    # When set, the nut xy / target xy are drawn uniformly inside these (x range, y range).
    nut_x_range: tuple[float, float] | None = None
    nut_y_range: tuple[float, float] | None = None
    target_x_range: tuple[float, float] | None = None
    target_y_range: tuple[float, float] | None = None
    # Minimum nut-to-target xy distance at reset [m]; a closer nut is redrawn. 0 = no check.
    min_nut_target_dist: float = 0.0


def sample_episode_params(
    randomization: Randomization, rng: np.random.Generator
) -> dict[str, float]:
    """Draw one episode's perturbation values.

    Args:
        randomization: The ranges to draw from.
        rng: The env's generator, so the draw is fixed by the reset seed.

    Returns:
        Flat dict of floats, e.g. {"nut_mass_scale": 1.13, ..., "nut_pos_bias_x": 0.002}.
        The noise std is copied in so the dict alone describes the episode.
    """
    ranges = asdict(randomization)
    params = {}

    for key in ("nut_mass_scale", "nut_friction_scale", "pad_friction_scale", "arm_kp_scale"):
        low, high = ranges[key]
        params[key] = float(rng.uniform(low, high))

    # Always draw, even with std 0: every preset must consume the same random numbers, or a replay
    # with different ranges would see a different start pose for the same seed.
    bias = rng.normal(0.0, randomization.nut_pos_bias_std, 2)
    bias = np.clip(bias, -randomization.nut_pos_bias_max, randomization.nut_pos_bias_max)
    params["nut_pos_bias_x"] = float(bias[0])
    params["nut_pos_bias_y"] = float(bias[1])
    # Drawn every reset for the same reason: the random-number sequence must not depend on the preset.
    params["nut_on_side"] = float(rng.random() < randomization.p_nut_on_side)
    # Appended last so the draws above keep their positions in the stream.
    params["nut_flipped"] = float(rng.random() < randomization.p_nut_flipped)
    params["target_margin"] = float(randomization.target_margin)
    params["spawn_margin"] = float(randomization.spawn_margin)
    params["action_noise_std"] = float(randomization.action_noise_std)

    # Only present when set, so params of the presets without them stay exactly as before.
    for name in ("nut_x", "nut_y", "target_x", "target_y"):
        area = ranges[f"{name}_range"]

        if area is not None:
            params[f"{name}_lo"], params[f"{name}_hi"] = float(area[0]), float(area[1])

    if randomization.min_nut_target_dist > 0:
        params["min_nut_target_dist"] = float(randomization.min_nut_target_dist)

    return params
