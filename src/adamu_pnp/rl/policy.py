"""Recurrent actor-critic for PPO: observation normalization, MLP encoder, GRU, Gaussian actor, value."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal

from adamu_pnp.sim.env import STATE_DIM, STATE_LAYOUT
from adamu_pnp.sim.scene import NUT_HALF_H, TABLE_TOP_Z

OBS_CLIP = 10.0  # normalized observations are clipped to +-this
LOG_STD_MIN, LOG_STD_MAX = -5.0, 1.0


class ActOutput(NamedTuple):
    """Result of one policy step for a batch of environments."""

    action: Tensor  # (B, A) in [-1, 1]
    log_prob: Tensor  # (B,) of the unclipped Gaussian sample; 0 when deterministic
    value: Tensor  # (B,)
    hidden: Tensor  # (B, H) GRU state after consuming the observation
    raw_action: Tensor  # (B, A) the sample before clipping; PPO log-probs are of this value


class RunningMeanStd(nn.Module):
    """Running mean and variance of a vector stream; the statistics are buffers, so they are saved."""

    def __init__(self, size: int) -> None:
        """Start from mean 0 and variance 1 with a tiny pseudo-count.

        Args:
            size: Length of the vectors that are normalized.
        """
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, batch: Tensor) -> None:
        """Merge a batch into the statistics (parallel-variance formula).

        Args:
            batch: (B, size) raw values.
        """
        batch_mean = batch.mean(0)
        batch_var = batch.var(0, unbiased=False)
        batch_count = batch.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total
        )
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    def normalize(self, values: Tensor) -> Tensor:
        """(..., size) raw -> (..., size) zero-mean, unit-variance, clipped to +-OBS_CLIP.

        Args:
            values: Raw vectors with the statistics' size on the last axis.
        """
        return ((values - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-OBS_CLIP, OBS_CLIP)


OBS_FEATURE_MODES = ("raw", "engineered")
ENGINEERED_DIM = 32
REST_Z = TABLE_TOP_Z + NUT_HALF_H
HEX_FOLDS = 6  # a hex nut looks the same after 60 degrees, so yaw enters as sin/cos of 6 * yaw


def engineered_features(obs: Tensor) -> Tensor:
    """Relative privileged features (..., ENGINEERED_DIM) from the 31-d observation.

    Differences are scaled so 1 unit = 10 cm, plus two xy offsets at 1 unit = 1 cm clipped to
    [-1, 1] for mm-scale precision. The nut axis enters as sign-free products (both hex faces look
    alike) and `flipped` says which face points up. Arm joint angles and velocities are dropped.

    Layout: ee - workspace centre (3), jaw (1), ee - nut (3), nut - target xy (2), ee - target (3),
    nut lift (1), ee height (1), sin/cos(6 yaw) (2), axis products (5), flipped (1),
    fine nut - target xy (2), fine ee - nut xy (2), prev action (4), hand-nut xy distance (1),
    nut-target xy distance (1).

    Args:
        obs: (..., 31) raw observation, see env.STATE_LAYOUT.
    """
    ee = obs[..., STATE_LAYOUT["ee_pos"]]
    jaw = obs[..., STATE_LAYOUT["jaw"]]
    nut = obs[..., STATE_LAYOUT["nut_pos"]]
    quat = obs[..., STATE_LAYOUT["nut_quat"]]
    target_xy = obs[..., STATE_LAYOUT["target_xy"]]
    prev_action = obs[..., STATE_LAYOUT["prev_action"]]
    target = torch.cat([target_xy, torch.full_like(target_xy[..., :1], REST_Z)], dim=-1)
    ee_minus_nut = ee - nut
    target_minus_nut_xy = target_xy - nut[..., :2]
    w, x, y, z = quat.unbind(-1)
    # Nut local x and z axes in the world frame (columns 0 and 2 of the rotation matrix).
    x_axis_x, x_axis_y = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    ax, ay, az = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
    yaw = torch.atan2(x_axis_y, x_axis_x)
    centre = ee.new_tensor([0.42, -0.2, TABLE_TOP_Z])
    features = [
        ee - centre,
        10 * jaw,
        10 * -ee_minus_nut,
        10 * target_minus_nut_xy,
        10 * (ee - target),
        10 * (nut[..., 2:] - REST_Z),
        10 * (ee[..., 2:] - TABLE_TOP_Z),
        torch.sin(HEX_FOLDS * yaw).unsqueeze(-1),
        torch.cos(HEX_FOLDS * yaw).unsqueeze(-1),
        torch.stack([ax * ax - ay * ay, 2 * ax * ay, az * az, az * ax, az * ay], dim=-1),
        (az < 0).to(obs.dtype).unsqueeze(-1),
        (100 * target_minus_nut_xy).clamp(-1, 1),
        (-100 * ee_minus_nut[..., :2]).clamp(-1, 1),
        prev_action,
        10 * ee_minus_nut[..., :2].norm(dim=-1, keepdim=True),
        10 * target_minus_nut_xy.norm(dim=-1, keepdim=True),
    ]
    return torch.cat(features, dim=-1)


def _mlp(sizes: list[int], activation: type[nn.Module]) -> nn.Sequential:
    """Linear layers with `activation` between them (none after the last).

    Args:
        sizes: Layer widths [in, hidden..., out].
        activation: Module class instantiated between linear layers.
    """
    layers: list[nn.Module] = []

    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))

        if i < len(sizes) - 2:
            layers.append(activation())

    return nn.Sequential(*layers)


class GruActorCritic(nn.Module):
    """obs -> running normalization -> MLP encoder -> GRU cell -> Gaussian actor + value head.

    The GRU state `hidden` is explicit everywhere (never stored in the module), so the same
    weights serve vectorised rollouts, BPTT chunks and a one-off takeover mid-episode.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int = 256,
        encoder_sizes: tuple[int, ...] = (256,),
        head_size: int = 128,
        log_std_init: float = -0.5,
        state_dependent_log_std: bool = False,
        obs_features: str = "raw",
    ) -> None:
        """Build the layers.

        Args:
            obs_dim: Raw observation length (read it from the env's observation space).
            act_dim: Action length; the mean is clipped to [-1, 1] only when acting.
            hidden_size: GRU state size.
            encoder_sizes: Widths of the MLP in front of the GRU (ReLU between layers).
            head_size: Width of the one hidden layer in each of actor and value heads.
            log_std_init: Initial log standard deviation of the action noise.
            state_dependent_log_std: Predict log-std from the GRU output instead of a free parameter.
            obs_features: "raw" feeds the observation as is; "engineered" feeds
                `engineered_features` (needs the 31-d state observation).

        Raises:
            ValueError: If `obs_features` is unknown or does not fit `obs_dim`.
        """
        super().__init__()

        if obs_features not in OBS_FEATURE_MODES:
            raise ValueError(f"obs_features must be one of {OBS_FEATURE_MODES}, got {obs_features}")

        if obs_features == "engineered" and obs_dim != STATE_DIM:
            raise ValueError(f"engineered features need a {STATE_DIM}-d observation, got {obs_dim}")

        self.obs_features = obs_features
        input_dim = ENGINEERED_DIM if obs_features == "engineered" else obs_dim
        self.obs_dim, self.act_dim, self.hidden_size = obs_dim, act_dim, hidden_size
        self.state_dependent_log_std = state_dependent_log_std
        self.obs_rms = RunningMeanStd(input_dim)
        self.encoder = _mlp([input_dim, *encoder_sizes], nn.ReLU)
        self.gru = nn.GRUCell(encoder_sizes[-1], hidden_size)
        out_dim = act_dim * (2 if state_dependent_log_std else 1)
        self.actor = _mlp([hidden_size, head_size, out_dim], nn.Tanh)
        self.critic = _mlp([hidden_size, head_size, 1], nn.Tanh)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)
        nn.init.zeros_(self.critic[-1].bias)

        if state_dependent_log_std:
            with torch.no_grad():
                self.actor[-1].bias[act_dim:] = log_std_init
        else:
            self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def initial_state(self, batch: int, device: torch.device | str | None = None) -> Tensor:
        """(batch, hidden_size) zeros: the state at the start of an episode.

        Args:
            batch: Number of parallel sequences.
            device: Where to allocate; defaults to the weights' device.
        """
        return torch.zeros(batch, self.hidden_size, device=device or self.gru.weight_hh.device)

    def featurize(self, obs: Tensor) -> Tensor:
        """Policy input features: the raw observation or the engineered relative features.

        Args:
            obs: (..., obs_dim) raw observation.
        """
        return engineered_features(obs) if self.obs_features == "engineered" else obs

    def update_obs_stats(self, obs: Tensor) -> None:
        """Merge raw observations into the running statistics (of the features).

        Args:
            obs: (B, obs_dim) raw observations.
        """
        self.obs_rms.update(self.featurize(obs))

    def normalize(self, obs: Tensor) -> Tensor:
        """Features of the observation, then the running statistics.

        Args:
            obs: (..., obs_dim) raw observation.
        """
        return self.obs_rms.normalize(self.featurize(obs))

    def step_features(self, norm_obs: Tensor, hidden: Tensor, first: Tensor | None) -> Tensor:
        """One GRU step: the new state (B, H).

        Args:
            norm_obs: (B, obs_dim) normalized observation.
            hidden: (B, H) state before this observation.
            first: (B,) 1.0 where this observation starts an episode (state is zeroed first); None = no resets.
        """

        if first is not None:
            hidden = hidden * (1.0 - first.unsqueeze(-1).to(hidden.dtype))

        return self.gru(self._encode(norm_obs), hidden)

    def _encode(self, norm_obs: Tensor) -> Tensor:
        """MLP encoder with ReLU on the output too, so the GRU sees a non-negative feature.

        Args:
            norm_obs: (B, obs_dim) normalized observation.
        """
        return F.relu(self.encoder(norm_obs))

    def heads(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Actor mean, log-std and value from GRU outputs.

        Args:
            features: (..., H) GRU state.

        Returns:
            mean (..., A), log_std (..., A) clamped to [LOG_STD_MIN, LOG_STD_MAX], value (...).
        """
        out = self.actor(features)

        if self.state_dependent_log_std:
            mean, log_std = out[..., : self.act_dim], out[..., self.act_dim :]
        else:
            mean, log_std = out, self.log_std.expand_as(out)

        return mean, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX), self.critic(features).squeeze(-1)

    @torch.no_grad()
    def mean_log_std(self) -> float:
        """Mean action log-std (at a zero GRU state when it is state dependent), for logging."""
        zeros = torch.zeros(1, self.hidden_size, device=self.gru.weight_hh.device)
        return float(self.heads(zeros)[1].mean())

    def forward_sequence(
        self, norm_obs: Tensor, first: Tensor, hidden: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run a chunk with BPTT, zeroing the state wherever an episode starts.

        Args:
            norm_obs: (L, B, obs_dim) normalized observations.
            first: (L, B) 1.0 where the observation is the first of an episode.
            hidden: (B, H) state before the first step of the chunk (stored at collection).

        Returns:
            mean (L, B, A), log_std (L, B, A), value (L, B), final state (B, H).
        """
        states = []

        for t in range(norm_obs.shape[0]):
            hidden = self.step_features(norm_obs[t], hidden, first[t])
            states.append(hidden)

        mean, log_std, value = self.heads(torch.stack(states))
        return mean, log_std, value, hidden

    @torch.no_grad()
    def act(
        self,
        obs: Tensor,
        hidden: Tensor,
        first: Tensor | None = None,
        deterministic: bool = True,
        update_stats: bool = False,
    ) -> ActOutput:
        """One step for a batch of raw observations, with explicit state.

        Args:
            obs: (B, obs_dim) raw observation.
            hidden: (B, H) state before this observation (`initial_state` at episode start).
            first: (B,) 1.0 where an episode starts, to zero that row's state; None = keep it.
            deterministic: Return the clipped mean instead of a sample.
            update_stats: Feed `obs` into the running statistics first (training collection only).
        """

        if update_stats:
            self.update_obs_stats(obs)

        norm = self.normalize(obs)
        hidden = self.step_features(norm, hidden, first)
        mean, log_std, value = self.heads(hidden)

        if deterministic:
            return ActOutput(mean.clamp(-1, 1), torch.zeros_like(value), value, hidden, mean)

        dist = Normal(mean, log_std.exp())
        raw = dist.sample()
        return ActOutput(raw.clamp(-1, 1), dist.log_prob(raw).sum(-1), value, hidden, raw)

    @torch.no_grad()
    def value_of(self, obs: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Value of a raw observation and the state after it, without touching the statistics.

        Args:
            obs: (B, obs_dim) raw observation.
            hidden: (B, H) state before it.
        """
        hidden = self.step_features(self.normalize(obs), hidden, None)
        return self.heads(hidden)[2], hidden

    @torch.no_grad()
    def warm_start_hidden(self, obs_history: Tensor) -> Tensor:
        """State after reading an observation history, for a takeover mid-episode.

        Args:
            obs_history: (T, obs_dim) or (B, T, obs_dim) raw observations from the episode start
                up to, but NOT including, the one the policy is about to act on; oldest first.

        Returns:
            (B, H) state to pass to `act` together with the current observation (B = 1 for 2-d input).
        """

        if obs_history.dim() == 2:
            obs_history = obs_history.unsqueeze(0)

        hidden = self.initial_state(obs_history.shape[0], obs_history.device)

        for t in range(obs_history.shape[1]):
            hidden = self.step_features(self.normalize(obs_history[:, t]), hidden, None)

        return hidden
