"""Actor and batched critic ensemble for state-based SAC / RLPD."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
OBS_CLIP = 10.0


class ObsNormalizer(nn.Module):
    """Fixed per-dimension standardisation, fitted once on the offline observations."""

    def __init__(self, obs_dim: int) -> None:
        """Identity until `fit` is called.

        Args:
            obs_dim: Observation size.
        """
        super().__init__()
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("std", torch.ones(obs_dim))

    def fit(self, obs: Tensor, min_std: float = 1e-2) -> None:
        """Store the mean and std of `obs`.

        Args:
            obs: (N, obs_dim) raw observations.
            min_std: Floor on the std, so near-constant dimensions do not blow up.
        """
        self.mean.copy_(obs.mean(0))
        self.std.copy_(obs.std(0).clamp_min(min_std))

    def forward(self, obs: Tensor) -> Tensor:
        """(..., obs_dim) raw -> standardised and clipped to +-OBS_CLIP.

        Args:
            obs: Raw observations.
        """
        return ((obs - self.mean) / self.std).clamp(-OBS_CLIP, OBS_CLIP)


class EnsembleLinear(nn.Module):
    """E independent linear layers applied with one batched matmul."""

    def __init__(self, n_members: int, in_features: int, out_features: int) -> None:
        """Initialise every member like `nn.Linear` (uniform +-1/sqrt(in)).

        Args:
            n_members: Ensemble size E.
            in_features: Input width.
            out_features: Output width.
        """
        super().__init__()
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(
            torch.empty(n_members, in_features, out_features).uniform_(-bound, bound)
        )
        self.bias = nn.Parameter(torch.empty(n_members, 1, out_features).uniform_(-bound, bound))

    def forward(self, x: Tensor, members: Tensor | None = None) -> Tensor:
        """(E, B, in) -> (E, B, out), or (len(members), B, out) for a member subset.

        Args:
            x: Per-member input; the leading dim equals the number of selected members.
            members: Member indices to use; None uses all of them.
        """
        weight, bias = self.weight, self.bias

        if members is not None:
            weight, bias = weight[members], bias[members]

        return torch.baddbmm(bias, x, weight)


class EnsembleLayerNorm(nn.Module):
    """LayerNorm with its own scale and shift per ensemble member."""

    def __init__(self, n_members: int, features: int) -> None:
        """Identity affine at start.

        Args:
            n_members: Ensemble size E.
            features: Normalised width.
        """
        super().__init__()
        self.features = features
        self.weight = nn.Parameter(torch.ones(n_members, 1, features))
        self.bias = nn.Parameter(torch.zeros(n_members, 1, features))

    def forward(self, x: Tensor, members: Tensor | None = None) -> Tensor:
        """(E, B, features) -> same shape.

        Args:
            x: Per-member activations.
            members: Member indices to use; None uses all of them.
        """
        weight, bias = self.weight, self.bias

        if members is not None:
            weight, bias = weight[members], bias[members]

        return F.layer_norm(x, (self.features,)) * weight + bias


class EnsembleCritic(nn.Module):
    """E Q-networks (obs, action) -> Q, each Linear -> LayerNorm -> ReLU, evaluated in one pass."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: tuple[int, ...] = (256, 256),
        n_members: int = 10,
    ) -> None:
        """Build the ensemble.

        Args:
            obs_dim: Observation size (already standardised by the caller).
            act_dim: Action size.
            hidden_sizes: Width of each hidden layer.
            n_members: Ensemble size E.
        """
        super().__init__()
        self.n_members = n_members
        widths = [obs_dim + act_dim, *hidden_sizes]
        self.linears = nn.ModuleList(
            [EnsembleLinear(n_members, widths[i], widths[i + 1]) for i in range(len(hidden_sizes))]
        )
        self.norms = nn.ModuleList([EnsembleLayerNorm(n_members, w) for w in hidden_sizes])
        self.head = EnsembleLinear(n_members, widths[-1], 1)

    def forward(self, obs: Tensor, action: Tensor, members: Tensor | None = None) -> Tensor:
        """Q values of every (or a subset of) member: (B, obs_dim), (B, act_dim) -> (E', B).

        Args:
            obs: (B, obs_dim) standardised observations.
            action: (B, act_dim) actions in [-1, 1].
            members: (k,) member indices; None = all E.
        """
        count = self.n_members if members is None else len(members)
        x = torch.cat([obs, action], dim=-1).unsqueeze(0).expand(count, -1, -1)

        for linear, norm in zip(self.linears, self.norms):
            x = F.relu(norm(linear(x, members), members))

        return self.head(x, members).squeeze(-1)


class TanhGaussianActor(nn.Module):
    """State-dependent diagonal Gaussian squashed by tanh into [-1, 1]."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: tuple[int, ...] = (256, 256),
        zero_init_mean: bool = False,
        log_std_init: float | None = None,
        log_std_max: float = LOG_STD_MAX,
    ) -> None:
        """Build the MLP trunk and the mean / log-std head.

        Args:
            obs_dim: Observation size (already standardised by the caller).
            act_dim: Action size.
            hidden_sizes: Width of each hidden layer.
            zero_init_mean: Zero the weights and bias of the mean half of the head, so the
                deterministic action is tanh(0) = 0 for every input at initialisation.
            log_std_init: When set, the log-std half of the head starts with zero weights and this
                bias, so the initial std is the same for every input; None keeps the default init.
            log_std_max: Upper clamp of the pre-tanh log-std; caps the exploration noise.
        """
        super().__init__()
        self.log_std_max = log_std_max
        layers: list[nn.Module] = []
        width = obs_dim

        for size in hidden_sizes:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size

        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(width, 2 * act_dim)

        with torch.no_grad():
            if zero_init_mean:
                self.head.weight[:act_dim].zero_()
                self.head.bias[:act_dim].zero_()

            if log_std_init is not None:
                self.head.weight[act_dim:].zero_()
                self.head.bias[act_dim:].fill_(log_std_init)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """(B, obs_dim) -> pre-tanh mean and clamped log-std, both (B, act_dim).

        Args:
            obs: Standardised observations.
        """
        mean, log_std = self.head(self.trunk(obs)).chunk(2, dim=-1)
        return mean, log_std.clamp(LOG_STD_MIN, self.log_std_max)

    def sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Reparameterised action and its log-probability under the tanh-Gaussian.

        Args:
            obs: (B, obs_dim) standardised observations.

        Returns:
            (action (B, act_dim) in [-1, 1], log_prob (B,)).
        """
        mean, log_std = self(obs)
        noise = torch.randn_like(mean)
        pre_tanh = mean + log_std.exp() * noise
        # Gaussian log-density at pre_tanh, written out (no distribution object: it syncs the GPU).
        log_prob = -0.5 * noise**2 - log_std - 0.5 * math.log(2.0 * math.pi)
        # log|d tanh(u)/du| = 2 (log 2 - u - softplus(-2u)), numerically stable.
        log_prob = log_prob - 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        return torch.tanh(pre_tanh), log_prob.sum(-1)

    def deterministic(self, obs: Tensor) -> Tensor:
        """tanh(mean), the evaluation action.

        Args:
            obs: (B, obs_dim) standardised observations.
        """
        return torch.tanh(self(obs)[0])
