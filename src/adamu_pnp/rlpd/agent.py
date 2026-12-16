"""SAC with a LayerNorm critic ensemble and REDQ-style subset targets (the RLPD learner)."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from adamu_pnp.rlpd.networks import EnsembleCritic, ObsNormalizer, TanhGaussianActor


@dataclass
class RlpdConfig:
    """Hyper-parameters of the learner; defaults follow Ball et al. 2023."""

    hidden_sizes: tuple[int, ...] = (256, 256)
    n_critics: int = 10  # ensemble size E
    n_target_subset: int = 2  # random members whose min forms the target
    utd: int = 20  # critic updates per collected transition (G)
    actor_updates: int = 1  # actor / temperature updates per collected transition
    gamma: float = 0.99
    tau: float = 0.005
    learning_rate: float = 3e-4
    batch_size: int = 256
    offline_ratio: float = 0.5
    init_temperature: float = 1.0
    target_entropy: float | None = None  # None = -act_dim / 2
    backup_entropy: bool = False  # add -alpha * log pi(a'|s') to the critic target
    reward_scale: float = 0.01  # multiplies the env reward before it enters the critic target
    normalize_obs: bool = True
    cuda_graph: bool = True  # replay the critic update as one CUDA graph (cuts launch overhead)


def td_target(reward: Tensor, terminal: Tensor, next_value: Tensor, gamma: float) -> Tensor:
    """r + gamma * (1 - terminal) * V(s'); truncated episodes carry terminal = 0 and bootstrap.

    Args:
        reward: (B,) reward (already scaled).
        terminal: (B,) 1.0 for a true terminal, else 0.0.
        next_value: (B,) estimate of V(s').
        gamma: Discount.
    """
    return reward + gamma * (1.0 - terminal) * next_value


class SacAgent(nn.Module):
    """Actor, critic ensemble, target ensemble and temperature, with their optimisers."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: RlpdConfig,
        device: torch.device | str = "cpu",
        actor: nn.Module | None = None,
    ) -> None:
        """Build the networks on `device`, then their optimisers.

        Args:
            obs_dim: Observation size (of the critics and the observation normaliser).
            act_dim: Action size (of the critics).
            config: Learner hyper-parameters.
            device: Device of every parameter; the optimisers are built after the move.
            actor: Replacement actor with `sample` and `deterministic`; None builds the default
                tanh-Gaussian over `obs_dim` inputs.
        """
        super().__init__()
        self.config = config
        self.act_dim = act_dim
        self.obs_norm = ObsNormalizer(obs_dim)
        self.actor = (
            TanhGaussianActor(obs_dim, act_dim, config.hidden_sizes) if actor is None else actor
        )
        self.critic = EnsembleCritic(obs_dim, act_dim, config.hidden_sizes, config.n_critics)
        self.target_critic = EnsembleCritic(obs_dim, act_dim, config.hidden_sizes, config.n_critics)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_critic.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(float(config.init_temperature)).log())
        self.target_entropy = (
            -act_dim / 2.0 if config.target_entropy is None else float(config.target_entropy)
        )
        self.to(device)
        capturable = config.cuda_graph and torch.device(device).type == "cuda"
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=config.learning_rate, capturable=capturable
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_batch: dict[str, Tensor] = {}
        self._graph_members: Tensor | None = None
        self._graph_stats: dict[str, Tensor] = {}

    @property
    def alpha(self) -> Tensor:
        """Current entropy temperature (scalar tensor)."""
        return self.log_alpha.exp()

    def _prepare_obs(self, obs: Tensor) -> Tensor:
        """Raw observation -> network input.

        Args:
            obs: (B, obs_dim) raw observations.
        """
        return self.obs_norm(obs) if self.config.normalize_obs else obs

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = False) -> Tensor:
        """Action for raw observations, in [-1, 1].

        Args:
            obs: (B, obs_dim) raw observations.
            deterministic: tanh(mean) instead of a sample.
        """
        x = self._prepare_obs(obs)
        return self.actor.deterministic(x) if deterministic else self.actor.sample(x)[0]

    def sample_members(self, generator: torch.Generator | None = None) -> Tensor:
        """Random critic subset for one target: `n_target_subset` distinct members of E.

        Args:
            generator: Optional CPU generator for reproducible draws.
        """
        order = torch.randperm(self.config.n_critics, generator=generator)
        return order[: self.config.n_target_subset].to(self.log_alpha.device)

    @torch.no_grad()
    def target_value(self, next_obs: Tensor, members: Tensor | None = None) -> Tensor:
        """Soft value of s': min over a random target-critic subset at a ~ pi(s').

        Args:
            next_obs: (B, obs_dim) raw next observations.
            members: Subset indices; drawn at random when None.
        """
        members = self.sample_members() if members is None else members
        x = self._prepare_obs(next_obs)
        next_action, next_logp = self.actor.sample(x)
        value = self.target_critic(x, next_action, members).min(dim=0).values

        if self.config.backup_entropy:
            value = value - self.alpha.detach() * next_logp

        return value

    def update_critic(
        self, batch: dict[str, Tensor], members: Tensor | None = None
    ) -> dict[str, Tensor]:
        """One gradient step on all E critics, then a Polyak step of the target ensemble.

        Args:
            batch: obs, action, reward, next_obs, terminal; (B, ...) tensors, reward unscaled.
            members: Target-critic subset for this update; drawn at random when None.

        Returns:
            Detached scalars: critic_loss, q_mean, q_max, q_min, target_mean.
        """
        cfg = self.config
        target = td_target(
            batch["reward"] * cfg.reward_scale,
            batch["terminal"],
            self.target_value(batch["next_obs"], members),
            cfg.gamma,
        )
        q = self.critic(self._prepare_obs(batch["obs"]), batch["action"])
        loss = ((q - target.unsqueeze(0)) ** 2).mean(dim=1).sum()
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_opt.step()
        self._polyak_update()
        return {
            "critic_loss": loss.detach(),
            "q_mean": q.detach().mean(),
            "q_max": q.detach().max(),
            "q_min": q.detach().min(),
            "target_mean": target.mean(),
        }

    def update_critic_graphed(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """`update_critic` replayed as a CUDA graph; captured on the first call.

        The batch shape must stay fixed. The random member subset is drawn outside the graph and
        copied into a static tensor, so every replay still uses a fresh subset.

        Args:
            batch: obs, action, reward, next_obs, terminal; (B, ...) tensors on the CUDA device.

        Returns:
            The graph's static stats tensors (valid until the next call; read them before it).
        """
        members = self.sample_members()

        if self._graph is None:
            self._graph_batch = {key: value.clone() for key, value in batch.items()}
            self._graph_members = members.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())

            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.update_critic(self._graph_batch, self._graph_members)

            torch.cuda.current_stream().wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()

            with torch.cuda.graph(self._graph):
                self._graph_stats = self.update_critic(self._graph_batch, self._graph_members)

        for key, value in batch.items():
            self._graph_batch[key].copy_(value)

        self._graph_members.copy_(members)
        self._graph.replay()
        return self._graph_stats

    @torch.no_grad()
    def _polyak_update(self) -> None:
        """target <- (1 - tau) * target + tau * online, for every critic parameter."""
        online = list(self.critic.parameters())
        target = list(self.target_critic.parameters())
        torch._foreach_mul_(target, 1.0 - self.config.tau)
        torch._foreach_add_(target, online, alpha=self.config.tau)

    def update_actor(self, obs: Tensor) -> dict[str, Tensor]:
        """One step on the actor (mean-over-ensemble Q) and one on the temperature.

        Args:
            obs: (B, obs_dim) raw observations.

        Returns:
            Detached scalars: actor_loss, alpha, entropy (-mean log pi), alpha_loss.
        """
        x = self._prepare_obs(obs)
        action, logp = self.actor.sample(x)
        self.critic.requires_grad_(False)
        q_mean = self.critic(x, action).mean(dim=0)
        self.critic.requires_grad_(True)
        actor_loss = (self.alpha.detach() * logp - q_mean).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        return {
            "actor_loss": actor_loss.detach(),
            "alpha": self.alpha.detach(),
            "entropy": -logp.detach().mean(),
            "alpha_loss": alpha_loss.detach(),
        }

    def update_round(self, batches: dict[str, Tensor]) -> dict[str, Tensor]:
        """G critic updates (one per stacked batch) followed by one actor + temperature update.

        Args:
            batches: Each tensor (G, B, ...); the actor trains on the last batch's observations.

        Returns:
            Scalars of the last critic update and of the actor update.
        """
        n_critic = batches["obs"].shape[0]
        stats: dict[str, Tensor] = {}

        use_graph = self.config.cuda_graph and batches["obs"].is_cuda

        for i in range(n_critic):
            batch = {key: value[i] for key, value in batches.items()}
            stats = self.update_critic_graphed(batch) if use_graph else self.update_critic(batch)

        stats.update(self.update_actor(batches["obs"][-1]))
        return stats
