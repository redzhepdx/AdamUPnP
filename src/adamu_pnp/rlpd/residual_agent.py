"""Residual SAC on top of a frozen base policy: small corrections of the base action chunk.

The final action is `a_final = a_base + scale * tanh-sample` (hand goal [m], jaw in [-1, 1]; a
zero scale leaves a dimension to the base). The actor sees the frozen base's observation features,
the normalised base action and the chunk position. The critics see the privileged state, the chunk
position and the final action, so the actor stays image-based while the critics stay cheap.

The critic action is the final goal expressed relative to the hand and in units of `max_delta`
(the quantity the env turns into a motion), clipped to +-`critic_action_clip`: a 1 cm correction
is then ~0.7 instead of ~0.03 of the policy's action range, and goals the env saturates look alike.
"""

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import Tensor

from adamu_pnp.rlpd.agent import RlpdConfig, SacAgent, td_target
from adamu_pnp.rlpd.networks import ObsNormalizer, TanhGaussianActor
from adamu_pnp.sim.env import STATE_DIM, STATE_LAYOUT

EE_SLICE = STATE_LAYOUT["ee_pos"]


@dataclass
class ResidualSpec:
    """Shape of the residual problem; defaults follow the design of the residual RLPD runs."""

    scale: tuple[float, ...] = (0.01, 0.01, 0.01, 0.0)  # per action dim: xyz in m, jaw command
    log_std_init: float = -3.0  # initial pre-tanh log-std of every residual dim
    log_std_max: float = -2.0  # upper clamp of the pre-tanh log-std: std <= 0.135 tanh units
    target_entropy_per_dim: float = -4.0  # times the number of active dims, unless set in RlpdConfig
    chunk_length: int = 16
    feature_dim: int = 406  # frozen base conditioning width (2 obs steps)
    max_delta: float = 0.015  # hand travel per unit env action [m]
    critic_action_clip: float = 2.0
    # Actor loss gets + penalty_weight * mean(||delta / scale||^2) over the active dims, with
    # delta / scale = the actor's tanh output in [-1, 1] (so the term is at most the active-dim
    # count, whatever the scale). 0 turns it off.
    penalty_weight: float = 0.1


class ResidualSacAgent(SacAgent):
    """SAC whose actor outputs a bounded correction of the base action."""

    def __init__(
        self,
        spec: ResidualSpec,
        config: RlpdConfig,
        action_min: Tensor,
        action_max: Tensor,
        device: torch.device | str = "cpu",
    ) -> None:
        """Build actor, critic ensemble and normalisers.

        Args:
            spec: Residual scale, feature width and action geometry.
            config: Learner hyper-parameters (`target_entropy` None -> per-dim value x active dims).
            action_min: (4,) lower bound of the base action (MIN_MAX statistics).
            action_max: (4,) upper bound of the base action.
            device: Device of every parameter.
        """
        scale = torch.tensor(spec.scale, dtype=torch.float32)
        active = torch.nonzero(scale > 0).flatten()
        actor = TanhGaussianActor(
            spec.feature_dim + 4 + spec.chunk_length,
            len(active),
            config.hidden_sizes,
            zero_init_mean=True,
            log_std_init=spec.log_std_init,
            log_std_max=spec.log_std_max,
        )

        if config.target_entropy is None:
            config = replace(config, target_entropy=spec.target_entropy_per_dim * len(active))

        super().__init__(STATE_DIM + spec.chunk_length, 4, config, device, actor)
        self.spec = spec
        self.feat_norm = ObsNormalizer(spec.feature_dim)
        self.register_buffer("scale", scale)
        self.register_buffer("active", active)
        self.register_buffer("action_min", action_min.float())
        self.register_buffer("action_max", action_max.float())
        self.actor_frozen = False
        self.target_uses_mean = False
        self.to(device)

    def set_warmup(self, warmup: bool) -> None:
        """Warm-up mode: actor and temperature frozen, critic targets use the mean residual.

        Switching mode drops the captured critic graph, which baked the old target in.

        Args:
            warmup: True for the critic warm-up, False for normal training.
        """
        self.actor_frozen = warmup
        self.target_uses_mean = warmup
        self._graph = None

    def fit_normalisers(self, obs: Tensor, feat: Tensor) -> None:
        """Fit the state and feature standardisation on the offline data.

        Args:
            obs: (N, 31) raw privileged states; the chunk one-hot keeps mean 0 and std 1.
            feat: (N, feature_dim) stored base conditioning vectors.
        """
        self.obs_norm.fit(F.pad(obs, (0, self.spec.chunk_length)))
        self.obs_norm.mean[STATE_DIM:] = 0.0
        self.obs_norm.std[STATE_DIM:] = 1.0
        self.feat_norm.fit(feat.float())

    def critic_input(self, obs: Tensor, chunk: Tensor) -> Tensor:
        """(B, 31 + chunk_length) standardised critic observation.

        Args:
            obs: (B, 31) raw privileged states.
            chunk: (B,) int position in the base chunk.
        """
        one_hot = F.one_hot(chunk, self.spec.chunk_length).float()
        return self.obs_norm(torch.cat([obs, one_hot], dim=-1))

    def actor_input(self, feat: Tensor, a_base: Tensor, chunk: Tensor) -> Tensor:
        """(B, feature_dim + 4 + chunk_length) actor observation.

        Args:
            feat: (B, feature_dim) stored base conditioning (float16 or float32).
            a_base: (B, 4) base action, hand goal [m] and jaw.
            chunk: (B,) int position in the base chunk.
        """
        span = (self.action_max - self.action_min).clamp_min(1e-8)
        base = 2.0 * (a_base - self.action_min) / span - 1.0
        one_hot = F.one_hot(chunk, self.spec.chunk_length).float()
        return torch.cat([self.feat_norm(feat.float()), base, one_hot], dim=-1)

    def critic_action(self, a_final: Tensor, obs: Tensor) -> Tensor:
        """Final action as the critics read it: hand-relative goal in env units, jaw unchanged.

        Args:
            a_final: (B, 4) final absolute hand goal [m] and jaw.
            obs: (B, 31) raw privileged states holding the hand position.
        """
        delta = (a_final[:, :3] - obs[:, EE_SLICE]) / self.spec.max_delta
        clip = self.spec.critic_action_clip
        return torch.cat([delta.clamp(-clip, clip), a_final[:, 3:]], dim=-1)

    def residual_from_unit(self, unit: Tensor) -> Tensor:
        """Scale the actor's tanh output on the active dims into a (B, 4) correction.

        Args:
            unit: (B, n_active) actor action in [-1, 1].
        """
        correction = torch.zeros(unit.shape[0], 4, device=unit.device, dtype=unit.dtype)
        correction[:, self.active] = unit * self.scale[self.active]
        return correction

    @torch.no_grad()
    def act(
        self, feat: Tensor, a_base: Tensor, chunk: Tensor, deterministic: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Final action and the correction that produced it.

        Args:
            feat: (B, feature_dim) base conditioning of the current step.
            a_base: (B, 4) base action of the step.
            chunk: (B,) int position in the base chunk.
            deterministic: tanh(mean) instead of a sample.

        Returns:
            (a_final (B, 4), correction (B, 4)).
        """
        x = self.actor_input(feat, a_base, chunk)
        unit = self.actor.deterministic(x) if deterministic else self.actor.sample(x)[0]
        correction = self.residual_from_unit(unit)
        return a_base + correction, correction

    @torch.no_grad()
    def _next_value(self, batch: dict[str, Tensor], members: Tensor) -> Tensor:
        """Min over the target subset of Q(s', next_a_base + correction), (B,).

        Args:
            batch: Transition fields; reads next_obs, next_feat, next_a_base, next_chunk.
            members: Target-critic subset indices.
        """
        x = self.actor_input(batch["next_feat"], batch["next_a_base"], batch["next_chunk"])

        if self.target_uses_mean:
            unit = self.actor.deterministic(x)
        else:
            unit = self.actor.sample(x)[0]

        a_final = batch["next_a_base"] + self.residual_from_unit(unit)
        q = self.target_critic(
            self.critic_input(batch["next_obs"], batch["next_chunk"]),
            self.critic_action(a_final, batch["next_obs"]),
            members,
        )
        return q.min(dim=0).values

    def update_critic(
        self, batch: dict[str, Tensor], members: Tensor | None = None
    ) -> dict[str, Tensor]:
        """One gradient step on all critics, then a Polyak step of the target ensemble.

        The loss is the TD error summed over the ensemble members.

        Args:
            batch: Transition fields (see `residual_buffers.transition_spec`), reward unscaled.
            members: Target-critic subset; drawn at random when None.

        Returns:
            Detached scalars: critic_loss, td_loss, q_mean, q_max, q_min, target_mean,
            q_data_minus_base (ensemble-mean Q(s, a_data) - Q(s, a_base)).
        """
        cfg = self.config
        members = self.sample_members() if members is None else members
        target = td_target(
            batch["reward"] * cfg.reward_scale,
            batch["terminal"],
            self._next_value(batch, members),
            cfg.gamma,
        )
        critic_obs = self.critic_input(batch["obs"], batch["chunk"])
        q = self.critic(critic_obs, self.critic_action(batch["action"], batch["obs"]))
        td_loss = ((q - target.unsqueeze(0)) ** 2).mean(dim=1).sum()
        self.critic_opt.zero_grad(set_to_none=True)
        td_loss.backward()
        self.critic_opt.step()
        self._polyak_update()

        with torch.no_grad():
            q_base = self.critic(critic_obs, self.critic_action(batch["a_base"], batch["obs"]))

        return {
            "critic_loss": td_loss.detach(),
            "td_loss": td_loss.detach(),
            "q_mean": q.detach().mean(),
            "q_max": q.detach().max(),
            "q_min": q.detach().min(),
            "target_mean": target.mean(),
            "q_data_minus_base": (q.detach() - q_base).mean(),
        }

    def update_actor_residual(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """One step on the actor (mean-over-ensemble Q) and one on the temperature.

        Args:
            batch: Transition fields; reads obs, feat, a_base, chunk.

        Returns:
            Detached scalars: actor_mean_abs_delta_mm, actor_std, actor_loss (incl. the residual
            penalty), alpha, entropy, alpha_loss, residual_sq (mean ||delta / scale||^2),
            residual_penalty (that times `penalty_weight`) and q_final_minus_base (ensemble-mean
            Q(s, a_final) - Q(s, a_base) of the actor's sampled correction).
        """
        x = self.actor_input(batch["feat"], batch["a_base"], batch["chunk"])
        unit, logp = self.actor.sample(x)
        a_final = batch["a_base"] + self.residual_from_unit(unit)
        self.critic.requires_grad_(False)
        critic_obs = self.critic_input(batch["obs"], batch["chunk"])
        q_mean = self.critic(critic_obs, self.critic_action(a_final, batch["obs"])).mean(dim=0)
        self.critic.requires_grad_(True)
        residual_sq = (unit**2).sum(dim=-1).mean()
        penalty = self.spec.penalty_weight * residual_sq
        actor_loss = (self.alpha.detach() * logp - q_mean).mean() + penalty
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            mean, log_std = self.actor(x)
            reach_mm = 1000.0 * self.scale[self.active]
            q_base = self.critic(critic_obs, self.critic_action(batch["a_base"], batch["obs"]))

        return {
            "residual_sq": residual_sq.detach(),
            "residual_penalty": penalty.detach(),
            "q_final_minus_base": (q_mean.detach() - q_base.mean(dim=0)).mean(),
            "actor_mean_abs_delta_mm": (torch.tanh(mean).abs() * reach_mm).mean(),
            "actor_std": log_std.exp().mean(),
            "actor_loss": actor_loss.detach(),
            "alpha": self.alpha.detach(),
            "entropy": -logp.detach().mean(),
            "alpha_loss": alpha_loss.detach(),
        }

    def update_round(self, batches: dict[str, Tensor]) -> dict[str, Tensor]:
        """G critic updates (one per stacked batch), then one actor update unless frozen.

        Args:
            batches: Each tensor (G, B, ...); the actor trains on the last batch.
        """
        n_critic = batches["obs"].shape[0]
        use_graph = self.config.cuda_graph and batches["obs"].is_cuda
        stats: dict[str, Tensor] = {}

        for i in range(n_critic):
            batch = {key: value[i] for key, value in batches.items()}
            stats = self.update_critic_graphed(batch) if use_graph else self.update_critic(batch)

        if not self.actor_frozen:
            stats = {**stats, **self.update_actor_residual({k: v[-1] for k, v in batches.items()})}

        return stats
