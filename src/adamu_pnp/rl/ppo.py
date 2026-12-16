"""Recurrent PPO pieces: rollout collection with hidden-state bookkeeping, GAE, chunking, the update."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from gymnasium.vector import AsyncVectorEnv
from torch import Tensor
from torch.distributions import Normal

from adamu_pnp.rl.envs import EPISODE_KEYS
from adamu_pnp.rl.policy import GruActorCritic, RunningMeanStd


@dataclass
class GruPPOConfig:
    """Hyperparameters of the trainer; `model` goes to GruActorCritic, `eval` to the evaluator."""

    n_envs: int = 20
    rollout_len: int = 256  # steps per env per update; must be a multiple of chunk_len
    chunk_len: int = 32  # BPTT length; the stored state is exact only at a chunk's first step
    n_epochs: int = 4
    n_minibatches: int = 4  # minibatches of whole chunk sequences
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3.0e-4
    anneal_lr: bool = True
    final_lr_fraction: float = 0.1  # LR at the end of training as a share of learning_rate
    clip_range: float = 0.2
    clip_value: bool = False
    vf_coef: float = 0.5
    ent_coef: float = 0.003
    max_grad_norm: float = 0.5
    # Weight of relu(|mean| - 1)^2 on the action means. Actions are clipped to [-1, 1], so a mean
    # far outside makes exploration noise unable to reach the other side (zero gradient).
    bound_coef: float = 0.0
    bound_dims: int | None = None  # the bound acts on the first this-many action dims; None = all
    target_kl: float | None = None  # stop the epochs of an update once the KL passes this
    normalize_advantages: bool = True
    # Divide rewards by the running std of the discounted return (as SB3 VecNormalize does), so the
    # value loss does not swamp the policy gradient when a success bonus is large.
    normalize_reward: bool = True
    clip_reward: float = 100.0  # |scaled reward| limit
    total_steps: int = 20_000_000
    seed: int = 0
    checkpoint_every_updates: int = 10  # `last.ckpt` cadence; best-by-eval is written on improvement
    # Linear ramp of the training envs' xyz action-rate limit (task.action_rate_limit):
    # {"start": l0, "end": l1, "begin_step": s0, "end_step": s1}. The limit is l0 until env step s0,
    # l1 from s1 on, linear in between. A loose limit early (e.g. 1.0) lets the policy's own
    # exploration reach the hand; eval always uses task.action_rate_limit. None = task value.
    # With "after_scene_stage": k the steps count from the env step at which scene_curriculum
    # stage k began (the limit stays l0 before it).
    action_rate_limit_schedule: dict[str, float] | None = None
    # Scene curriculum for the training envs only (eval always uses the run's randomization and task):
    # {"stages": [{"randomization": {...}, "task": {...}}, ...], "advance_success": 0.6, "window": 200}.
    # Stage i's overrides replace fields of the run's randomization / task; the last stage should be
    # empty (the eval scene). The next stage starts once the last `window` finished training episodes
    # of the current stage have a placed rate >= advance_success. None = the run's scene throughout.
    scene_curriculum: dict[str, Any] | None = None
    model: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(
        default_factory=lambda: {
            "every_steps": 1_000_000,
            "episodes": 100,
            "seed_start": 100_000,
            "n_envs": 20,
            "video": True,
            "metric": "placed",  # eval key that picks the best checkpoint
        }
    )


@dataclass
class Rollout:
    """One update's data, time-major. T = rollout_len, N = n_envs, L = chunk_len."""

    obs: Tensor  # (T, N, D) normalized with the statistics in force at collection
    actions: Tensor  # (T, N, A) unclipped samples
    log_probs: Tensor  # (T, N)
    values: Tensor  # (T, N)
    first: Tensor  # (T, N) 1.0 where obs is the first of an episode
    chunk_hidden: Tensor  # (T // L, N, H) GRU state at the start of every chunk
    advantages: Tensor | None = None  # (T, N)
    returns: Tensor | None = None  # (T, N)
    episodes: np.ndarray | None = None  # (E, len(EPISODE_KEYS)) episodes finished during collection


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    last_value: Tensor,
    gamma: float,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """Generalised advantage estimation with episode ends cutting the bootstrap.

    Args:
        rewards: (T, N); a time-limit cut already includes gamma * V(final obs).
        values: (T, N) V(obs_t).
        dones: (T, N) 1.0 if the episode ended after step t.
        last_value: (N,) V of the observation after the last step.
        gamma: Discount.
        lam: GAE lambda.

    Returns:
        advantages (T, N) and returns = advantages + values (T, N).
    """
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(last_value)

    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        last_gae = delta + gamma * lam * not_done * last_gae
        advantages[t] = last_gae

    return advantages, advantages + values


def stack_info(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(len(rows), ...) float32 array from a vector-env info entry, which may be an object array.

    Args:
        values: `info[key]` as the vector env aggregates it (one entry per env).
        rows: Indices of the envs that have a value.
    """
    return np.stack([np.asarray(values[i], dtype=np.float32) for i in rows])


def split_into_chunks(x: Tensor, chunk_len: int) -> Tensor:
    """(T, N, ...) -> (L, T // L * N, ...): sequence s = chunk * N + env, time stays first.

    Args:
        x: Time-major tensor; T must be a multiple of `chunk_len`.
        chunk_len: L.
    """
    steps, n_envs = x.shape[:2]
    chunks = steps // chunk_len
    x = x.reshape(chunks, chunk_len, n_envs, *x.shape[2:])
    return x.transpose(0, 1).reshape(chunk_len, chunks * n_envs, *x.shape[3:])


class RolloutCollector:
    """Steps the vector env with the current policy and records what the update needs."""

    def __init__(
        self,
        envs: AsyncVectorEnv,
        model: GruActorCritic,
        config: GruPPOConfig,
        device: torch.device,
    ) -> None:
        """Reset all envs.

        Args:
            envs: Vector env from `make_vector_env` (in-env auto-reset).
            model: The policy; read only.
            config: Hyperparameters (rollout_len, chunk_len, gamma).
            device: Where the rollout tensors live.
        """
        self.envs, self.model, self.config, self.device = envs, model, config, device
        obs, _ = envs.reset(seed=config.seed)
        self.obs = torch.as_tensor(obs, dtype=torch.float32, device=device)
        self.hidden = model.initial_state(config.n_envs, device)
        self.first = torch.ones(config.n_envs, device=device)
        self.running_return = np.zeros(config.n_envs)
        self.return_rms = RunningMeanStd(1).to(device)
        self.discounted_return = torch.zeros(config.n_envs, device=device)

    def set_action_rate_limit(self, limit: float) -> None:
        """Change the xyz action-rate limit of every training env, from the next step on.

        Args:
            limit: Largest |change| per xyz dim and step of the executed action; <= 0 = no limit.
        """
        self.envs.call("set_action_rate_limit", limit)

    def set_scene(self, randomization: dict[str, Any], task: dict[str, Any]) -> None:
        """Replace randomization and task fields of every training env, from each env's next reset on.

        Args:
            randomization: Randomization field -> value.
            task: TaskConfig field -> value.
        """
        self.envs.call("set_scene", randomization, task)

    @property
    def reward_std(self) -> float:
        """Std the rewards are divided by (1.0 when reward normalization is off)."""

        if not self.config.normalize_reward:
            return 1.0

        return float(torch.sqrt(self.return_rms.var[0] + 1e-8))

    def _scale_reward(self, reward: Tensor, done: Tensor) -> Tensor:
        """Scale rewards by the running discounted-return std and clip.

        Args:
            reward: (N,) raw rewards of one step.
            done: (N,) 1.0 where the episode ended after this step.
        """

        if not self.config.normalize_reward:
            return reward

        self.discounted_return = self.discounted_return * self.config.gamma + reward
        self.return_rms.update(self.discounted_return.unsqueeze(-1))
        self.discounted_return = self.discounted_return * (1.0 - done)
        scaled = reward / self.reward_std
        return scaled.clamp(-self.config.clip_reward, self.config.clip_reward)

    @torch.no_grad()
    def collect(self) -> Rollout:
        """Run `rollout_len` steps in every env and compute GAE.

        Returns:
            A Rollout with advantages and returns filled in, and the finished episodes' summaries.
        """
        config, model, device = self.config, self.model, self.device
        steps, chunk = config.rollout_len, config.chunk_len
        obs_buf, act_buf, logp_buf, val_buf, first_buf, rew_buf, done_buf = ([] for _ in range(7))
        chunk_hidden = []
        episodes = []

        for t in range(steps):
            model.update_obs_stats(self.obs)

            if t % chunk == 0:
                chunk_hidden.append(self.hidden.clone())

            out = model.act(self.obs, self.hidden, deterministic=False)
            obs_buf.append(model.normalize(self.obs))
            first_buf.append(self.first)
            act_buf.append(out.raw_action)  # unclipped: the log-prob is of this value
            logp_buf.append(out.log_prob)
            val_buf.append(out.value)
            next_obs, reward, terminated, truncated, info = self.envs.step(out.action.cpu().numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
            done = np.logical_or(terminated, truncated)
            reward = self._scale_reward(
                reward, torch.as_tensor(done, dtype=torch.float32, device=device)
            )
            cut = np.logical_and(truncated, np.logical_not(terminated))

            if cut.any():  # a time-limit cut is not a failure: bootstrap from the last real obs
                idx = np.flatnonzero(cut)
                final_obs = torch.as_tensor(
                    stack_info(info["final_obs"], idx),
                    dtype=torch.float32,
                    device=device,
                )
                final_value, _ = model.value_of(final_obs, out.hidden[idx])
                reward[idx] += config.gamma * final_value

            if done.any():
                mask = info["_ep_vec"]
                episodes.append(stack_info(info["ep_vec"], np.flatnonzero(mask)))

            done_t = torch.as_tensor(done, dtype=torch.float32, device=device)
            rew_buf.append(reward)
            done_buf.append(done_t)
            self.hidden = out.hidden * (1.0 - done_t.unsqueeze(-1))
            self.first = done_t
            self.obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)

        last_value, _ = model.value_of(self.obs, self.hidden)
        rewards, values, dones = (
            torch.stack(rew_buf),
            torch.stack(val_buf),
            torch.stack(done_buf),
        )
        advantages, returns = compute_gae(
            rewards, values, dones, last_value, config.gamma, config.gae_lambda
        )
        return Rollout(
            obs=torch.stack(obs_buf),
            actions=torch.stack(act_buf),
            log_probs=torch.stack(logp_buf),
            values=values,
            first=torch.stack(first_buf),
            chunk_hidden=torch.stack(chunk_hidden),
            advantages=advantages,
            returns=returns,
            episodes=np.concatenate(episodes) if episodes else np.zeros((0, len(EPISODE_KEYS))),
        )

    def close(self) -> None:
        """Shut the worker processes down."""
        self.envs.close()


def ppo_update(
    model: GruActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    config: GruPPOConfig,
    backward: Callable[[Tensor], None] | None = None,
) -> dict[str, float]:
    """Epochs of minibatch SGD over whole chunk sequences with BPTT.

    Args:
        model: Policy being trained.
        optimizer: Its optimizer.
        rollout: Data from `RolloutCollector.collect`.
        config: Clip range, coefficients, epochs, minibatches, target KL.
        backward: Callable `loss -> None` that backpropagates (Lightning's `manual_backward`);
            defaults to `loss.backward()`.

    Returns:
        Mean policy loss, value loss, entropy, approx KL, clip fraction, explained variance and
        the number of epochs actually run.
    """
    chunk = config.chunk_len
    obs = split_into_chunks(rollout.obs, chunk)
    actions = split_into_chunks(rollout.actions, chunk)
    old_logp = split_into_chunks(rollout.log_probs, chunk)
    old_values = split_into_chunks(rollout.values, chunk)
    first = split_into_chunks(rollout.first, chunk)
    advantages = split_into_chunks(rollout.advantages, chunk)
    returns = split_into_chunks(rollout.returns, chunk)
    hidden0 = rollout.chunk_hidden.reshape(-1, rollout.chunk_hidden.shape[-1])
    n_seq = obs.shape[1]
    per_batch = n_seq // config.n_minibatches
    stats: dict[str, list[float]] = {
        key: []
        for key in (
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
        )
    }
    epochs_run = 0

    for _ in range(config.n_epochs):
        order = torch.randperm(n_seq, device=obs.device)
        epoch_kl = []

        for start in range(0, per_batch * config.n_minibatches, per_batch):
            idx = order[start : start + per_batch]
            mean, log_std, value, _ = model.forward_sequence(
                obs[:, idx], first[:, idx], hidden0[idx]
            )
            dist = Normal(mean, log_std.exp())
            new_logp = dist.log_prob(actions[:, idx]).sum(-1)
            entropy = dist.entropy().sum(-1).mean()
            log_ratio = new_logp - old_logp[:, idx]
            ratio = log_ratio.exp()
            adv = advantages[:, idx]

            if config.normalize_advantages:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            policy_loss = torch.max(
                -adv * ratio,
                -adv * ratio.clamp(1 - config.clip_range, 1 + config.clip_range),
            ).mean()
            target = returns[:, idx]

            if config.clip_value:
                clipped = old_values[:, idx] + (value - old_values[:, idx]).clamp(
                    -config.clip_range, config.clip_range
                )
                value_loss = 0.5 * torch.max((value - target) ** 2, (clipped - target) ** 2).mean()
            else:
                value_loss = 0.5 * ((value - target) ** 2).mean()

            loss = policy_loss - config.ent_coef * entropy + config.vf_coef * value_loss

            if config.bound_coef > 0:
                bounded = mean if config.bound_dims is None else mean[..., : config.bound_dims]
                excess = torch.relu(bounded.abs() - 1.0).pow(2).sum(-1).mean()
                loss = loss + config.bound_coef * excess

            optimizer.zero_grad()

            if backward is None:
                loss.backward()
            else:
                backward(loss)

            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(approx_kl)
                stats["clip_fraction"].append(
                    ((ratio - 1).abs() > config.clip_range).float().mean().item()
                )
                epoch_kl.append(approx_kl)

        epochs_run += 1

        if config.target_kl is not None and float(np.mean(epoch_kl)) > config.target_kl:
            break

    flat_returns, flat_values = rollout.returns.flatten(), rollout.values.flatten()
    variance = flat_returns.var()
    explained = 1.0 - (flat_returns - flat_values).var() / (variance + 1e-8)
    summary = {key: float(np.mean(values)) for key, values in stats.items()}
    summary["explained_variance"] = float(explained)
    summary["epochs_run"] = float(epochs_run)
    return summary
