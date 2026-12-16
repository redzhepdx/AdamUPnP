"""Recurrent PPO: hidden reset, chunking, GAE shapes and values, end-to-end smoke run."""

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from adamu_pnp.rl.evaluation import evaluate_gru_policy, metrics_with_intervals
from adamu_pnp.rl.module import load_policy
from adamu_pnp.rl.policy import ENGINEERED_DIM, GruActorCritic, engineered_features
from adamu_pnp.rl.ppo import compute_gae, split_into_chunks
from adamu_pnp.rl.training import train_gru_ppo
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_hidden_state_resets_inside_a_chunk() -> None:
    """After an episode start the outputs match a fresh run from zero state, whatever came before."""
    torch.manual_seed(0)
    model = GruActorCritic(obs_dim=5, act_dim=2, hidden_size=16)
    obs = torch.randn(10, 3, 5)
    first = torch.zeros(10, 3)
    first[4, 1] = 1.0  # env 1 starts a new episode at t=4
    garbage = torch.randn(3, 16)
    mean, _, value, _ = model.forward_sequence(obs, first, garbage)
    fresh_mean, _, fresh_value, _ = model.forward_sequence(
        obs[4:], torch.zeros(6, 3), torch.zeros(3, 16)
    )
    assert torch.allclose(mean[4:, 1], fresh_mean[:, 1], atol=1e-6)
    assert torch.allclose(value[4:, 1], fresh_value[:, 1], atol=1e-6)
    assert not torch.allclose(mean[4:, 0], fresh_mean[:, 0], atol=1e-6)  # env 0 kept its memory


def test_step_by_step_matches_sequence() -> None:
    """`act` with explicit state (rollout path) equals `forward_sequence` (update path)."""
    torch.manual_seed(1)
    model = GruActorCritic(obs_dim=4, act_dim=2, hidden_size=8)
    obs = torch.randn(6, 2, 4)
    mean, _, _, _ = model.forward_sequence(
        model.normalize(obs), torch.zeros(6, 2), model.initial_state(2)
    )
    hidden = model.initial_state(2)

    for t in range(6):
        out = model.act(obs[t], hidden, deterministic=True)
        hidden = out.hidden
        assert torch.allclose(out.action, mean[t].clamp(-1, 1), atol=1e-6)


def test_warm_start_hidden_equals_acting_through_history() -> None:
    """Warm-starting on a history gives the same state as stepping through it."""
    torch.manual_seed(2)
    model = GruActorCritic(obs_dim=4, act_dim=2, hidden_size=8)
    history = torch.randn(7, 4)
    hidden = model.initial_state(1)

    for t in range(7):
        hidden = model.act(history[t : t + 1], hidden).hidden

    assert torch.allclose(model.warm_start_hidden(history), hidden, atol=1e-6)


def _state_with_nut_yaw(yaw: float) -> torch.Tensor:
    """31-d state with the nut flat at yaw `yaw` (scalar-first quaternion about z)."""
    env = AdamUPickPlaceEnv(TaskConfig(), Randomization())
    obs, _ = env.reset(seed=0)
    env.close()
    state = torch.as_tensor(obs, dtype=torch.float32).clone()
    state[21:25] = torch.tensor([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    return state


def test_engineered_features_shape_and_hex_symmetry() -> None:
    """Right size, a 60 degree yaw turn changes nothing, and a flipped nut sets the flag."""
    base = _state_with_nut_yaw(0.3)
    turned = _state_with_nut_yaw(0.3 + np.pi / 3)
    features, turned_features = engineered_features(base), engineered_features(turned)
    assert features.shape == (ENGINEERED_DIM,)
    assert torch.allclose(features, turned_features, atol=1e-5)
    flipped = base.clone()
    flipped[21:25] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # 180 degrees about x
    assert engineered_features(flipped)[21] == 1.0 and features[21] == 0.0


def test_engineered_policy_matches_step_and_sequence() -> None:
    torch.manual_seed(3)
    model = GruActorCritic(31, 4, hidden_size=8, obs_features="engineered")
    obs = torch.stack([_state_with_nut_yaw(0.1 * t) for t in range(5)]).unsqueeze(1)
    model.update_obs_stats(obs[:, 0])
    mean, _, _, _ = model.forward_sequence(
        model.normalize(obs), torch.zeros(5, 1), model.initial_state(1)
    )
    hidden = model.initial_state(1)

    for t in range(5):
        out = model.act(obs[t], hidden, deterministic=True)
        hidden = out.hidden
        assert torch.allclose(out.action, mean[t].clamp(-1, 1), atol=1e-5)


def test_chunk_shapes_and_order() -> None:
    steps, envs, chunk = 8, 3, 4
    x = torch.arange(steps * envs).reshape(steps, envs)
    chunks = split_into_chunks(x, chunk)
    assert chunks.shape == (chunk, 2 * envs)
    # sequence s = chunk_index * envs + env; time runs down axis 0
    assert torch.equal(chunks[:, 1], x[0:4, 1])
    assert torch.equal(chunks[:, envs + 2], x[4:8, 2])


def test_gae_shapes_and_episode_cut() -> None:
    rewards = torch.ones(5, 2)
    values = torch.zeros(5, 2)
    dones = torch.zeros(5, 2)
    dones[2, 0] = 1.0
    advantages, returns = compute_gae(rewards, values, dones, torch.zeros(2), 1.0, 1.0)
    assert advantages.shape == returns.shape == (5, 2)
    assert advantages[2, 0].item() == 1.0  # no bootstrap across the end of the episode
    assert advantages[0, 0].item() == 3.0
    assert advantages[0, 1].item() == 5.0


@pytest.mark.slow
def test_smoke_train_save_reload_eval(tmp_path: Path) -> None:
    """~50k steps with 4 envs: train, write last + best checkpoints, reload, evaluate 5 episodes."""
    with initialize_config_dir(CONFIG_DIR, version_base=None):
        cfg = compose(
            config_name="train_rl",
            overrides=[
                "total_steps=50000",
                "n_envs=4",
                "ppo.rollout_len=128",
                "ppo.chunk_len=32",
                "ppo.checkpoint_every_updates=20",
                "eval.every_steps=25000",
                "eval.episodes=4",
                "eval.n_envs=4",
                "eval.video=true",
                f"out_dir={tmp_path}",
                "wandb.mode=disabled",
                "wandb.tags=[test]",
            ],
        )
    best = train_gru_ppo(cfg)
    ckpt_dir = tmp_path / "checkpoints"
    assert sorted(p.name for p in ckpt_dir.glob("*.ckpt")) == ["best.ckpt", "last.ckpt"]
    model = load_policy(best)
    ep_vecs = evaluate_gru_policy(model, TaskConfig(), Randomization(), 5, 100_000, 5)
    assert ep_vecs.shape[0] == 5
    metrics = metrics_with_intervals(ep_vecs, 8.0)
    assert -1e-9 <= metrics["placed_ci_low"] <= metrics["placed_ci_high"] <= 1.0 + 1e-9
