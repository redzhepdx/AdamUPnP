"""RLPD: symmetric sampling, terminal vs truncation targets, critic subset min, replay exactness."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from adamu_pnp.data.collection import read_shard
from adamu_pnp.paths import DATA
from adamu_pnp.rlpd.agent import RlpdConfig, SacAgent, td_target
from adamu_pnp.rlpd.buffers import SymmetricSampler, TransitionBuffer
from adamu_pnp.rlpd.collector import finalise_transitions
from adamu_pnp.rlpd.networks import EnsembleCritic
from adamu_pnp.rlpd.replay import check_exact_replay, relabel_episode
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig, task_from_stored

CPU = torch.device("cpu")
MANUAL_SHARD = DATA / "manual_big_target" / "batch_1" / "shard_00000.npz"
RL_SHARD = DATA / "rl_big_target" / "shard_00000.npz"


def _filled_buffer(value: float, n: int = 64) -> TransitionBuffer:
    buffer = TransitionBuffer(n, 31, 4, CPU)
    ones = np.full((n, 31), value, np.float32)
    buffer.add_batch(ones, np.zeros((n, 4)), np.full(n, value), ones, np.zeros(n))
    return buffer


def test_symmetric_sampling_is_half_offline_half_online() -> None:
    """Every batch holds exactly half offline rows (reward 0) and half online rows (reward 1)."""
    sampler = SymmetricSampler(_filled_buffer(1.0), _filled_buffer(0.0), 0.5)
    batches = sampler.sample(256, n_batches=7)
    assert batches["obs"].shape == (7, 256, 31)
    online_share = batches["reward"].mean(dim=1)
    assert torch.all(online_share == 0.5)
    assert sampler.split(255) in ((128, 127), (127, 128))


def test_sampler_uses_offline_only_until_online_data_exists() -> None:
    """With an empty online buffer the batch is offline; with no offline buffer it is online."""
    empty = TransitionBuffer(8, 31, 4, CPU)
    assert SymmetricSampler(empty, _filled_buffer(0.0)).split(256) == (256, 0)
    assert SymmetricSampler(_filled_buffer(1.0), None).split(256) == (0, 256)


def test_terminal_cuts_the_bootstrap_but_truncation_keeps_it() -> None:
    """td_target drops V(s') only for terminal=1; the env flags map truncation to terminal=0."""
    reward, next_value = torch.tensor([1.0, 1.0, 1.0]), torch.tensor([10.0, 10.0, 10.0])
    terminated = np.array([False, True, False])
    truncated = np.array([True, False, False])
    both = np.array([False, True, False])
    next_obs = np.zeros((3, 31), np.float32)
    info = {"final_obs": np.array([np.ones(31), np.ones(31), None], dtype=object)}
    real_next, terminal = finalise_transitions(next_obs, terminated, truncated, info)
    assert terminal.tolist() == [0.0, 1.0, 0.0]
    assert real_next[0, 0] == 1.0 and real_next[2, 0] == 0.0  # final obs only where an episode ended
    target = td_target(reward, torch.as_tensor(terminal), next_value, 0.99)
    assert target.tolist() == pytest.approx([1.0 + 9.9, 1.0, 1.0 + 9.9])
    _, both_terminal = finalise_transitions(next_obs, both, both, info)
    assert both_terminal.tolist() == [0.0, 1.0, 0.0]


def test_target_value_is_the_min_over_a_random_subset_of_two() -> None:
    """Member k outputs the constant k; the target is the smaller index of the drawn pair."""
    torch.manual_seed(0)
    config = RlpdConfig(hidden_sizes=(8,), n_critics=10, n_target_subset=2, normalize_obs=False)
    agent = SacAgent(31, 4, config)
    critic = agent.target_critic

    for p in critic.parameters():
        torch.nn.init.zeros_(p)

    critic.head.bias.data = torch.arange(10, dtype=torch.float32).reshape(10, 1, 1)
    next_obs = torch.zeros(5, 31)
    values = agent.target_critic(next_obs, torch.zeros(5, 4))
    assert values[:, 0].tolist() == list(range(10))
    seen = set()

    for _ in range(40):
        members = agent.sample_members()
        assert len(set(members.tolist())) == 2
        value = agent.target_value(next_obs, members)
        assert torch.all(value == float(members.min()))
        seen.add(int(members.min()))

    assert len(seen) > 3  # a random subset, not always the global minimum member 0


def test_ensemble_member_subset_matches_full_forward() -> None:
    """Evaluating members [3, 7] gives the same numbers as rows 3 and 7 of the full pass."""
    torch.manual_seed(1)
    critic = EnsembleCritic(31, 4, (16, 16), 10)
    obs, action = torch.randn(6, 31), torch.rand(6, 4)
    full = critic(obs, action)
    part = critic(obs, action, torch.tensor([3, 7]))
    assert torch.allclose(full[[3, 7]], part, atol=1e-6)


def test_update_round_runs_and_stays_finite() -> None:
    """One round on random data: finite losses, target network moves, actions stay in [-1, 1]."""
    torch.manual_seed(2)
    config = RlpdConfig(hidden_sizes=(16,), n_critics=4, utd=3, batch_size=8)
    agent = SacAgent(31, 4, config)
    before = agent.target_critic.head.weight.clone()
    batch = {
        "obs": torch.randn(3, 8, 31),
        "action": torch.rand(3, 8, 4) * 2 - 1,
        "reward": torch.randn(3, 8) * 100,
        "next_obs": torch.randn(3, 8, 31),
        "terminal": (torch.rand(3, 8) < 0.2).float(),
    }
    stats = agent.update_round(batch)
    assert all(torch.isfinite(v) for v in stats.values())
    assert not torch.equal(before, agent.target_critic.head.weight)
    action = agent.act(torch.randn(5, 31))
    assert action.abs().max() <= 1.0


@pytest.mark.skipif(not MANUAL_SHARD.exists(), reason="manual demo data not available")
def test_replay_is_exact_for_a_manual_episode() -> None:
    """Replaying a manual episode from its snapshot reproduces every state and the final state."""
    episodes, stored_task = read_shard(MANUAL_SHARD)
    env = AdamUPickPlaceEnv(task_from_stored(stored_task), Randomization())
    result = check_exact_replay(env, episodes[0], "action")
    env.close()
    assert result["max_state_dev"] == 0.0
    assert result["final_state_dev"] == 0.0
    assert result["ended"] == 1.0


@pytest.mark.skipif(not RL_SHARD.exists(), reason="RL demo data not available")
def test_rl_replay_relabel_and_action_space_round_trip() -> None:
    """Exact replay of an RL episode; the stored action is the env input and executes unchanged.

    `applied_action` is the executed action plus noise, so feeding it back is not exact; the stored
    `action` is, and every stored action lies in the actor's output range [-1, 1].
    """
    episodes, stored_task = read_shard(RL_SHARD)
    episode = episodes[0]
    source = AdamUPickPlaceEnv(task_from_stored(stored_task), Randomization())
    assert check_exact_replay(source, episode, "action")["max_state_dev"] == 0.0
    assert check_exact_replay(source, episode, "applied_action")["max_state_dev"] > 1e-4
    source.close()
    assert np.abs(episode["action"]).max() <= 1.0
    target = AdamUPickPlaceEnv(
        replace(task_from_stored(stored_task), p_start_held=0.0), Randomization()
    )
    out = relabel_episode(target, episode, "action")
    target.close()
    assert out["max_aligned_dev"] == 0.0
    assert out["terminal"][-1] and out["target_script"] and out["success_5mm"]
    assert not out["terminal"][:-1].any()
    # scripted steps are folded into one transition: fewer transitions than stored rows
    assert len(out["reward"]) < len(episode["action"])
    assert out["reward"].sum() == pytest.approx(float(episode["reward"].sum()), rel=1e-4)
    assert out["obs"].shape[1] == 31 and out["action"].shape[1] == 4


def test_truncated_final_row_is_stored_as_non_terminal() -> None:
    """An env cut by its time limit gives terminal 0, so the buffer bootstraps from next_obs."""
    task = TaskConfig(max_steps=3)
    env = AdamUPickPlaceEnv(task, Randomization())
    env.reset(seed=0)
    flags = []

    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(np.zeros(4, np.float32))
        flags.append((terminated, truncated))

    env.close()
    assert flags[-1] == (False, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_graph_critic_update_trains_with_fresh_subsets() -> None:
    """The graphed critic update stays finite, moves the weights and the target, and tracks the loss."""
    torch.manual_seed(3)
    device = torch.device("cuda")
    config = RlpdConfig(hidden_sizes=(16,), n_critics=4, utd=3, batch_size=8, cuda_graph=True)
    agent = SacAgent(31, 4, config, device)
    batches = {
        "obs": torch.randn(3, 8, 31, device=device),
        "action": torch.rand(3, 8, 4, device=device) * 2 - 1,
        "reward": torch.randn(3, 8, device=device),
        "next_obs": torch.randn(3, 8, 31, device=device),
        "terminal": torch.zeros(3, 8, device=device),
    }
    before = agent.critic.head.weight.detach().clone()
    losses = []

    for _ in range(20):
        stats = agent.update_round(batches)
        losses.append(float(stats["critic_loss"]))

    assert np.isfinite(losses).all()
    assert not torch.equal(before, agent.critic.head.weight)
    assert losses[-1] < losses[0]
