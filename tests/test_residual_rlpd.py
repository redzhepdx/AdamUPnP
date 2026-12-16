"""Residual RLPD: buffer shapes, zero-init residual, reward and terminal flags, chunk indexing."""

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from adamu_pnp.rlpd.agent import RlpdConfig
from adamu_pnp.rlpd.buffers import SymmetricSampler
from adamu_pnp.rlpd.networks import TanhGaussianActor
from adamu_pnp.rlpd.residual_agent import ResidualSacAgent, ResidualSpec
from adamu_pnp.rlpd.residual_buffers import FieldBuffer, transition_spec
from adamu_pnp.rlpd.residual_collector import ResidualCollector, run_episodes
from adamu_pnp.rlpd.residual_diagnostics import critic_shift_gap
from adamu_pnp.rlpd.residual_metrics import (
    eval_metrics,
    gain_metrics,
    rolling_metrics,
    termination_cause,
)
from adamu_pnp.rlpd.residual_offline import (
    ReplayedEpisode,
    _episode_rows,
    episode_features,
    outcome_of,
    reach_statistics,
)
from adamu_pnp.rlpd.residual_workers import task_with_overrides
from adamu_pnp.sim.env import STATE_DIM

CPU = torch.device("cpu")
FRAME_DIM = 3
CHUNK = 16


class FakeBase:
    """Frames are [time, 0, 0]; chunk entry k of query q of seed s is [s, q, k, 0]."""

    device = CPU
    chunk_length = CHUNK
    frame_dim = FRAME_DIM
    cond_dim = 2 * FRAME_DIM
    action_min = np.full(4, -1.0, np.float32)
    action_max = np.full(4, 1.0, np.float32)

    def encode_frames(self, observations: Sequence[dict[str, Any]]) -> torch.Tensor:
        frames = torch.zeros(len(observations), FRAME_DIM)
        frames[:, 0] = torch.tensor([float(o["state"][0]) for o in observations])
        return frames

    def query_chunks(self, queries: Sequence[tuple]) -> np.ndarray:
        out = np.zeros((len(queries), CHUNK, 4), np.float32)

        for row, (_, _, seed, index) in enumerate(queries):
            out[row, :, 0] = seed
            out[row, :, 1] = index
            out[row, :, 2] = np.arange(CHUNK)

        return out


class FakeWorkers:
    """Each episode runs `length` policy steps, then ends by success or by the time limit."""

    def __init__(self, n: int, length: int, success: bool) -> None:
        self.n, self.length, self.success = n, length, success
        self.steps = [0] * n
        self.goals: list[np.ndarray] = []

    def __len__(self) -> int:
        return self.n

    def _obs(self, t: int) -> dict[str, np.ndarray]:
        state = np.zeros(STATE_DIM, np.float32)
        state[0] = t
        return {"state": state}

    def reset(self, jobs: dict[int, tuple]) -> dict[int, dict[str, np.ndarray]]:
        for index in jobs:
            self.steps[index] = 0

        return {index: self._obs(0) for index in jobs}

    def step(self, actions: dict[int, np.ndarray]) -> dict[int, dict[str, Any]]:
        out = {}

        for index, goal in actions.items():
            self.goals.append(goal)
            self.steps[index] += 1
            done = self.steps[index] == self.length
            out[index] = {
                "observation": self._obs(self.steps[index]),
                "reward": 5.0,
                "terminated": done and self.success,
                "truncated": done and not self.success,
                "success": done and self.success,
                "n_script": 0,
            }

            if done:
                out[index]["success_mm"] = {5: self.success, 10: self.success, 15: self.success}
                out[index]["xy_err_mm"] = 0.0
                out[index]["metrics"] = {
                    "grasped": True, "carried": self.success, "placed": self.success,
                    "dropped": False, "left_flipped": False, "tilt_deg": 1.0,
                    "episode_len": self.length + 2, "mean_action_change": 0.1,
                    "edge_start": float(index % 2 == 1),
                }  # fmt: skip

        return out


def _spec() -> ResidualSpec:
    return ResidualSpec(feature_dim=2 * FRAME_DIM)


def _agent(spec: ResidualSpec | None = None) -> ResidualSacAgent:
    config = RlpdConfig(
        hidden_sizes=(16,), n_critics=4, utd=2, batch_size=8, cuda_graph=False,
        reward_scale=1.0, init_temperature=0.01,
    )  # fmt: skip
    return ResidualSacAgent(spec or _spec(), config, torch.full((4,), -1.0), torch.ones(4), CPU)


def _collect(length: int, success: bool, steps: int) -> tuple[FieldBuffer, list[dict[str, Any]]]:
    buffer = FieldBuffer(1000, transition_spec(2 * FRAME_DIM), CPU)
    collector = ResidualCollector(
        FakeWorkers(1, length, success), FakeBase(), None, buffer, iter([7, 8]), residual=False
    )
    collector.start()
    records = []

    for _ in range(steps):
        records.extend(collector.step())

    return buffer, records


def test_buffer_shapes_and_symmetric_sampling() -> None:
    """Every field has the spec shape; a batch is half offline rows, half online rows."""
    spec = transition_spec(6)
    offline, online = FieldBuffer(32, spec, CPU), FieldBuffer(32, spec, CPU)

    for buffer, value in ((offline, 0.0), (online, 1.0)):
        rows = {name: torch.zeros((16, *shape)) for name, (shape, _) in spec.items()}
        rows["reward"] = torch.full((16,), value)
        buffer.add_batch(rows)

    batch = SymmetricSampler(online, offline, 0.5).sample(8, n_batches=3)
    assert batch["obs"].shape == (3, 8, STATE_DIM)
    assert batch["feat"].shape == (3, 8, 6) and batch["feat"].dtype == torch.float16
    assert batch["chunk"].shape == (3, 8) and batch["chunk"].dtype == torch.int64
    assert torch.all(batch["reward"].mean(dim=1) == 0.5)


def test_residual_is_zero_at_init_and_bounded_by_the_scale() -> None:
    """tanh(mean) = 0 at init gives a_final == a_base exactly; samples stay inside the reach."""
    torch.manual_seed(0)
    agent = _agent()
    feat, a_base = torch.randn(32, 6), torch.rand(32, 4) * 2 - 1
    chunk = torch.randint(0, CHUNK, (32,))
    a_final, correction = agent.act(feat, a_base, chunk, deterministic=True)
    assert torch.equal(a_final, a_base) and torch.equal(correction, torch.zeros(32, 4))
    _, sampled = agent.act(feat, a_base, chunk)
    scale = torch.tensor([0.01, 0.01, 0.01, 0.0])
    assert torch.all(sampled.abs() <= scale + 1e-9) and torch.all(sampled[:, 3] == 0)
    assert sampled[:, :3].abs().max() > 0  # the std is small but not zero
    assert agent.target_entropy == pytest.approx(-12.0)
    assert float(agent.alpha.detach()) == pytest.approx(0.01, rel=1e-5)


def test_default_actor_init_is_unchanged() -> None:
    """Without the new options the head keeps its random init."""
    actor = TanhGaussianActor(5, 2, (8,))
    assert actor.head.weight.abs().sum() > 0
    zeroed = TanhGaussianActor(5, 2, (8,), zero_init_mean=True, log_std_init=-3.0)
    assert zeroed.head.weight.abs().sum() == 0
    assert torch.all(zeroed.head.bias[2:] == -3.0)
    mean, log_std = zeroed(torch.randn(4, 5))
    assert torch.all(mean == 0) and torch.all(log_std == -3.0)


def test_residual_actor_log_std_is_capped() -> None:
    """A large log-std head output is clamped to log_std_max; the state RLPD actor keeps +2."""
    actor = TanhGaussianActor(5, 2, (8,), log_std_max=-2.0)

    with torch.no_grad():
        actor.head.weight[2:].zero_()
        actor.head.bias[2:].fill_(1.5)

    _, log_std = actor(torch.randn(4, 5))
    assert torch.all(log_std == -2.0)
    assert ResidualSpec().log_std_max == -2.0
    agent = _agent()
    assert agent.actor.log_std_max == -2.0
    state_actor = TanhGaussianActor(5, 2, (8,))

    with torch.no_grad():
        state_actor.head.weight[2:].zero_()
        state_actor.head.bias[2:].fill_(1.5)

    assert torch.all(state_actor(torch.randn(4, 5))[1] == 1.5)


def test_actor_update_reports_the_residual_size_in_mm() -> None:
    """The actor stats carry the mean |delta| in mm (0 at the zero-init mean) and the std."""
    torch.manual_seed(0)
    agent = _agent()
    spec = transition_spec(2 * FRAME_DIM)
    batch = {name: torch.zeros((8, *shape)) for name, (shape, _) in spec.items()}
    batch["chunk"] = batch["chunk"].long()
    stats = agent.update_actor_residual(batch)
    assert float(stats["actor_mean_abs_delta_mm"]) < 1.0
    assert float(stats["actor_std"]) == pytest.approx(0.0498, rel=0.01)  # exp(-3)


def test_terminal_cuts_the_bootstrap_truncation_keeps_it() -> None:
    """Target = r for a terminal row and r + gamma * V(s') for a truncated one."""
    agent = _agent()

    for parameter in agent.target_critic.parameters():
        torch.nn.init.zeros_(parameter)

    agent.target_critic.head.bias.data.fill_(100.0)
    spec = transition_spec(6)
    batch = {name: torch.zeros((2, *shape), dtype=dtype) for name, (shape, dtype) in spec.items()}
    batch["reward"] = torch.tensor([1.0, 1.0])
    batch["terminal"] = torch.tensor([1.0, 0.0])
    members = torch.tensor([0, 1])
    value = agent._next_value(batch, members)
    assert torch.all(value == 100.0)
    stats = agent.update_critic(batch, members)
    expected = (1.0 + 1.0 + 0.99 * 100.0) / 2
    assert float(stats["target_mean"]) == pytest.approx(expected)


def test_collector_chunk_index_reward_and_terminal_on_success() -> None:
    """Chunk position cycles 0..15, the base is re-queried at 16 with query index 1, reward at the end."""
    buffer, records = _collect(length=40, success=True, steps=40)
    n = len(buffer)
    assert n == 40 and len(records) == 1 and records[0]["success_10mm"]
    data = {k: v[: len(buffer)] for k, v in buffer.data.items()}
    assert data["chunk"].tolist() == [t % CHUNK for t in range(40)]
    assert data["next_chunk"][:39].tolist() == [(t + 1) % CHUNK for t in range(39)]
    assert data["a_base"][:, 0].unique().tolist() == [7.0]
    assert data["a_base"][:, 1].tolist() == [float(t // CHUNK) for t in range(40)]
    assert data["a_base"][:, 2].tolist() == [float(t % CHUNK) for t in range(40)]
    assert data["next_a_base"][15, 1] == 1.0 and data["next_a_base"][15, 2] == 0.0
    assert data["reward"].tolist() == [0.0] * 39 + [1.0]
    assert data["terminal"].tolist() == [0.0] * 39 + [1.0]
    assert data["feat"][5].tolist() == [4.0, 0.0, 0.0, 5.0, 0.0, 0.0]  # [frame(t-1), frame(t)]
    assert data["feat"][0].tolist() == [0.0] * 6  # the first frame is repeated
    assert data["next_obs"][:, 0].tolist() == [float(t + 1) for t in range(40)]
    assert torch.equal(data["next_feat"][39], data["feat"][39])  # terminal row: filler


def test_truncation_is_not_terminal_and_keeps_its_next_features() -> None:
    """A time-limit end has terminal 0, reward 0 (the env's own reward is not used) and real next data."""
    buffer, records = _collect(length=16, success=False, steps=16)
    data = {k: v[: len(buffer)] for k, v in buffer.data.items()}
    assert len(records) == 1 and not records[0]["success"] and records[0]["truncated"]
    assert data["terminal"].sum() == 0 and data["reward"].sum() == 0
    assert data["next_chunk"][15] == 0 and data["next_a_base"][15, 1] == 1.0
    assert data["next_feat"][15, 3] == 16.0


def test_second_episode_uses_the_next_seed_and_restarts_the_chunk() -> None:
    """After an episode ends the slot resets with the next seed, chunk position 0, query index 0."""
    buffer, records = _collect(length=5, success=True, steps=8)
    data = {k: v[: len(buffer)] for k, v in buffer.data.items()}
    assert [r["seed"] for r in records] == [7]
    assert data["a_base"][5:, 0].unique().tolist() == [8.0]
    assert data["chunk"][5:].tolist() == [0, 1, 2]
    assert data["feat"][5].tolist() == [0.0] * 6


def test_offline_features_follow_the_same_indexing() -> None:
    """Offline path: cond = [frame(t-1), frame(t)], chunk of frame t is query t // 16, entry t % 16."""
    observations = []

    for t in range(40):
        state = np.zeros(STATE_DIM, np.float32)
        state[0] = t
        observations.append({"state": state})

    cond, a_base = episode_features(FakeBase(), observations, seed=11)
    assert cond.shape == (40, 2 * FRAME_DIM)
    assert cond[7].tolist() == [6.0, 0.0, 0.0, 7.0, 0.0, 0.0]
    assert cond[0, 0] == 0.0
    assert a_base[:, 1].tolist() == [float(t // CHUNK) for t in range(40)]
    assert a_base[:, 2].tolist() == [float(t % CHUNK) for t in range(40)]


def test_reach_statistics_count_the_dims_outside_the_scale() -> None:
    """A gap of 2 cm in x is outside a 1 cm reach, a gap of 5 mm in y is inside."""
    a_base = np.zeros((4, 4))
    a_final = np.zeros((4, 4))
    a_final[:2, 0] = 0.02
    a_final[:, 1] = 0.005
    obs = np.zeros((4, STATE_DIM))
    stats = reach_statistics(a_final, a_base, obs, np.array([0.01, 0.01, 0.01, 0.0]), 0.015)
    assert stats["outside_reach_share"]["x"] == 0.5
    assert stats["outside_reach_share"]["y"] == 0.0
    assert stats["xyz_all_inside_reach_share"] == 0.5


def _records(success: bool, episodes: int, n_workers: int = 2) -> list[dict[str, Any]]:
    workers = FakeWorkers(n_workers, 3, success)
    return run_episodes(workers, FakeBase(), None, list(range(episodes)), residual=False)


def test_episode_record_carries_the_imitation_fields() -> None:
    record = _records(True, 1, 1)[0]
    assert record["success_at_mm"] == {5: True, 10: True, 15: True}
    assert record["grasped"] and record["placed"] and record["carried"]
    assert record["episode_len"] == 5 and record["tilt_deg"] == 1.0
    assert record["cause"] == "success" and record["start_type"] == "flat"
    assert record["stage_steps"] == [3.0, 0.0, 0.0]
    assert len(record["abs_delta_mm_sum"]) == 3


def test_termination_cause_priority() -> None:
    assert termination_cause(True, False, True, {}) == "success"
    assert termination_cause(False, False, True, {"dropped": True}) == "fell"
    assert termination_cause(False, False, False, {"stopped_for_edge_lift": True}) == "edge"
    assert termination_cause(False, False, False, {"dropped": True}) == "dropped"
    assert termination_cause(False, True, False, {}) == "timeout"


def test_rolling_metrics_use_the_imitation_keys_and_weights() -> None:
    # The fake grades 5/10/15 mm only; IL summaries need every tolerance.
    records = _records(False, 4)

    for record in records:
        record["success_at_mm"] = {2: False, 3: False, 5: False, 10: False, 15: False}

    metrics = rolling_metrics("train", records)

    for key in ("success_5mm", "success_10mm", "success_15mm", "grasped", "carried", "placed",
                "xy_err_mm", "episode_len", "n_episodes", "cause/timeout",
                "resid_abs_delta_mm/x", "success_10mm_ci_low"):  # fmt: skip
        assert f"train/{key}" in metrics, key

    assert metrics["train/n_episodes"] == 4 and metrics["train/cause/timeout"] == 1.0
    assert metrics["train/grasped"] == 1.0 and metrics["train/success_10mm"] == 0.0
    assert rolling_metrics("train", []) == {}


def test_eval_metrics_split_by_start_type_and_gain() -> None:
    wins, losses = _records(True, 4), _records(False, 4)

    for record in wins + losses:
        record["success_at_mm"] = {t: record["success"] for t in (2, 3, 5, 10, 15)}

    result, base = eval_metrics("eval", wins), eval_metrics("eval_base", losses)
    assert result["eval/by_start/flat/n_episodes"] == 2.0
    assert result["eval/by_start/side/n_episodes"] == 2.0
    gain = gain_metrics("eval", "eval_base", result, base)
    assert gain["eval/gain/success_10mm"] == 1.0
    assert gain["eval/gain/by_start/side/success_5mm"] == 1.0


def _record_call(calls: list[tuple[int, int]], done: int, total: int) -> None:
    calls.append((done, total))


def test_run_episodes_reports_progress() -> None:
    calls: list[tuple[int, int]] = []
    run_episodes(
        FakeWorkers(2, 3, True), FakeBase(), None, list(range(6)), residual=False,
        on_progress=partial(_record_call, calls), progress_every=2,
    )  # fmt: skip
    assert calls[-1] == (6, 6) and all(total == 6 for _, total in calls)


def _batch(size: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random transitions of the residual spec with sensible hand positions and chunk indices."""
    generator = torch.Generator().manual_seed(seed)
    spec = transition_spec(2 * FRAME_DIM)
    batch = {}

    for name, (shape, dtype) in spec.items():
        batch[name] = torch.randn((size, *shape), generator=generator).to(dtype)

    batch["chunk"] = torch.randint(0, CHUNK, (size,), generator=generator)
    batch["next_chunk"] = torch.randint(0, CHUNK, (size,), generator=generator)
    batch["terminal"] = torch.zeros(size)
    batch["reward"] = torch.zeros(size)
    return batch


class _FlatCritic(torch.nn.Module):
    """Q = 0 for every state and action."""

    def __init__(self, members: int) -> None:
        super().__init__()
        self.members = members

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor, members: object = None
    ) -> torch.Tensor:
        return torch.zeros(self.members, obs.shape[0])


def test_residual_penalty_is_weight_times_squared_unit_norm() -> None:
    """penalty = w * mean ||delta / scale||^2, with delta / scale the actor's tanh output."""
    batch = _batch(8)
    torch.manual_seed(1)
    agent = _agent(ResidualSpec(feature_dim=2 * FRAME_DIM, penalty_weight=0.5))
    agent.actor.head.bias.data[:3] = 2.0  # a clearly nonzero mean
    x = agent.actor_input(batch["feat"], batch["a_base"], batch["chunk"])
    torch.manual_seed(2)
    unit, _ = agent.actor.sample(x)
    expected = float((unit.detach() ** 2).sum(dim=-1).mean())
    torch.manual_seed(2)
    stats = agent.update_actor_residual(batch)
    assert expected > 1.0  # saturated tanh, near the 3-dim maximum
    assert float(stats["residual_sq"]) == pytest.approx(expected, rel=1e-5)
    assert float(stats["residual_penalty"]) == pytest.approx(0.5 * expected, rel=1e-5)
    off = _agent(ResidualSpec(feature_dim=2 * FRAME_DIM, penalty_weight=0.0))
    assert float(off.update_actor_residual(batch)["residual_penalty"]) == 0.0


def test_residual_penalty_pulls_the_actor_towards_zero() -> None:
    """With flat Q, the penalty alone shrinks the mean residual; without it the mean stays."""
    batch = _batch(32)
    sizes = {}

    for weight in (0.0, 5.0):
        torch.manual_seed(3)
        agent = _agent(ResidualSpec(feature_dim=2 * FRAME_DIM, penalty_weight=weight))
        agent.critic = _FlatCritic(4)
        agent.log_alpha.data.fill_(-20.0)
        agent.actor.head.bias.data[:3] = 1.0

        for group in agent.actor_opt.param_groups:
            group["lr"] = 1e-2

        for _ in range(100):
            stats = agent.update_actor_residual(batch)

        sizes[weight] = float(stats["residual_sq"])

    assert sizes[0.0] > 1.0
    assert sizes[5.0] < 0.5 * sizes[0.0]


def test_offline_share_of_a_batch_follows_the_ratio() -> None:
    """A 25 % offline share of 256 rows is 64 offline rows first, then 192 online rows."""
    spec = transition_spec(6)
    offline, online = FieldBuffer(512, spec, CPU), FieldBuffer(512, spec, CPU)

    for buffer, value in ((offline, 0.0), (online, 1.0)):
        rows = {name: torch.zeros((256, *shape)) for name, (shape, _) in spec.items()}
        rows["reward"] = torch.full((256,), value)
        buffer.add_batch(rows)

    sampler = SymmetricSampler(online, offline, 0.25)
    assert sampler.split(256) == (64, 192)
    batch = sampler.sample(256, n_batches=2)
    assert torch.all(batch["reward"][:, :64] == 0.0) and torch.all(batch["reward"][:, 64:] == 1.0)


def test_residual_config_defaults_follow_the_decisions() -> None:
    """Offline share 0.25, penalty 0.1, rules on for training, off for the headline eval."""
    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[1] / "configs" / "train_residual_rlpd.yaml"
    )
    assert cfg.rlpd.offline_ratio == 0.25
    assert cfg.residual.penalty_weight == 0.1
    rules = OmegaConf.to_container(cfg.rules, resolve=True)
    assert rules["train"] == {
        "fail_on_wrong_drop": True, "fail_on_empty_grasp": True, "empty_grasp_grace_steps": 10,
    }  # fmt: skip
    assert rules["eval_expanded"] == rules["train"]
    assert rules["eval_original"] == {"fail_on_wrong_drop": False, "fail_on_empty_grasp": False}
    assert rules["deterministic_render"] is True


def test_task_overrides_merge_into_the_stored_eval_overrides() -> None:
    """New eval_overrides keys are added next to the stored ones; the input task is not changed."""
    task = {"max_delta": 0.015, "eval_overrides": {"action_noise_std": 0.0}}
    merged = task_with_overrides(task, {"fail_on_wrong_drop": True})
    assert merged["eval_overrides"] == {"action_noise_std": 0.0, "fail_on_wrong_drop": True}
    assert task["eval_overrides"] == {"action_noise_std": 0.0}


def _replayed(length: int, **flags: bool | str) -> ReplayedEpisode:
    """A replayed episode of `length` rows over FakeBase frames, with outcome fields from `flags`."""
    observations = []

    for t in range(length + 1):
        state = np.zeros(STATE_DIM, np.float32)
        state[0] = t
        observations.append({"state": state})

    values = {
        "terminated": False,
        "truncated": False,
        "success": False,
        "cause": "",
        "data_ended": False,
    }
    values.update(flags)
    reward = np.zeros(length, np.float32)
    reward[-1] = 1.0 if values["success"] else 0.0
    return ReplayedEpisode(
        observations, np.zeros((length, 4), np.float32), np.zeros((length, 4)), reward,
        values["terminated"], values["truncated"], values["success"], values["cause"],
        values["data_ended"], 0.0, 0.0,
    )  # fmt: skip


def test_data_end_is_truncated_and_a_rule_failure_is_terminal() -> None:
    """Stored data that just ends bootstraps (terminal 0, reward 0); a failure rule cuts it (terminal 1, reward 0)."""
    ended = _episode_rows(FakeBase(), _replayed(20, data_ended=True), seed=3)
    assert outcome_of(_replayed(20, data_ended=True)) == "truncated"
    assert ended["terminal"].sum() == 0 and ended["reward"].sum() == 0
    assert bool(ended["truncated"][-1]) and not ended["truncated"][:-1].any()
    assert ended["next_feat"][-1, 3] == 20.0  # the real next frame, not a filler

    failed = _replayed(20, terminated=True, cause="wrong_drop")
    cut = _episode_rows(FakeBase(), failed, seed=3)
    assert outcome_of(failed) == "wrong_drop"
    assert cut["terminal"][-1] == 1.0 and cut["reward"].sum() == 0
    assert not cut["truncated"].any()

    won = _replayed(20, terminated=True, success=True, cause="success")
    assert (
        outcome_of(won) == "success" and _episode_rows(FakeBase(), won, seed=3)["reward"][-1] == 1.0
    )
    assert outcome_of(_replayed(20, truncated=True)) == "truncated"
    assert outcome_of(_replayed(20, terminated=True, cause="fell")) == "fell"


def test_failure_rule_causes_reach_the_episode_cause() -> None:
    """The env's rule cause names the episode cause, after success and a fall."""
    assert termination_cause(False, False, False, {}, "empty_grasp") == "empty_grasp"
    assert termination_cause(False, False, False, {}, "wrong_drop") == "wrong_drop"
    assert termination_cause(False, False, True, {}, "wrong_drop") == "fell"
    assert termination_cause(True, False, False, {}, "wrong_drop") == "success"
    assert termination_cause(False, True, False, {}, "") == "timeout"


def test_shift_gap_reports_the_share_of_higher_q() -> None:
    """A critic that likes +x moves gives a higher Q for about half of the random 2 mm shifts."""
    agent = _agent()
    batch = _batch(64)
    batch["obs"][:, 14:17] = batch["a_base"][:, :3]  # hand at the base goal: no clipping

    class _XCritic(torch.nn.Module):
        def forward(
            self, obs: torch.Tensor, action: torch.Tensor, members: object = None
        ) -> torch.Tensor:
            return action[:, :1].transpose(0, 1).expand(4, -1)

    agent.critic = _XCritic()
    result = critic_shift_gap(agent, {k: batch[k] for k in ("obs", "a_base", "chunk")}, 0.002, 32, 0)
    assert result["n_pairs"] == 64 * 32
    assert 0.4 < result["fraction_q_higher"] < 0.6
    assert abs(result["mean_gap"]) < 0.01  # mean of +-0.13 * direction cosine
