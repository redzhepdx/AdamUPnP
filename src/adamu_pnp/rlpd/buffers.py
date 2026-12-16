"""Replay buffers on the training device and the symmetric offline / online sampler."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

BATCH_KEYS = ("obs", "action", "reward", "next_obs", "terminal")


class TransitionBuffer:
    """Fixed-capacity ring buffer of (s, a, r, s', terminal) held as device tensors.

    `terminal` is 1 only for a true episode end; a time-limit truncation is stored as 0 so the
    critic bootstraps from `next_obs`.
    """

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device) -> None:
        """Allocate the storage.

        Args:
            capacity: Maximum transitions kept; the oldest are overwritten.
            obs_dim: Observation size.
            act_dim: Action size.
            device: Device of the stored tensors.
        """
        self.capacity = capacity
        self.device = device
        self.size = 0
        self.cursor = 0
        self.data = {
            "obs": torch.zeros(capacity, obs_dim, device=device),
            "action": torch.zeros(capacity, act_dim, device=device),
            "reward": torch.zeros(capacity, device=device),
            "next_obs": torch.zeros(capacity, obs_dim, device=device),
            "terminal": torch.zeros(capacity, device=device),
        }

    def __len__(self) -> int:
        """Number of stored transitions."""
        return self.size

    def add_batch(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_obs: np.ndarray,
        terminal: np.ndarray,
    ) -> None:
        """Append n transitions (wrapping around at capacity).

        Args:
            obs: (n, obs_dim) raw observations.
            action: (n, act_dim) env-input actions in [-1, 1].
            reward: (n,) per-transition reward (script steps already summed).
            next_obs: (n, obs_dim) true next observation (the final one on an episode end).
            terminal: (n,) 1 for a true terminal, 0 otherwise (also 0 for truncation).
        """
        n = len(reward)
        index = (self.cursor + torch.arange(n, device=self.device)) % self.capacity
        values = (obs, action, reward, next_obs, terminal)

        for key, value in zip(BATCH_KEYS, values):
            self.data[key][index] = torch.as_tensor(
                np.asarray(value, dtype=np.float32), device=self.device
            )

        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        """Uniform sample with replacement.

        Args:
            n: Number of transitions.
            generator: Optional device generator for reproducible draws.
        """
        index = torch.randint(0, self.size, (n,), device=self.device, generator=generator)
        return {key: value[index] for key, value in self.data.items()}


def load_offline_buffer(
    path: str | Path,
    device: torch.device,
    include_sources: Sequence[str] | None = None,
) -> tuple[TransitionBuffer, dict[str, Any]]:
    """Read a buffer written by `tools/build_rlpd_buffer.py` into a `TransitionBuffer`.

    Args:
        path: The compressed npz (obs, actions, rewards, next_obs, terminals, source_tag, ...).
        device: Device of the buffer.
        include_sources: Source names to keep; None keeps every source in the file.

    Returns:
        (buffer, {"counts": transitions per kept source, "sources": names in the file}).

    Raises:
        ValueError: If no transition is left after the source filter.
    """
    with np.load(path, allow_pickle=False) as stored:
        names = [str(n) for n in stored["source_names"]]
        tags = stored["source_tag"]
        keep = np.ones(len(tags), dtype=bool)

        if include_sources is not None:
            wanted = [names.index(s) for s in include_sources if s in names]
            keep = np.isin(tags, wanted)

        if not keep.any():
            raise ValueError(f"no offline transitions left from sources {include_sources}")

        buffer = TransitionBuffer(
            int(keep.sum()), stored["obs"].shape[1], stored["actions"].shape[1], device
        )
        buffer.add_batch(
            stored["obs"][keep],
            stored["actions"][keep],
            stored["rewards"][keep],
            stored["next_obs"][keep],
            stored["terminals"][keep].astype(np.float32),
        )
        counts = {n: int((tags[keep] == i).sum()) for i, n in enumerate(names)}

    return buffer, {"counts": counts, "sources": names}


class SymmetricSampler:
    """Draws each batch half from the offline buffer and half from the online buffer (RLPD)."""

    def __init__(
        self,
        online: TransitionBuffer,
        offline: TransitionBuffer | None,
        offline_ratio: float = 0.5,
    ) -> None:
        """Hold both buffers.

        Args:
            online: Replay of the agent's own experience.
            offline: Prior data; None gives a plain online sampler.
            offline_ratio: Share of every batch drawn from `offline`; 0.5 is the paper's rule.
        """
        self.online = online
        self.offline = offline
        self.offline_ratio = offline_ratio

    def split(self, batch_size: int) -> tuple[int, int]:
        """(n_offline, n_online) for one batch.

        With no offline data the whole batch is online; with an empty online buffer the whole batch
        is offline (the first updates, before the agent has produced any data).

        Args:
            batch_size: Transitions per batch.
        """

        if self.offline is None or self.offline_ratio <= 0:
            return 0, batch_size

        if len(self.online) == 0:
            return batch_size, 0

        n_offline = int(round(batch_size * self.offline_ratio))
        return n_offline, batch_size - n_offline

    def sample(self, batch_size: int, n_batches: int = 1) -> dict[str, Tensor]:
        """`n_batches` batches stacked as (n_batches, batch_size, ...), offline rows first.

        Args:
            batch_size: Transitions per batch.
            n_batches: Batches drawn at once (one per critic update).
        """
        n_offline, n_online = self.split(batch_size)
        parts = []

        if n_offline:
            parts.append(self.offline.sample(n_offline * n_batches))

        if n_online:
            parts.append(self.online.sample(n_online * n_batches))

        out = {}

        for key in parts[0]:
            rows = [p[key].reshape(n_batches, -1, *p[key].shape[1:]) for p in parts]
            out[key] = torch.cat(rows, dim=1)

        return out
