"""Replay of residual transitions: critic state, frozen base features, base actions, chunk index.

`FieldBuffer` is a fixed-capacity ring buffer over a named field spec; `SymmetricSampler` (which
only asks for `len` and `sample`) mixes an offline and an online one. Features are stored as float16
and cast on use.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from adamu_pnp.sim.env import STATE_DIM

# name -> (trailing shape, dtype). `action` is the final absolute hand goal, `a_base` the base
# action of the same step, `chunk` the position in the base chunk (0 at a query step).
TRANSITION_FIELDS = ("obs", "feat", "a_base", "chunk", "action", "reward", "terminal",
                     "next_obs", "next_feat", "next_a_base", "next_chunk")  # fmt: skip


def transition_spec(feature_dim: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Field spec of a residual transition buffer.

    Args:
        feature_dim: Width of the stored base conditioning vector.
    """
    return {
        "obs": ((STATE_DIM,), torch.float32),
        "feat": ((feature_dim,), torch.float16),
        "a_base": ((4,), torch.float32),
        "chunk": ((), torch.int64),
        "action": ((4,), torch.float32),
        "reward": ((), torch.float32),
        "terminal": ((), torch.float32),
        "next_obs": ((STATE_DIM,), torch.float32),
        "next_feat": ((feature_dim,), torch.float16),
        "next_a_base": ((4,), torch.float32),
        "next_chunk": ((), torch.int64),
    }


class FieldBuffer:
    """Ring buffer of transitions held as device tensors, one tensor per field."""

    def __init__(
        self,
        capacity: int,
        spec: dict[str, tuple[tuple[int, ...], torch.dtype]],
        device: torch.device,
    ) -> None:
        """Allocate the storage.

        Args:
            capacity: Maximum transitions kept; the oldest are overwritten.
            spec: Field name -> (trailing shape, dtype).
            device: Device of the stored tensors.
        """
        self.capacity = capacity
        self.device = device
        self.size = 0
        self.cursor = 0
        self.data = {
            name: torch.zeros((capacity, *shape), dtype=dtype, device=device)
            for name, (shape, dtype) in spec.items()
        }

    def __len__(self) -> int:
        """Number of stored transitions."""
        return self.size

    def add_batch(self, rows: dict[str, Any]) -> None:
        """Append n transitions (wrapping around at capacity).

        Args:
            rows: Field name -> (n, ...) array or tensor, one entry per field of the spec.
        """
        n = len(rows["reward"])
        index = (self.cursor + torch.arange(n, device=self.device)) % self.capacity

        for name, store in self.data.items():
            store[index] = torch.as_tensor(rows[name], device=self.device).to(store.dtype)

        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        """Uniform sample with replacement.

        Args:
            n: Number of transitions.
            generator: Optional device generator for reproducible draws.
        """
        index = torch.randint(0, self.size, (n,), device=self.device, generator=generator)
        return {name: store[index] for name, store in self.data.items()}

    def save(self, path: Path) -> None:
        """Write the filled part of the buffer and its cursor to one file.

        Args:
            path: Output file (torch format).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        filled = {name: store[: self.size].cpu() for name, store in self.data.items()}
        torch.save({"data": filled, "size": self.size, "cursor": self.cursor}, path)

    def load(self, path: Path) -> None:
        """Replace the contents with a buffer written by `save` (capacity must hold it).

        Args:
            path: File written by `save`.
        """
        stored = torch.load(path, map_location="cpu")
        size = int(stored["size"])

        if size > self.capacity:
            raise ValueError(f"{path} holds {size} transitions, capacity is {self.capacity}")

        for name, store in self.data.items():
            store[:size] = stored["data"][name].to(self.device)

        self.size = size
        self.cursor = int(stored["cursor"]) % self.capacity


def load_offline_residual_buffer(
    path: Path, device: torch.device
) -> tuple[FieldBuffer, dict[str, Any]]:
    """Read the npz written by `residual_offline.build_residual_offline` into a `FieldBuffer`.

    Args:
        path: The npz (obs, feat, a_base, chunk, action, reward, terminal, ... per transition).
        device: Device of the buffer.

    Returns:
        (buffer, {"transitions", "episodes", "success_rewards"}).
    """
    with np.load(path, allow_pickle=False) as stored:
        feature_dim = stored["feat"].shape[1]
        buffer = FieldBuffer(len(stored["reward"]), transition_spec(feature_dim), device)
        buffer.add_batch({name: stored[name] for name in TRANSITION_FIELDS})
        info = {
            "transitions": int(len(stored["reward"])),
            "episodes": int(len(np.unique(stored["episode_id"]))),
            "success_rewards": int((stored["reward"] > 0).sum()),
        }

    return buffer, info
