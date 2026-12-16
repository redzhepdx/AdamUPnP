"""A tiny chunk pool: run a function over chunks of seeds in worker processes, or inline."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import torch


def _init_worker() -> None:
    """One torch thread per worker: the policies are tiny and the cores belong to the envs."""
    torch.set_num_threads(1)


class ChunkPool:
    """Worker processes (spawned, so MuJoCo state is never forked) or an inline fallback."""

    def __init__(self, n_workers: int) -> None:
        """Start the pool.

        Args:
            n_workers: Number of processes; 0 runs every chunk in the calling process (tests).
        """
        self.n_workers = n_workers
        self.executor = None

        if n_workers > 0:
            self.executor = ProcessPoolExecutor(
                n_workers, mp_context=get_context("spawn"), initializer=_init_worker
            )

    def map(self, function: Callable[..., Any], chunks: list[Any]) -> list[Any]:
        """Apply `function` to every chunk, in order.

        Args:
            function: Module-level callable (it is pickled for the workers).
            chunks: One argument per call.
        """

        if self.executor is None:
            return [function(chunk) for chunk in chunks]

        return list(self.executor.map(function, chunks))

    def close(self) -> None:
        """Shut the workers down."""

        if self.executor is not None:
            self.executor.shutdown()
            self.executor = None
