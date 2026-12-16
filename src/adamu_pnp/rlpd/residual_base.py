"""The frozen Diffusion Policy behind the residual agent: observation features and action chunks.

Both the online collector and the offline buffer builder call the same two methods, so a stored
feature or base action cannot depend on which path produced it:

* `encode_frames` -> per-frame conditioning features (normalised state + image features);
* `query_chunks`  -> the base action chunk of one query, seeded per (episode seed, query index)
  exactly as `BatchedChunkPolicy` seeds a sim-eval episode.

The conditioning of an observation pair is `[frame(t-1), frame(t)]` (the policy's `n_obs_steps` is
2; at an episode start the first frame is repeated), the same vector the policy's U-Net receives.
"""

from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from torch import Tensor

from adamu_pnp.imitation.sim_eval import BatchedChunkPolicy

ENCODE_CHUNK = 64  # frames per encoder forward; bounds the GPU memory of an offline episode


class FrozenBase(BatchedChunkPolicy):
    """A `BatchedChunkPolicy` with frozen weights and stateless feature and chunk methods."""

    def __init__(self, checkpoint: Path, cameras: list[str], device: str = "cuda") -> None:
        """Load the checkpoint and freeze it.

        Args:
            checkpoint: `<run>/checkpoints/<step>/pretrained_model` directory.
            cameras: Observation image keys of the dataset (image, wrist_image, top).
            device: Torch device.
        """
        super().__init__(checkpoint, cameras, device)
        self.policy.requires_grad_(False)
        self.chunk_length = int(self.n_action_steps)
        self.image_keys = list(self.policy.config.image_features)
        stats = self.postprocessor.steps[0]._tensor_stats["action"]
        self.action_min = stats["min"].cpu().numpy().astype(np.float32)
        self.action_max = stats["max"].cpu().numpy().astype(np.float32)
        probe = self._frame_batch([self._probe_frame()])
        self.frame_dim = int(self.policy.diffusion._prepare_global_conditioning(probe).shape[1])
        self.cond_dim = self.frame_dim * self.n_obs_steps

    def _probe_frame(self) -> dict[str, np.ndarray]:
        """A black observation, only used to read the feature width."""
        frame = {"state": np.zeros(31, dtype=np.float32)}

        for camera in self.cameras:
            frame[camera] = np.zeros((256, 256, 3), dtype=np.uint8)

        return frame

    def normalise_action(self, action: np.ndarray) -> np.ndarray:
        """Absolute action -> [-1, 1] with the policy's MIN_MAX statistics.

        Args:
            action: (..., 4) hand goal [m] and jaw command.
        """
        span = np.maximum(self.action_max - self.action_min, 1e-8)
        return (2.0 * (action - self.action_min) / span - 1.0).astype(np.float32)

    def _frame_batch(self, observations: Sequence[dict[str, np.ndarray]]) -> dict[str, Tensor]:
        """Preprocessed single-frame batch in the layout `_prepare_global_conditioning` reads.

        Args:
            observations: Env observations under the dataset image keys, one per row.
        """
        batch = self.preprocessor(self._batch_of(observations))
        images = torch.stack([batch[key] for key in self.image_keys], dim=-4)
        return {OBS_STATE: batch["observation.state"][:, None], OBS_IMAGES: images[:, None]}

    @torch.no_grad()
    def encode_frames(self, observations: Sequence[dict[str, np.ndarray]]) -> Tensor:
        """Per-frame conditioning features, (N, frame_dim) float32 on the policy device.

        Args:
            observations: Env observations under the dataset image keys ("state", one (H, W, 3)
                uint8 array per image key); each is encoded on its own, so batching does not
                change a row beyond float rounding.
        """
        flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        rows = []

        try:
            for start in range(0, len(observations), ENCODE_CHUNK):
                batch = self._frame_batch(observations[start : start + ENCODE_CHUNK])
                rows.append(self.policy.diffusion._prepare_global_conditioning(batch).float())
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags

        return torch.cat(rows)

    @torch.no_grad()
    def query_chunks(
        self, queries: Sequence[tuple[dict[str, Any], dict[str, Any], int, int]]
    ) -> np.ndarray:
        """Base action chunks, one per query, un-normalised: (n, chunk_length, 4) float32.

        Args:
            queries: (previous observation, current observation, episode seed, query index) per
                chunk; at an episode start the previous observation is the current one. The
                sampling noise depends on (seed, query index) only.
        """

        if not queries:
            return np.zeros((0, self.chunk_length, 4), dtype=np.float32)

        slots = list(range(len(queries)))

        for slot, (previous, current, seed, index) in zip(slots, queries):
            self.histories[slot] = deque([previous, current], maxlen=self.n_obs_steps)
            self.episode_seeds[slot] = int(seed)
            self.query_counts[slot] = int(index)

        chunks = self._query(slots).detach().cpu().numpy()[..., :4]
        return chunks.astype(np.float32)
