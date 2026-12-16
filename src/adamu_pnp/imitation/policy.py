"""A trained LeRobot policy (ACT, Diffusion, SmolVLA) behind the `rollout.Policy` interface."""

import time
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from adamu_pnp.imitation.features import TASK_PROMPT, imitation_state


class ImitationPolicy:
    """Loads a checkpoint's weights and its saved pre/post-processors; acts from images + state.

    The observation is turned into the same tensors the dataset yields (float images in [0, 1],
    CHW; the 11-d IL state), then the saved preprocessor normalises it and the saved postprocessor
    un-normalises the action, so training and deployment cannot disagree.
    """

    def __init__(
        self,
        checkpoint: Path,
        cameras: list[str],
        device: str = "cuda",
        n_action_steps: int | None = None,
        task: str = TASK_PROMPT,
    ) -> None:
        """Load the policy.

        Args:
            checkpoint: `<run>/checkpoints/<step>/pretrained_model` directory.
            cameras: Env camera names; sent as observation.images.<camera>.
            device: Torch device.
            n_action_steps: Override of how many actions of a predicted chunk are executed before
                the next query; None keeps the trained value.
            task: Language instruction (used by SmolVLA only).
        """
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.device = device

        if n_action_steps is not None:
            config.n_action_steps = n_action_steps

        self.policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config)
        self.policy.to(device).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config, pretrained_path=checkpoint
        )
        self.cameras = list(cameras)
        self.device = device
        self.task = task
        self.n_action_steps = config.n_action_steps
        self.step_index = 0
        self.latencies_ms: list[float] = []
        self.query_latencies_ms: list[float] = []

    def reset(self) -> None:
        """Clear the action queue and the observation history before an episode."""
        self.policy.reset()
        self.step_index = 0

    def _build_batch(self, observation: dict[str, np.ndarray]) -> dict[str, torch.Tensor | str]:
        """Unbatched observation dict as the dataset would yield it.

        Args:
            observation: Env observation: "state" (31,) and one (H, W, 3) uint8 array per camera.
        """
        batch = {"observation.state": torch.from_numpy(imitation_state(observation["state"]))}

        for camera in self.cameras:
            image = torch.from_numpy(observation[camera]).permute(2, 0, 1).float() / 255.0
            batch[f"observation.images.{camera}"] = image

        batch["task"] = self.task
        return batch

    @torch.no_grad()
    def __call__(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Action (4,) for one observation; times the whole call on the GPU.

        Args:
            observation: Env observation: "state" (31,) and one (H, W, 3) uint8 array per camera.
        """
        torch.cuda.synchronize()
        start = time.perf_counter()
        batch = self.preprocessor(self._build_batch(observation))
        action = self.postprocessor(self.policy.select_action(batch))
        torch.cuda.synchronize()
        elapsed_ms = 1000.0 * (time.perf_counter() - start)
        self.latencies_ms.append(elapsed_ms)

        if self.step_index % self.n_action_steps == 0:
            self.query_latencies_ms.append(elapsed_ms)

        self.step_index += 1
        return action.detach().cpu().numpy().reshape(-1)[:4].astype(np.float32)
