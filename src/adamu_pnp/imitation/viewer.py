"""Live window to watch an IL checkpoint drive the sim, from the training demos' starts or from the
held-out eval starts.

One episode at a time, in this process (no worker pool). starts=train: the env, the start
snapshots, the policy wrapper, the absolute-goal conversion and the `eval_overrides` of the dataset
are the ones the overfit check (`fit_checks.run_checks`) uses. starts=heldout: they are the ones
`sim_eval.final_evaluation` uses (preset of the set, `env.reset(seed)`, the dataset's task as
stored), so the seed shown is the seed scored.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pygame
import torch

from adamu_pnp.data.failure_states import load_failure_entries
from adamu_pnp.imitation.action_space import is_absolute_goal
from adamu_pnp.imitation.dataset import read_splits, read_task
from adamu_pnp.imitation.fit_checks import (
    ENV_RANDOMIZATION,
    load_demos_at,
    raw_by_dataset_index,
    with_limiter,
)
from adamu_pnp.imitation.sim_eval import BatchedChunkPolicy, dataset_camera_spec
from adamu_pnp.imitation.sim_workers import advance_env, eval_overrides, make_eval_env, noise_free
from adamu_pnp.sim.env import AdamUPickPlaceEnv

FRONT_SIZE = (480, 640)  # third-person pane (height, width) [px]
PANE = 256  # policy and demo camera panes, square [px]
DECORATION_H = 80  # height kept free for the window title bar and the desktop panel [px]
SCALE_STEP, MIN_SCALE = 0.05, 0.5  # window scale reduction step and floor
STRIP_LINES = 7  # text lines the strip below the panes holds


class EpisodeWindow:
    """A pygame window: front view, the policy's cameras, the demo's cameras and a text overlay.

    With `text_strip` the text never touches a camera image: each camera pane has a label band above
    it and the status and help text sit in a panel under the third-person pane. `scale` enlarges the panes for
    display only; `front_size` is the size the third-person view has to be rendered at.
    """

    def __init__(
        self, cameras: list[str], show_demo: bool = True, scale: float = 1.0,
        text_strip: bool = False,
    ) -> None:  # fmt: skip
        """Open the window.

        Args:
            cameras: Dataset cameras, one pane each in the policy column and in the demo column.
            show_demo: False drops the demo column (held-out starts have no demo).
            scale: Window size factor (1.0 = the 640 x 480 front pane and 256 px camera panes). It
                is lowered in steps of 0.05 until the window fits the desktop, and the log says so.
            text_strip: Put the text in a panel under the third-person pane (and a label band above each camera
                pane) instead of over the third-person image.
        """
        self.cameras = list(cameras)
        self.show_demo, self.text_strip = show_demo, text_strip
        pygame.init()
        info = pygame.display.Info()
        limit = (info.current_w, max(1, info.current_h - DECORATION_H))
        self.scale = scale
        width, height = self._layout(self.scale)

        while (width > limit[0] or height > limit[1]) and self.scale > MIN_SCALE:
            self.scale = round(self.scale - SCALE_STEP, 2)
            width, height = self._layout(self.scale)

        if self.scale != scale:
            print(
                f"window_scale {scale} does not fit the {limit[0]}x{limit[1]} display; using {self.scale}"
            )

        print(f"review window {width}x{height} px (scale {self.scale})")
        self.screen = pygame.Surface((width, height))
        self.window = pygame.display.set_mode((width, height))
        pygame.display.set_caption("IL checkpoint viewer")

    def _layout(self, scale: float) -> tuple[int, int]:
        """Set the pane sizes, fonts and strip height of one scale; return the window size.

        Args:
            scale: Window size factor.

        Returns:
            Window (width, height) [px].
        """
        factor = scale if self.text_strip else 1.0
        self.front_size = (round(FRONT_SIZE[0] * factor), round(FRONT_SIZE[1] * factor))
        self.pane = round(PANE * factor)
        self.font = pygame.font.Font(None, 26 + round(6 * (factor - 1)))
        self.small = pygame.font.Font(None, 20 + round(4 * (factor - 1)))
        self.front_rect = pygame.Rect(0, 0, self.front_size[1], self.front_size[0])
        columns = 2 if self.show_demo else 1
        width = self.front_size[1] + columns * self.pane

        if not self.text_strip:
            self.label_h = self.strip_h = 0
            return width, max(self.front_size[0], self.pane * len(self.cameras))

        self.label_h = self.small.get_linesize() + 4
        self.strip_h = STRIP_LINES * self.font.get_linesize() + 16
        cameras_h = (self.pane + self.label_h) * len(self.cameras)
        return width, max(self.front_size[0] + self.strip_h, cameras_h)

    def pump(self, extra_keys: dict[int, str] | None = None) -> list[str]:
        """Key presses since the last call, as commands.

        Args:
            extra_keys: pygame key code to command, added to (and overriding) the default keys.

        Returns:
            Any of "next", "prev", "pause", "restart", "quit", or a command of `extra_keys`.
        """
        keys = {
            pygame.K_RIGHT: "next", pygame.K_n: "next", pygame.K_LEFT: "prev", pygame.K_p: "prev",
            pygame.K_SPACE: "pause", pygame.K_r: "restart", pygame.K_ESCAPE: "quit",
        } | (extra_keys or {})  # fmt: skip
        commands = []

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                commands.append("quit")
            elif event.type == pygame.KEYDOWN and event.key in keys:
                commands.append(keys[event.key])

        return commands

    def blit(self, image: np.ndarray, position: tuple[int, int], side: int | None = None) -> None:
        """Draw an (H, W, 3) uint8 image.

        Args:
            image: RGB image.
            position: Top-left pixel (x, y).
            side: Draw it stretched to a square of this side [px]; None keeps its size.
        """
        height, width = image.shape[:2]
        surface = pygame.image.frombuffer(
            np.ascontiguousarray(image).tobytes(), (width, height), "RGB"
        )

        if side is not None and side != width:
            surface = pygame.transform.scale(surface, (side, side))

        self.screen.blit(surface, position)

    def text(self, text: str, position: tuple[int, int], font: pygame.font.Font) -> None:
        """Draw multi-line text with a dark outline.

        Args:
            text: Lines separated by newlines.
            position: Top-left pixel (x, y).
            font: Font to use.
        """
        x, y = position

        for line in text.split("\n"):
            self.screen.blit(font.render(line, True, (0, 0, 0)), (x + 1, y + 1))
            self.screen.blit(font.render(line, True, (255, 255, 255)), (x, y))
            y += font.get_linesize()

    def draw(
        self, front: np.ndarray, policy_images: dict[str, np.ndarray],
        demo_images: dict[str, np.ndarray] | None, text: str,
        border: tuple[int, int, int] | None = None, help_text: str | None = None,
    ) -> None:  # fmt: skip
        """Compose and show one frame.

        Args:
            front: Third-person render, `front_size` (480 x 640 at scale 1).
            policy_images: Camera name to the (256, 256, 3) frame the policy sees now.
            demo_images: Camera name to the demo's frame at the same step; None draws no demo column.
            text: Status lines (over the front pane, or in the strip with `text_strip`).
            border: RGB colour of a frame drawn round the third-person pane; None draws none.
            help_text: Key help lines, drawn in the bottom-right corner of the text panel (appended to `text`
                without a strip).
        """
        self.screen.fill((20, 20, 20))
        self.blit(front, (0, 0))

        if border is not None:
            width = max(6, round(6 * self.scale)) if self.text_strip else 6
            pygame.draw.rect(self.screen, border, self.front_rect, width)

        left = self.front_size[1]

        for row, camera in enumerate(self.cameras):
            top = row * (self.pane + self.label_h)
            side = self.pane if self.text_strip else None
            self.blit(policy_images[camera], (left, top + self.label_h), side)
            self.text(
                f"policy {camera}", (left + 6, top + (2 if self.text_strip else 4)), self.small
            )

            if demo_images is not None:
                self.blit(demo_images[camera], (left + self.pane, top + self.label_h), side)
                self.text(f"demo {camera}", (left + self.pane + 6, top + 4), self.small)

        if self.text_strip:
            top = self.front_size[0]
            width = self.front_size[1]
            pygame.draw.rect(
                self.screen, (35, 35, 35), (0, top, width, self.screen.get_height() - top)
            )
            self.text(text, (10, top + 8), self.font)
            lines = (help_text or "").split("\n")
            help_w = max(self.small.size(line)[0] for line in lines)
            help_h = len(lines) * self.small.get_linesize()
            help_pos = (width - help_w - 10, self.screen.get_height() - help_h - 8)
            self.text("\n".join(lines), help_pos, self.small)
        else:
            self.text(text if help_text is None else f"{text}\n{help_text}", (10, 8), self.font)

        self.window.blit(self.screen, (0, 0))
        pygame.display.flip()

    def show_message(self, message: str) -> None:
        """Replace the window content by one text line (used while loading).

        Args:
            message: Text drawn at the top-left corner.
        """
        self.screen.fill((20, 20, 20))
        self.text(message, (10, 8), self.font)
        self.window.blit(self.screen, (0, 0))
        pygame.display.flip()
        pygame.event.pump()

    def close(self) -> None:
        """Close the window."""
        pygame.quit()


def overlay_text(
    env: AdamUPickPlaceEnv, title: str, step: int, policy: BatchedChunkPolicy, result: dict[str, Any] | None,
    paused: bool,
) -> str:  # fmt: skip
    """Status lines of the current frame.

    Args:
        env: Env with a running episode.
        title: First line: which episode this is (set, index, seed).
        step: Env steps executed so far.
        policy: Policy wrapper (its n_action_steps is shown).
        result: Episode metrics once finished, else None.
        paused: Whether playback is paused.
    """
    metrics = env._metrics
    lines = [
        f"{title}{'  PAUSED' if paused else ''}",
        f"step {step}/{env.task.max_steps}   n_action_steps {policy.n_action_steps}",
        f"xy err {1000.0 * env.xy_err():.1f} mm   tilt {env.tilt_deg():.1f} deg",
        f"grasped {metrics['grasped']}  carried {metrics['carried']}  placed {env.is_placed_now()}",
    ]

    if result is not None:
        lines.append(
            f"DONE success_2mm {result['success_at_mm'][2]}  success_5mm {result['success_at_mm'][5]}"
            "   (Right next, Left prev, R restart, Esc quit)"
        )

    return "\n".join(lines)


def heldout_starts(
    heldout_set: str, first_seeds: dict[str, int], n_episodes: int, snapshot_file: str | None,
    recovery_randomization: str, recovery_max: int,
) -> tuple[str, list[tuple[int, dict[str, Any] | None]], int]:  # fmt: skip
    """The (seed, snapshot or None) starts of one held-out set, as `final_evaluation` builds them.

    Args:
        heldout_set: "collector" or "heavy" (fresh seeds) or "recovery" (held-out snapshots).
        first_seeds: Preset name to its first seed; the set's seeds are first + i.
        n_episodes: Seeds per preset.
        snapshot_file: Failure buffer pickle whose "held_out" entries are the recovery starts.
        recovery_randomization: Preset of the env that runs the recovery starts.
        recovery_max: Most held-out snapshots used (a fixed-seed sample, as in the eval).

    Returns:
        (randomization preset of the env, jobs, torch seed of the eval of this set).
    """

    if heldout_set != "recovery":
        first_seed = first_seeds[heldout_set]
        return heldout_set, [(first_seed + i, None) for i in range(n_episodes)], first_seed

    if not snapshot_file or not Path(snapshot_file).exists():
        raise FileNotFoundError(f"recovery starts need snapshot_file, missing: {snapshot_file}")

    entries = load_failure_entries(snapshot_file, "held_out")
    picks = np.random.default_rng(0).permutation(len(entries))[:recovery_max]
    jobs = [(int(entries[i]["seed"]), entries[i]["snapshot"]) for i in sorted(picks)]

    return recovery_randomization, jobs, 0


def _demo_for(
    cache: dict[int, dict[str, Any]], dataset_root: Path,
    raw_by_index: dict[int, tuple[str, dict[str, Any]]], starts: list[dict[str, Any]],
    position: int,
) -> dict[str, Any]:  # fmt: skip
    """The decoded demo of one start; keeps only the demos of the start and its two neighbours.

    Args:
        cache: Dataset episode index to decoded demo; edited in place.
        dataset_root: LeRobotDataset root.
        raw_by_index: Output of `raw_by_dataset_index`.
        starts: Train starts, each with an "index" (dataset episode).
        position: Position in `starts` of the demo to return.
    """
    keep = {starts[(position + offset) % len(starts)]["index"] for offset in (-1, 0, 1)}

    for index in list(cache):
        if index not in keep:
            del cache[index]

    index = starts[position]["index"]

    if index not in cache:
        cache[index] = load_demos_at(dataset_root, raw_by_index, [index])[0]

    return cache[index]


def run_viewer(
    checkpoint: Path, dataset_root: Path, raw_root: Path, n_demos: int, episode: int | None,
    n_action_steps: int | None, noise: str, limiter_on: bool, task_overrides: dict[str, Any],
    fps: float, max_frames: int | None = None, heldout_set: str | None = None,
    first_seeds: dict[str, int] | None = None, n_episodes: int = 100,
    snapshot_file: str | None = None, recovery_randomization: str = "heavy",
    recovery_max: int = 100,
) -> None:  # fmt: skip
    """Show the checkpoint on the dataset's training starts or on a held-out set until closed.

    Args:
        checkpoint: `pretrained_model` directory.
        dataset_root: LeRobotDataset root (task.json, cameras, train split).
        raw_root: Raw demo collection the start snapshots come from (starts=train).
        n_demos: Number of leading train episodes to load (starts=train).
        episode: Episode to open first: a dataset episode index (train) or the i-th seed or
            snapshot of the set (held-out); None starts at the first one.
        n_action_steps: Override of the executed chunk length; None keeps the trained value.
        noise: "off" runs the start with action noise zero, "demo" keeps the demo's noise (train).
        limiter_on: False runs the env with the rate limiter off (train).
        task_overrides: TaskConfig fields set on top of the dataset's task, as in the overfit
            check (train; the held-out env uses the stored task as the eval does).
        fps: Playback rate cap [steps/s]; 0 = as fast as the sim runs.
        max_frames: Stop after this many drawn frames (tests); None runs until the window closes.
        heldout_set: None shows the training starts; "collector", "heavy" or "recovery" shows
            that held-out set with the env of `mode=eval` and no demo column.
        first_seeds: Preset name to first seed of the eval sets (held-out).
        n_episodes: Seeds per preset (held-out).
        snapshot_file: Failure buffer pickle of the recovery starts (held-out).
        recovery_randomization: Preset of the recovery env (held-out).
        recovery_max: Most recovery snapshots used (held-out).
    """
    cameras, image_size = dataset_camera_spec(dataset_root)
    stored = read_task(dataset_root)
    window = EpisodeWindow(cameras, show_demo=heldout_set is None)
    window.show_message("loading ...")
    raw_by_index = {}
    demo_cache: dict[int, dict[str, Any]] = {}

    if heldout_set is None:
        print("viewer: reading the start snapshots", flush=True)
        indices = read_splits(dataset_root)["train"][:n_demos]
        raw_by_index = raw_by_dataset_index(dataset_root, raw_root)
        task = {**stored, **task_overrides}
        starts = []

        for i, index in enumerate(indices):
            mode, raw_episode = raw_by_index[index]
            seed = int(raw_episode["meta"]["seed"])
            starts.append(
                {"seed": seed, "snapshot": raw_episode["start_snapshot"], "index": index,
                 "title": f"episode {index} ({i + 1}/{len(indices)}, {mode}, seed {seed})"}
            )  # fmt: skip

        first = indices.index(episode) if episode is not None else 0
        randomization, env_task, torch_seed = ENV_RANDOMIZATION, with_limiter(task, limiter_on), 0
    else:
        task = stored
        randomization, jobs, torch_seed = heldout_starts(
            heldout_set, first_seeds or {}, n_episodes, snapshot_file, recovery_randomization,
            recovery_max,
        )  # fmt: skip
        starts = [
            {"seed": seed, "snapshot": snapshot, "index": None,
             "title": f"{heldout_set} {i}/{len(jobs)}  seed {seed}"}
            for i, (seed, snapshot) in enumerate(jobs)
        ]  # fmt: skip
        first = episode or 0
        env_task = task

    absolute = is_absolute_goal(task)
    force_noise_off = eval_overrides(task).get("action_noise_std") == 0.0 or (
        heldout_set is None and noise == "off"
    )
    print("viewer: loading the policy and the env", flush=True)
    window.show_message("loading the policy and the env ...")
    env = make_eval_env(randomization, cameras, image_size, env_task)
    policy = BatchedChunkPolicy(checkpoint, cameras, n_action_steps=n_action_steps)
    clock = pygame.time.Clock()
    position = first
    frames = 0
    quit_requested = False

    while not quit_requested:
        start = starts[position]
        demo = None

        if start["index"] is not None:
            print(f"viewer: decoding the demo frames of episode {start['index']}", flush=True)
            window.show_message(f"loading demo of episode {start['index']} ...")
            demo = _demo_for(demo_cache, dataset_root, raw_by_index, starts, position)

        if start["snapshot"] is None:
            observation, _ = env.reset(seed=start["seed"])
        else:
            snapshot = noise_free(start["snapshot"]) if force_noise_off else start["snapshot"]
            observation, _ = env.reset_to_snapshot(snapshot, fresh_budget=True)

        policy.reset_slot(0, start["seed"])
        torch.manual_seed(torch_seed)
        step, result, paused = 0, None, False
        move = 0
        restart = False

        while not quit_requested and not move and not restart:
            for command in window.pump():
                paused = not paused if command == "pause" else paused
                move = {"next": 1, "prev": -1}.get(command, move)
                restart = restart or command == "restart"
                quit_requested = quit_requested or command == "quit"

            if not paused and result is None:
                action = policy.act_batch({0: observation})[0]
                observation, result = advance_env(env, action, None, absolute)
                step += 1

            demo_images = None

            if demo is not None:
                demo_step = min(step, len(demo["action"]))
                demo_images = {
                    c: demo["images"][c][min(demo_step, len(demo["images"][c]) - 1)] for c in cameras
                }

            window.draw(
                env.render("front", FRONT_SIZE), {c: observation[c] for c in cameras}, demo_images,
                overlay_text(env, start["title"], step, policy, result, paused),
            )  # fmt: skip
            frames += 1
            quit_requested = quit_requested or (max_frames is not None and frames >= max_frames)

            if fps:
                clock.tick(fps)

        position = (position + move) % len(starts)

    window.close()
    env.close()
