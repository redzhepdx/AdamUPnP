"""Live play of an IL checkpoint: one episode at a time in this process, in a window or headless.

A `LiveSession` runs the exact observation and action path of the batched sim eval
(`sim_eval.BatchedChunkPolicy` for the policy, `sim_workers.reset_episode` and `advance_env` for the
env: camera key mapping, 11-d state, absolute goal to delta per executed step, `eval_overrides`,
policy reset per episode). The window (`run_live_window`) only draws that session and reads keys.
"""

import json
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pygame
import torch

from adamu_pnp.imitation.action_space import is_absolute_goal
from adamu_pnp.imitation.scene import read_eval_task, split_scene
from adamu_pnp.imitation.sim_eval import BatchedChunkPolicy, dataset_camera_spec, episode_rows
from adamu_pnp.imitation.sim_workers import (
    advance_env,
    eval_overrides,
    make_eval_env,
    reset_episode,
)
from adamu_pnp.imitation.viewer import FRONT_SIZE, EpisodeWindow
from adamu_pnp.lazy import lazy_import
from adamu_pnp.sim.env import AdamUPickPlaceEnv

ddim_module = lazy_import("diffusers.schedulers.scheduling_ddim")

KEYS = {
    pygame.K_s: "scene", pygame.K_f: "fast", pygame.K_x: "random",
    pygame.K_UP: "seed_up", pygame.K_DOWN: "seed_down",
}  # fmt: skip
HELP = "Space pause | N/Right next seed | P/Left prev | R restart | X random seed | S scene | F fast | Esc quit"
FPS = 20.0  # real-time rate of the env control loop [steps/s]
SAMPLER_LABEL = "SAMPLER {name}: NOT THE EVALUATED POLICY"


class LiveScene:
    """One scene of the live play: its env and the action conversion its task asks for."""

    def __init__(self, scene_dir: Path, cameras: list[str], image_size: int) -> None:
        """Build the env like a sim-eval worker does.

        Args:
            scene_dir: Directory with task.json and scene.json (a dataset or `<dataset>/scenes/<x>`).
            cameras: Dataset image keys the policy was trained on.
            image_size: Square camera side [px].
        """
        task = read_eval_task(scene_dir)
        fields, scene = split_scene(task)
        self.camera_map = scene.get("camera_to_dataset_key")
        self.keys = list(self.camera_map.values()) if self.camera_map else cameras
        self.env: AdamUPickPlaceEnv = make_eval_env(
            scene["randomization"],
            list(self.camera_map) if self.camera_map else cameras, image_size, fields,
        )  # fmt: skip
        self.absolute_goal = is_absolute_goal(fields)
        self.force_noise_off = eval_overrides(fields).get("action_noise_std") == 0.0


class LiveSession:
    """A policy plus named scenes; runs one episode, one env step per `step` call."""

    def __init__(
        self, checkpoint: Path, dataset_root: Path, scenes: dict[str, Path],
        n_action_steps: int | None = None, fast_sampler: str | None = None,
        p_nut_on_side: float | None = None, success_any_resting_pose: bool | None = None,
    ) -> None:  # fmt: skip
        """Load the policy; scenes are built on first use.

        Args:
            checkpoint: `<run>/checkpoints/<step>/pretrained_model` directory.
            dataset_root: Dataset the policy was trained on (cameras and image size).
            scenes: Scene name to its directory (task.json + scene.json).
            n_action_steps: Override of the executed chunk length; None keeps the trained value.
            fast_sampler: None keeps the trained sampler. "ddim<N>" (diffusion only) swaps the
                DDPM sampler for DDIM with N inference steps; this is not the evaluated policy.
            p_nut_on_side: Probability in [0, 1] that a start has the nut standing on a side
                face; it replaces the scene preset's value. None keeps the preset's value.
            success_any_resting_pose: True grades a placed nut in any resting pose (standing on a
                side face too) as success; it replaces the scene task's value. None keeps the task's.
        """
        self.p_nut_on_side = p_nut_on_side
        self.success_any_resting_pose = success_any_resting_pose
        self.cameras, self.image_size = dataset_camera_spec(dataset_root)
        self.scene_dirs = dict(scenes)
        self.loaded: dict[str, LiveScene] = {}
        self.policy = BatchedChunkPolicy(checkpoint, self.cameras, n_action_steps=n_action_steps)
        self.fast_sampler = fast_sampler

        if fast_sampler:
            use_ddim_sampler(self.policy, fast_sampler)

        self.scene_name = next(iter(scenes))
        self.seed = 0
        self.observation: dict[str, Any] = {}
        self.step_count = 0
        self.result: dict[str, Any] | None = None

    def build_scene(self, name: str) -> LiveScene:
        """A new env of a scene, not registered in `loaded` (the caller owns and closes it).

        Args:
            name: A key of the `scenes` given at construction.
        """
        scene = LiveScene(self.scene_dirs[name], self.cameras, self.image_size)

        if self.p_nut_on_side is not None:
            scene.env.randomization = replace(
                scene.env.randomization, p_nut_on_side=float(self.p_nut_on_side)
            )

        if self.success_any_resting_pose is not None:
            scene.env.task = replace(
                scene.env.task, success_any_resting_pose=bool(self.success_any_resting_pose)
            )

        return scene

    @property
    def scene(self) -> LiveScene:
        """The scene of the current episode."""

        if self.scene_name not in self.loaded:
            self.loaded[self.scene_name] = self.build_scene(self.scene_name)

        return self.loaded[self.scene_name]

    def start(self, scene_name: str, seed: int) -> None:
        """Reset the env to `seed` of a scene and the policy to a fresh episode.

        Args:
            scene_name: A key of the `scenes` given at construction.
            seed: Scene seed; the eval's episode with this seed starts the same way.
        """
        self.scene_name, self.seed = scene_name, int(seed)
        scene = self.scene
        self.observation = reset_episode(
            scene.env, self.seed, None, scene.camera_map, scene.keys, scene.force_noise_off
        )
        self.policy.reset_slot(0, self.seed)
        self.step_count, self.result = 0, None

    def step(self) -> dict[str, Any] | None:
        """Query the policy if its chunk ran dry, run one env step.

        Returns:
            None while the episode runs, else its metrics (with "success_at_mm"); the last result
            stays in `self.result`.
        """

        if self.result is not None:
            return self.result

        scene = self.scene
        action = self.policy.act_batch({0: self.observation})[0]
        self.observation, self.result = advance_env(
            scene.env, action, None, scene.absolute_goal, False, scene.camera_map
        )
        self.step_count += 1
        return self.result

    def run_episode(self, scene_name: str, seed: int) -> dict[str, Any]:
        """Run one whole episode without a window.

        Args:
            scene_name: A key of the `scenes` given at construction.
            seed: Scene seed.
        """
        self.start(scene_name, seed)

        while self.step() is None:
            pass

        result = dict(self.result)
        result["seed"] = self.seed
        return result

    def close(self) -> None:
        """Release the envs."""

        for scene in self.loaded.values():
            scene.env.close()

        self.loaded.clear()


def compare_with_eval(
    rows: list[dict[str, Any]], eval_file: Path, tolerance_mm: float = 0.01
) -> list[str]:
    """Differences between live episodes and the rows a sim eval stored for the same seeds.

    Args:
        rows: `episode_rows` of the live episodes.
        eval_file: `step_<n>_episodes.json` of the sim eval.
        tolerance_mm: Largest accepted xy error difference [mm].

    Returns:
        One line per mismatching episode; empty when all match.
    """
    with open(eval_file) as handle:
        stored = {row["seed"]: row for row in json.load(handle)}
    problems = []

    for row in rows:
        other = stored[row["seed"]]
        flags = [
            k for k in ("success_5mm", "success_15mm", "placed", "grasped") if row[k] != other[k]
        ]
        error = abs(row["xy_err_mm"] - other["xy_err_mm"])

        if flags or error > tolerance_mm or row["episode_len"] != other["episode_len"]:
            problems.append(
                f"seed {row['seed']}: flags {flags}, xy_err live {row['xy_err_mm']:.3f} vs "
                f"eval {other['xy_err_mm']:.3f} mm, len {row['episode_len']} vs {other['episode_len']}"
            )

    return problems


def run_headless(
    session: LiveSession, scene_name: str, first_seed: int, n_episodes: int, eval_file: Path | None,
    buffered: bool = False, rows_file: Path | None = None,
) -> list[str]:  # fmt: skip
    """Run seeds first_seed ... + n - 1 through the live path and compare with a stored sim eval.

    Args:
        session: Loaded session.
        scene_name: Scene to play.
        first_seed: First scene seed.
        n_episodes: Episodes to run.
        eval_file: Stored `step_<n>_episodes.json` to compare with; None skips the comparison.
        buffered: True runs the episodes through the producer thread of the window instead of
            the calling thread; the session is closed at the end.
        rows_file: Where to write the per-episode rows as json; None writes nothing.

    Returns:
        Mismatch lines (empty when all episodes match or no file was given).
    """
    torch.manual_seed(first_seed)
    producer = FrameProducer(session, 1) if buffered else None
    episodes = []

    for seed in range(first_seed, first_seed + n_episodes):
        start = time.perf_counter()

        if producer:
            episodes.append(play_buffered_episode(producer, scene_name, seed))
        else:
            episodes.append(session.run_episode(scene_name, seed))

        row = episode_rows(episodes[-1:])[0]
        print(
            f"seed {seed}: 5mm {row['success_5mm']} 15mm {row['success_15mm']} placed {row['placed']} "
            f"xy {row['xy_err_mm']:.4f} mm len {row['episode_len']} ({time.perf_counter() - start:.1f} s)",
            flush=True,
        )  # fmt: skip

    if producer:
        producer.stop()
        print(f"producer: {producer.steps} steps, {producer.throughput():.1f} steps/s", flush=True)

    rows = episode_rows(episodes)

    if rows_file:
        rows_file.write_text(json.dumps(rows, indent=1, default=float))

    return compare_with_eval(rows, eval_file) if eval_file else []


def use_ddim_sampler(policy: BatchedChunkPolicy, name: str) -> None:
    """Swap a diffusion policy's DDPM sampler for DDIM with fewer inference steps.

    Args:
        policy: Loaded diffusion policy; changed in place.
        name: "ddim<N>", N the number of denoising passes per chunk.
    """
    match = re.fullmatch(r"ddim(\d+)", name)

    if match is None or policy.policy.config.type != "diffusion":
        raise ValueError(f"fast_sampler={name!r} needs 'ddim<N>' and a diffusion policy")

    model = policy.policy.diffusion
    model.noise_scheduler = ddim_module.DDIMScheduler.from_config(model.noise_scheduler.config)
    model.num_inference_steps = int(match.group(1))


@dataclass
class Frame:
    """What the window needs to draw one env step."""

    front: Any  # (480, 640, 3) uint8 third-person render
    policy_images: dict[str, Any]  # camera name to (H, W, 3) uint8 policy input
    info: dict[str, Any]  # overlay numbers of this step


class FrameProducer:
    """Runs the session in one thread, ahead of the display, into a bounded frame buffer.

    The thread owns every CUDA call and every MuJoCo render context: envs are built, rendered and
    closed in it. The consumer only reads frames, so a slow policy query delays the buffer fill
    and not the window. The producer blocks while the buffer is full.
    """

    def __init__(self, session: LiveSession, capacity: int) -> None:
        """Start the thread; it idles until `start` is called.

        Args:
            session: Loaded session; the thread is its only user from now on.
            capacity: Frames the buffer holds [frames].
        """
        self.session, self.capacity = session, int(capacity)
        self.frames: deque[Frame] = deque()
        self.condition = threading.Condition()
        self.request: tuple[str, int] | None = None
        self.generation = 0
        self.running = False
        self.stopping = False
        self.error: BaseException | None = None
        self.steps = 0
        self.busy_seconds = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def start(self, scene_name: str, seed: int) -> None:
        """Drop buffered frames and play a new episode.

        Args:
            scene_name: A key of the session's scenes.
            seed: Scene seed.
        """

        with self.condition:
            self.generation += 1
            self.frames.clear()
            self.request = (scene_name, int(seed))
            self.running = True
            self.condition.notify_all()

    def fill(self) -> int:
        """Frames in the buffer now."""

        with self.condition:
            return len(self.frames)

    def is_running(self) -> bool:
        """Whether more frames of the current episode are still to come."""

        with self.condition:
            return self.running

    def take(self, timeout: float = 0.0) -> Frame | None:
        """Oldest buffered frame.

        Args:
            timeout: Seconds to wait for a frame when the buffer is empty [s].

        Returns:
            The frame, or None when none came in time.
        """

        with self.condition:
            self.condition.wait_for(lambda: self.frames or self.error, timeout)
            self._raise_error()
            frame = self.frames.popleft() if self.frames else None
            self.condition.notify_all()
            return frame

    def stop(self) -> None:
        """Stop the thread; it closes the session's envs on the way out."""

        with self.condition:
            self.stopping = True
            self.condition.notify_all()

        self.thread.join()
        self._raise_error()

    def throughput(self) -> float:
        """Env steps per second of producer work (policy, sim, render), waits excluded [steps/s]."""
        return self.steps / self.busy_seconds if self.busy_seconds else 0.0

    def _raise_error(self) -> None:
        """Re-raise a producer failure in the calling thread."""

        if self.error is not None:
            raise RuntimeError("frame producer failed") from self.error

    def _frame(self) -> Frame:
        """Snapshot of the session after the last env step."""
        session = self.session
        env = session.scene.env
        metrics = env._metrics
        info = {
            "scene": session.scene_name, "seed": session.seed, "step": session.step_count,
            "max_steps": env.task.max_steps, "xy_mm": 1000.0 * env.xy_err(),
            "tilt": env.tilt_deg(), "grasped": metrics["grasped"], "carried": metrics["carried"],
            "placed": env.is_placed_now(), "result": session.result,
        }  # fmt: skip
        images = {c: session.observation[c].copy() for c in session.cameras}
        return Frame(env.render("front", FRONT_SIZE), images, info)

    def _push(self, frame: Frame, generation: int) -> None:
        """Buffer a frame unless a newer request made it stale.

        Args:
            frame: Snapshot to buffer.
            generation: Request generation the frame was made under.
        """

        with self.condition:
            if generation == self.generation:
                self.frames.append(frame)
                self.running = self.session.result is None

            self.condition.notify_all()

    def _run(self) -> None:
        """Thread body: serve restart requests, else step while the buffer has room."""

        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda: (
                            self.stopping
                            or self.request is not None
                            or (self.running and len(self.frames) < self.capacity)
                        )
                    )

                    if self.stopping:
                        break

                    request, self.request = self.request, None
                    generation = self.generation

                start = time.perf_counter()

                if request:
                    self.session.start(*request)
                else:
                    self.session.step()
                    self.steps += 1

                self._push(self._frame(), generation)
                self.busy_seconds += time.perf_counter() - start
        except BaseException as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            self.session.close()


def play_buffered_episode(producer: FrameProducer, scene_name: str, seed: int) -> dict[str, Any]:
    """Run one episode through the producer thread and read its frames to the end.

    Args:
        producer: Idle producer.
        scene_name: A key of the session's scenes.
        seed: Scene seed.

    Returns:
        The episode's metrics plus its seed, as `LiveSession.run_episode` returns.
    """
    producer.start(scene_name, seed)
    frame = producer.take(timeout=600.0)

    while frame is None or frame.info["result"] is None:
        frame = producer.take(timeout=600.0) or frame

    result = dict(frame.info["result"])
    result["seed"] = int(seed)
    return result


def overlay_lines(
    frame: Frame, n_action_steps: int, paused: bool, fast: bool, fill: int, capacity: int,
    playing: bool, sampler: str | None,
) -> str:  # fmt: skip
    """Status text of one frame.

    Args:
        frame: Frame on screen.
        n_action_steps: Executed chunk length of the policy.
        paused: Whether playback is paused.
        fast: Whether playback runs without the real-time cap.
        fill: Frames in the buffer now.
        capacity: Buffer size [frames].
        playing: False while the display waits for the buffer to refill.
        sampler: `fast_sampler` name, or None for the trained sampler.
    """
    info = frame.info
    state = "PAUSED" if paused else ("" if playing else "BUFFERING")
    lines = [
        f"scene {info['scene']}  seed {info['seed']}  {state}  {'FAST' if fast else 'real time'}",
        f"step {info['step']}/{info['max_steps']}   n_action_steps {n_action_steps}"
        f"   buffer {fill}/{capacity} ({fill / FPS:.1f} s)",
        f"xy err {info['xy_mm']:.1f} mm   tilt {info['tilt']:.1f} deg",
        f"grasped {info['grasped']}  carried {info['carried']}  placed {info['placed']}",
    ]  # fmt: skip
    result = info["result"]

    if sampler:
        lines.insert(0, SAMPLER_LABEL.format(name=sampler))

    if result is not None:
        lines.append(
            f"DONE success_5mm {result['success_at_mm'][5]}  success_15mm {result['success_at_mm'][15]}"
            f"  final xy {result['xy_err_mm']:.1f} mm"
        )

    lines.append(HELP)
    return "\n".join(lines)


def run_live_window(
    session: LiveSession, scene_name: str, seed: int, fast: bool, max_frames: int | None = None,
    buffer_s: float = 3.0, prebuffer_s: float = 1.0,
) -> dict[str, float]:  # fmt: skip
    """Play episodes in a pygame window until it is closed.

    The producer thread simulates ahead; this loop only draws, at `FPS` (or uncapped when fast).

    Args:
        session: Loaded session.
        scene_name: Scene of the first episode.
        seed: Seed of the first episode.
        fast: Start without the real-time cap.
        max_frames: Stop after this many drawn frames (smoke test); None runs until closed.
        buffer_s: Simulation lead the buffer may build [s of play].
        prebuffer_s: Lead the buffer must reach before playback starts or resumes after running dry [s].

    Returns:
        Stats of the run: producer steps, steps per second, drawn frames, longest interval between
        two drawn frames [s], and how often the buffer ran dry.
    """
    window = EpisodeWindow(session.cameras, show_demo=False)
    scene_names = list(session.scene_dirs)
    capacity = max(1, round(buffer_s * FPS))
    prebuffer = min(capacity, max(1, round(prebuffer_s * FPS)))
    producer = FrameProducer(session, capacity)
    clock = pygame.time.Clock()
    paused, frames, quit_requested, playing = False, 0, False, False
    frame, target, dry_count = None, (scene_name, int(seed)), 0
    max_interval, last_draw = 0.0, None
    window.show_message("loading ...")
    producer.start(*target)

    while not quit_requested:
        restart = None

        for command in window.pump(KEYS):
            step = {"next": 1, "prev": -1, "seed_up": 100, "seed_down": -100}.get(command)

            if step:
                restart = (target[0], target[1] + step)
            elif command == "restart":
                restart = target
            elif command == "random":
                restart = (target[0], random.randrange(1_000_000, 9_000_000))
            elif command == "scene":
                following = scene_names[(scene_names.index(target[0]) + 1) % len(scene_names)]
                restart = (following, target[1])
            elif command == "pause":
                paused = not paused
            elif command == "fast":
                fast = not fast
            elif command == "quit":
                quit_requested = True

        if restart:
            target, frame, playing = restart, None, False
            window.show_message(f"loading {restart[0]} seed {restart[1]} ...")
            producer.start(*restart)

        fill = producer.fill()

        if (
            not paused
            and not playing
            and (fill >= prebuffer or (fill and not producer.is_running()))
        ):
            playing = True

        if not paused and playing:
            following = producer.take()

            if following is not None:
                frame = following
            elif producer.is_running():
                playing, dry_count = False, dry_count + 1

        if frame is not None:
            fill = producer.fill()
            window.draw(
                frame.front, frame.policy_images, None,
                overlay_lines(frame, session.policy.n_action_steps, paused, fast, fill, capacity,
                              playing, session.fast_sampler),
            )  # fmt: skip
            now = time.perf_counter()
            max_interval = max(max_interval, now - last_draw) if last_draw else max_interval
            last_draw = now
            frames += 1

        quit_requested = quit_requested or (max_frames is not None and frames >= max_frames)
        clock.tick(0 if fast and playing else FPS)

    producer.stop()
    window.close()
    return {
        "steps": producer.steps, "steps_per_s": producer.throughput(), "frames": frames,
        "max_frame_interval_s": max_interval, "buffer_ran_dry": dry_count,
    }  # fmt: skip
