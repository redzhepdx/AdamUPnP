"""Env worker processes for batched closed-loop evaluation: one env per process, driven by pipes."""

import copy
import io
import time
from dataclasses import replace
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adamu_pnp.imitation.action_space import is_absolute_goal, to_delta_action
from adamu_pnp.imitation.evaluation import success_at_tolerances
from adamu_pnp.imitation.scene import split_scene
from adamu_pnp.lazy import lazy_import
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import EVAL_OVERRIDES_KEY, task_from_stored

av = lazy_import("av")
video_utils = lazy_import("lerobot.datasets.video_utils")

RANDOMIZATION_DIR = Path(__file__).resolve().parents[3] / "configs" / "randomization"
GIB = 1024**3
WORKER_RSS_GIB = 2.2  # resident memory of one env worker
MIN_FREE_GIB = 12.0  # RAM that must stay available while the workers run
RAM_WAIT_S = 900.0  # longest wait for RAM to free up before the workers start
RAM_POLL_S = 10.0


def load_randomization(name: str) -> Randomization:
    """Randomization preset from configs/randomization/<name>.yaml.

    Args:
        name: Preset file name without extension, e.g. "collector" or "heavy".
    """
    with open(RANDOMIZATION_DIR / f"{name}.yaml") as handle:
        return Randomization(**yaml.safe_load(handle))


def available_ram_gib() -> float:
    """MemAvailable from /proc/meminfo [GiB]."""
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GIB
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def affordable_workers(wanted: int) -> int:
    """Largest worker count <= `wanted` that keeps MIN_FREE_GIB of RAM free (at least 1).

    Waits up to RAM_WAIT_S for one worker to fit; after that it returns 1.

    Args:
        wanted: Requested number of env workers.
    """
    deadline = time.monotonic() + RAM_WAIT_S

    # Not even one worker fits: wait for other jobs to free RAM instead of starting into the OOM killer.
    while available_ram_gib() - MIN_FREE_GIB < WORKER_RSS_GIB and time.monotonic() < deadline:
        time.sleep(RAM_POLL_S)

    spare = available_ram_gib() - MIN_FREE_GIB
    return int(max(1, min(wanted, spare // WORKER_RSS_GIB)))


# eval_overrides keys that set the TaskConfig failure rules, with the type each value takes.
FAILURE_RULE_OVERRIDES = {
    "fail_on_empty_grasp": bool,
    "empty_grasp_jaw_closed": float,
    "empty_grasp_grace_steps": int,
    "fail_on_wrong_drop": bool,
    "wrong_drop_rest_tol": float,
}


def eval_overrides(task: dict[str, Any] | None) -> dict[str, float]:
    """The eval-env settings a dataset's task.json asks for (empty for older datasets).

    Args:
        task: Stored task.json contents; `eval_overrides` may hold `action_rate_limit` and
            `action_noise_std`.
    """
    return dict((task or {}).get(EVAL_OVERRIDES_KEY, {}))


def noise_free(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Copy of a start snapshot whose action noise is off (policy actions run as commanded).

    Args:
        snapshot: Start snapshot of a demo or a failure state.
    """
    copied = copy.deepcopy(snapshot)
    copied["episode_params"]["action_noise_std"] = 0.0
    return copied


def make_eval_env(
    randomization: str, cameras: list[str], image_size: int, task: dict[str, Any] | None = None
) -> AdamUPickPlaceEnv:
    """The one place an eval env is built, so every eval path sees the same task and scene.

    Args:
        randomization: Preset name in configs/randomization.
        cameras: Cameras rendered into the observation.
        image_size: Square camera side [px].
        task: TaskConfig fields the demos were collected with (`imitation.dataset.read_task`), so the
            eval env has the same rate limiter and scripted retreat as the data. None or empty
            gives the legacy (limiter and retreat off) task. A `scene` entry (`imitation.scene`) is
            ignored here: it is read by the worker. Its `eval_overrides` entry wins
            over the stored limiter and over the preset's action noise: labels that are the
            executed action must run with `action_rate_limit` 0 and `action_noise_std` 0. A
            nonzero `deterministic_render` there turns off the render multisampling, so that two
            runs of one policy see bit-identical frames (see `AdamUPickPlaceEnv`). It may also
            switch the opt-in failure rules (`FAILURE_RULE_OVERRIDES`, see `TaskConfig`).
    """
    fields, _ = split_scene(task)
    task_config = task_from_stored(fields)
    scene = load_randomization(randomization)
    overrides = eval_overrides(fields)

    if "action_rate_limit" in overrides:
        task_config = replace(task_config, action_rate_limit=float(overrides["action_rate_limit"]))

    for key, cast in FAILURE_RULE_OVERRIDES.items():
        if key in overrides:
            task_config = replace(task_config, **{key: cast(overrides[key])})

    if "action_noise_std" in overrides:
        scene = replace(scene, action_noise_std=float(overrides["action_noise_std"]))

    return AdamUPickPlaceEnv(
        task_config, scene, cameras=cameras, image_size=image_size,
        deterministic_render=bool(overrides.get("deterministic_render", 0.0)),
    )  # fmt: skip


def codec_roundtrip(observation: dict[str, Any], cameras: list[str]) -> dict[str, Any]:
    """Copy of an observation whose camera frames went through the dataset's video codec.

    LeRobot datasets store frames as lossy video (the default RGB encoder: AV1, CRF 30), so a
    policy trains on decoded frames while the sim renders raw ones. Encoding each frame as a
    one-frame video with the same encoder settings brings the eval input closer to the training
    input. It is an approximation: the dataset codes frames in pairs (GOP 2), so a frame inside a
    pair has inter-frame artefacts that a one-frame video does not have.

    Args:
        observation: Env observation: "state" and one (H, W, 3) uint8 array per camera.
        cameras: Camera names to convert.
    """
    config = video_utils.rgb_encoder_defaults()
    result = dict(observation)

    for camera in cameras:
        frame = observation[camera]
        buffer = io.BytesIO()
        container = av.open(buffer, "w", format="mp4")
        stream = container.add_stream(
            config.vcodec, 20, options=config.get_codec_options(None, as_strings=True)
        )
        stream.width, stream.height, stream.pix_fmt = frame.shape[1], frame.shape[0], config.pix_fmt

        for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

        container.close()
        buffer.seek(0)
        result[camera] = next(av.open(buffer).decode(video=0)).to_ndarray(format="rgb24")

    return result


def rename_cameras(observation: dict[str, Any], camera_map: dict[str, str] | None) -> dict[str, Any]:
    """Copy of an observation whose camera entries carry the dataset's image keys.

    Args:
        observation: Env observation: "state" and one (H, W, 3) uint8 array per env camera.
        camera_map: Env camera name to dataset image key (front -> image); None keeps the names.
    """

    if not camera_map:
        return observation

    renamed = dict(observation)

    for camera, key in camera_map.items():
        renamed[key] = renamed.pop(camera)

    return renamed


def advance_env(
    env: AdamUPickPlaceEnv, action: np.ndarray, frames: list[np.ndarray] | None,
    absolute_goal: bool = False, codec: bool = False, camera_map: dict[str, str] | None = None,
) -> tuple:  # fmt: skip
    """One env step plus end-of-episode bookkeeping.

    Args:
        env: Env with a running episode.
        action: (4,) action to execute.
        frames: When not None, the frame list the next observation is appended to for the video.
        absolute_goal: `action[:3]` is a world hand goal; it is turned into the env's delta action
            from the hand position measured now, once per executed step (so every action of a
            chunk is re-anchored to the hand, not to where it was when the chunk was predicted).
        codec: Send the next observation through `codec_roundtrip`.
        camera_map: Env camera name to dataset image key; the returned observation and the video
            frames use the keys.

    Returns:
        (observation, result); `result` is None while the episode runs, else the episode metrics
        with "success_at_mm", the "termination_cause" when a failure rule is on, and, if recorded, "frames" (T, H, W * n_cameras, 3).
    """

    if absolute_goal:
        action = to_delta_action(action, env.ee_pos(), env.task.max_delta)

    observation, _, terminated, truncated, info = env.step(action)

    observation = rename_cameras(observation, camera_map)
    names = list(camera_map.values()) if camera_map else env.cameras

    if codec:
        observation = codec_roundtrip(observation, names)

    if frames is not None:
        frames.append(np.concatenate([observation[c] for c in names], axis=1))

    if not (terminated or truncated):
        return observation, None

    result = dict(info["episode_metrics"])
    result["success_at_mm"] = success_at_tolerances(env, info)

    if "termination_cause" in info:
        result["termination_cause"] = info["termination_cause"]

    result["frames"] = np.stack(frames) if frames else None
    return observation, result


def reset_episode(
    env: AdamUPickPlaceEnv, seed: int, snapshot: dict[str, Any] | None,
    camera_map: dict[str, str] | None, keys: list[str], force_noise_off: bool, codec: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Start one episode and return its first observation, under the dataset's image keys.

    Args:
        env: Env built by `make_eval_env`.
        seed: Scene seed (`env.reset(seed=...)`); ignored when `snapshot` is given.
        snapshot: Start snapshot to restore, or None for a fresh start of `seed`.
        camera_map: Env camera name to dataset image key; None keeps the names.
        keys: Image keys the observation carries (used by the codec round trip).
        force_noise_off: Zero the snapshot's action noise (the task's eval override asks for it).
        codec: Send the observation through `codec_roundtrip`.
    """

    if snapshot is None:
        observation, _ = env.reset(seed=seed)
    else:
        snapshot = noise_free(snapshot) if force_noise_off else snapshot
        observation, _ = env.reset_to_snapshot(snapshot, fresh_budget=True)

    observation = rename_cameras(observation, camera_map)

    return codec_roundtrip(observation, keys) if codec else observation


def _worker_loop(
    conn: Connection,
    randomization: str,
    cameras: list[str],
    image_size: int,
    task: dict[str, Any] | None,
    codec: bool = False,
) -> None:
    """Serve reset / step commands until "close".

    Args:
        conn: Pipe end to the parent.
        randomization: Preset name for the env.
        cameras: Observation image keys; the env cameras when `task` has no camera mapping.
        image_size: Square camera side [px].
        task: Stored task.json contents, see `make_eval_env`; its `action_space` picks the
            action conversion. A `scene` entry (`imitation.scene`) maps env cameras to the image keys.
        codec: Send every observation through `codec_roundtrip`.
    """
    fields, scene = split_scene(task)
    camera_map = scene.get("camera_to_dataset_key")
    keys = list(camera_map.values()) if camera_map else cameras
    env = make_eval_env(
        randomization, list(camera_map) if camera_map else cameras, image_size, fields
    )
    absolute_goal = is_absolute_goal(fields)
    force_noise_off = eval_overrides(fields).get("action_noise_std") == 0.0
    frames: list[np.ndarray] | None = None

    while True:
        command = conn.recv()

        if command[0] == "close":
            env.close()
            conn.close()
            return

        if command[0] == "reset":
            _, seed, snapshot, record = command

            observation = reset_episode(
                env, seed, snapshot, camera_map, keys, force_noise_off, codec
            )

            frames = [np.concatenate([observation[c] for c in keys], axis=1)] if record else None
            conn.send(observation)
        else:
            conn.send(advance_env(env, command[1], frames, absolute_goal, codec, camera_map))


class EnvWorkers:
    """A fixed set of env worker processes (spawned, so each opens its own EGL context).

    A subclass replaces `worker_loop` to serve other commands over the same pipes.
    """

    worker_loop = staticmethod(_worker_loop)

    def __init__(
        self,
        n_workers: int,
        randomization: str,
        cameras: list[str],
        image_size: int,
        task: dict[str, Any] | None = None,
        codec: bool = False,
    ) -> None:
        """Start the workers.

        Args:
            n_workers: Number of processes (one env each).
            randomization: Preset name in configs/randomization.
            cameras: Cameras rendered into the observation.
            image_size: Square camera side [px].
            task: Stored TaskConfig fields, see `make_eval_env`.
            codec: Send every observation through `codec_roundtrip` (see there).
        """
        context = get_context("spawn")
        self.connections: list[Connection] = []
        self.processes: list[BaseProcess] = []

        for _ in range(n_workers):
            parent, child = context.Pipe()
            process = context.Process(
                target=self.worker_loop,
                args=(child, randomization, cameras, image_size, task, codec),
                daemon=True,
            )
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def __len__(self) -> int:
        """Number of workers."""
        return len(self.connections)

    def reset(self, jobs: dict[int, tuple]) -> dict[int, Any]:
        """Start an episode on several workers at once.

        Args:
            jobs: Worker index to (seed, snapshot or None, record_video).

        Returns:
            Worker index to first observation.
        """

        for index, (seed, snapshot, record) in jobs.items():
            self.connections[index].send(("reset", seed, snapshot, record))

        return {index: self.connections[index].recv() for index in jobs}

    def step(self, actions: dict[int, np.ndarray]) -> dict[int, tuple]:
        """Step several workers at once (all commands go out before any reply is read).

        Args:
            actions: Worker index to (4,) action.

        Returns:
            Worker index to (observation, result-or-None), see `advance_env`.
        """

        for index, action in actions.items():
            self.connections[index].send(("step", action))

        return {index: self.connections[index].recv() for index in actions}

    def close(self) -> None:
        """Stop every worker."""

        for connection in self.connections:
            try:
                connection.send(("close",))
            except BrokenPipeError:  # the worker already died; its own error is the one to read
                pass

        for process in self.processes:
            process.join(timeout=30)

            if process.is_alive():
                process.terminate()

        self.connections, self.processes = [], []
