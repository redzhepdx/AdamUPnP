"""One env step as a self-contained record, and a producer thread that plays the policy ahead.

`execute_step` is the single code path for a step of the review (policy or human): it steps the env
and returns a `StepRecord` with everything the review keeps and shows. The review loop commits a
record to its recording only when the record is displayed. `PolicyProducer` runs the policy and its
own env copy in a thread, ahead of the display, into a bounded buffer. A slow chunk replan then delays
the buffer fill and not the window; the policy's decisions do not change.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from adamu_pnp.imitation.action_space import to_delta_action
from adamu_pnp.imitation.evaluation import success_at_tolerances
from adamu_pnp.imitation.live_play import LiveScene, LiveSession
from adamu_pnp.imitation.sim_workers import rename_cameras, reset_episode


@dataclass
class StepRecord:
    """Everything one executed env step produced."""

    state_before: np.ndarray  # (31,) observation the actor saw
    command: np.ndarray  # (4,) what the actor commanded
    actor: str  # "policy" or "human"
    observation: dict[str, Any]  # observation after the step, under the dataset's image keys
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]  # env step info
    goal: np.ndarray  # (3,) hand goal that was executed [m]
    snapshot: dict[str, Any]  # `env.get_snapshot()` after the step: restores the env exactly
    next_state: np.ndarray  # (31,) RL observation after the step
    result: dict[str, Any] | None  # episode metrics when the env ended the episode


def execute_step(
    scene: LiveScene, observation: dict[str, Any], command: np.ndarray, actor: str
) -> StepRecord:
    """Run one env step and collect its record.

    Args:
        scene: `LiveScene` (env, camera_map, absolute_goal) the step runs in.
        observation: Observation before the step ("state" and the camera images).
        command: (4,) the actor's output; a world hand goal for a policy of an absolute-goal scene,
            else a delta action.
        actor: "policy" (its command is converted to a delta action when the scene is absolute)
            or "human".
    """
    env = scene.env
    ee = env.ee_pos()
    absolute = actor == "policy" and scene.absolute_goal
    env_action = to_delta_action(command, ee, env.task.max_delta) if absolute else command
    next_observation, reward, terminated, truncated, info = env.step(env_action)
    goal = ee + info["executed_action"][:3] * env.task.max_delta
    result = None

    if terminated or truncated:
        result = {**info["episode_metrics"], "success_at_mm": success_at_tolerances(env, info)}

    return StepRecord(
        np.asarray(observation["state"], np.float32), np.asarray(command, np.float32), actor,
        rename_cameras(next_observation, scene.camera_map), float(reward), bool(terminated),
        bool(truncated), info, np.clip(goal, env.task.ee_low, env.task.ee_high),
        env.get_snapshot(), np.asarray(next_observation["state"], np.float32), result,
    )  # fmt: skip


class PolicyProducer:
    """Plays the policy on a private env copy in one thread, ahead of the display.

    The thread owns the env copy and every render context of it (built, rendered and closed in it).
    It blocks while the buffer holds `capacity` records, so a paused display freezes the policy too.
    The policy object is shared with the caller: the caller may use it (reset it) only while the
    producer is halted.
    """

    def __init__(self, session: LiveSession, capacity: int) -> None:
        """Start the thread; it idles until `start_seed` or `start_snapshot` is called.

        Args:
            session: Review session (`LiveSession`): its `policy` acts, its `build_scene(name)`
                makes the thread's env copy.
            capacity: Records the buffer holds [steps].
        """
        self.session, self.capacity = session, int(capacity)
        self.records: deque[StepRecord] = deque()
        self.condition = threading.Condition()
        self.request: tuple[str, str, Any] | None = None
        self.generation = 0
        self.running = False
        self.busy = False
        self.stopping = False
        self.error: BaseException | None = None
        self.steps = 0
        self.busy_seconds = 0.0
        self.scenes: dict[str, Any] = {}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def start_seed(self, scene_name: str, seed: int) -> None:
        """Drop buffered records and play a fresh episode of `seed` (the policy is already reset).

        Args:
            scene_name: Scene to play.
            seed: Scene seed.
        """
        self._post(("seed", scene_name, int(seed)))

    def start_snapshot(self, scene_name: str, snapshot: dict[str, Any]) -> None:
        """Drop buffered records and play on from an env snapshot (the policy is already reset).

        Args:
            scene_name: Scene to play.
            snapshot: `env.get_snapshot()` of the state to continue from.
        """
        self._post(("snapshot", scene_name, snapshot))

    def halt(self) -> None:
        """Stop producing, drop every buffered record and wait until the thread is idle."""

        with self.condition:
            self.generation += 1
            self.request = None
            self.running = False
            self.records.clear()
            self.condition.wait_for(lambda: not self.busy or self.error is not None)
            self._raise_error()

    def fill(self) -> int:
        """Records in the buffer now."""

        with self.condition:
            return len(self.records)

    def peek(self) -> StepRecord | None:
        """The oldest buffered record, left in the buffer."""

        with self.condition:
            return self.records[0] if self.records else None

    def is_running(self) -> bool:
        """Whether more records of the current episode are still to come."""

        with self.condition:
            return self.running or self.request is not None

    def take(self, timeout: float = 0.0) -> StepRecord | None:
        """Oldest buffered record.

        Args:
            timeout: Seconds to wait when the buffer is empty [s].

        Returns:
            The record, or None when none came in time.
        """

        with self.condition:
            self.condition.wait_for(lambda: self.records or self.error, timeout)
            self._raise_error()
            record = self.records.popleft() if self.records else None
            self.condition.notify_all()
            return record

    def throughput(self) -> float:
        """Env steps per second of producer work (policy, sim, render), waits excluded [steps/s]."""
        return self.steps / self.busy_seconds if self.busy_seconds else 0.0

    def stop(self) -> None:
        """Stop the thread; it closes its env copies on the way out."""

        with self.condition:
            self.stopping = True
            self.condition.notify_all()

        self.thread.join()
        self._raise_error()

    def _post(self, request: tuple[str, str, Any]) -> None:
        """Queue a restart request, dropping the buffer.

        Args:
            request: (kind, scene name, seed or snapshot).
        """

        with self.condition:
            self.generation += 1
            self.records.clear()
            self.request = request
            self.running = True
            self.condition.notify_all()

    def _raise_error(self) -> None:
        """Re-raise a producer failure in the calling thread."""

        if self.error is not None:
            raise RuntimeError("policy producer failed") from self.error

    def _restart(self, request: tuple[str, str, Any]) -> tuple[Any, dict[str, Any]]:
        """Put the env copy on the requested start; runs in the thread.

        Args:
            request: (kind, scene name, seed or snapshot).

        Returns:
            The scene and the first observation.
        """
        kind, name, value = request

        if name not in self.scenes:
            self.scenes[name] = self.session.build_scene(name)

        scene = self.scenes[name]

        if kind == "seed":
            observation = reset_episode(
                scene.env, value, None, scene.camera_map, scene.keys, scene.force_noise_off
            )
        else:
            observation, _ = scene.env.reset_to_snapshot(value)
            observation = rename_cameras(observation, scene.camera_map)

        return scene, observation

    def _run(self) -> None:
        """Thread body: serve restart requests, else step while the buffer has room."""
        scene, observation = None, {}

        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda: (
                            self.stopping
                            or self.request is not None
                            or (self.running and len(self.records) < self.capacity)
                        )
                    )

                    if self.stopping:
                        break

                    request, self.request = self.request, None
                    generation = self.generation
                    self.busy = True

                start = time.perf_counter()
                record = None

                if request:
                    scene, observation = self._restart(request)
                else:
                    command = self.session.policy.act_batch({0: observation})[0]
                    record = execute_step(scene, observation, command, "policy")
                    observation = record.observation
                    self.steps += 1

                self.busy_seconds += time.perf_counter() - start

                with self.condition:
                    if record is not None and generation == self.generation:
                        self.records.append(record)
                        self.running = record.result is None

                    self.busy = False
                    self.condition.notify_all()
        except BaseException as error:
            with self.condition:
                self.error = error
                self.busy = False
                self.condition.notify_all()
        finally:
            for scene in self.scenes.values():
                scene.env.close()
