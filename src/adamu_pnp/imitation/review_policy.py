"""Interactive policy review with human correction (HG-DAgger style).

A trained policy drives one episode in the sim. The operator can take over at any moment (C), drive
by hand with the keyboard of the manual demo collection (`data.manual.KeyboardInput` and
`ManualInput`, so the same hold-target servo and speed levels), and hand control back (C again).
While the policy drives, a producer thread (`review_buffer.PolicyProducer`) plays it ahead on a
private env copy into a bounded buffer and the loop shows the records at a steady rate, so a chunk
replan never stalls the window. A record counts as played (recorded, saved) only when it is shown.
On takeover the buffer is dropped and the env goes back to the snapshot of the frame on screen, so
the operator continues from exactly what they saw. With `sync` the old synchronous loop runs: one env
step, then one render. The big pane is a free viewer camera (`review_view`), human-only; the policy's
observation cameras are never changed.

Kept episodes are written in the raw shard format of the manual demos (`data.collection`), so
`tools/build_libero_dataset.py` reads them. Each step also stores who acted (`actor`, `intervention`)
and the hand goal that was executed, as lists in the episode meta. A sidecar `steps_<n>.npz` next
to each shard holds, for offline RL: `mj_state` (T + 1, D) full physics state before every step
and after the last, `next_state` (T, 31) RL observation after each step, and per-step `terminal`
(env terminated) and `truncated` (time limit).
"""

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pygame

from adamu_pnp.data.collection import ShardWriter, list_shards
from adamu_pnp.data.episodes import (
    COLLECTOR_ID,
    EpisodeRecorder,
    _finish_episode,
    count_rising_edges,
    jsonable,
)
from adamu_pnp.data.manual import MANUAL_ID, KeyboardInput, ManualInput
from adamu_pnp.data.manual_view import key_name
from adamu_pnp.imitation.evaluation import success_at_tolerances
from adamu_pnp.imitation.live_play import FPS, LiveSession
from adamu_pnp.imitation.review_buffer import PolicyProducer, StepRecord, execute_step
from adamu_pnp.imitation.review_view import (
    ORBIT_DEG_PER_FRAME,
    ORBIT_DEG_PER_PX,
    ViewerRenderer,
    raise_offscreen,
)
from adamu_pnp.imitation.scene import read_scene
from adamu_pnp.imitation.viewer import FRONT_SIZE, EpisodeWindow
from adamu_pnp.sim.env import SNAPSHOT_SPEC

CONTROL_KEYS = {
    "c": "control", "space": "pause", "return": "save", "enter": "save", "backspace": "discard",
    "d": "discard", "n": "next", "r": "restart", "e": "end", "escape": "quit", "v": "view",
}  # fmt: skip
# Held keys of the viewer camera: name to (azimuth deg, elevation deg, zoom clicks) per frame.
VIEW_KEYS = {
    "j": (ORBIT_DEG_PER_FRAME, 0.0, 0.0), "l": (-ORBIT_DEG_PER_FRAME, 0.0, 0.0),
    "i": (0.0, ORBIT_DEG_PER_FRAME, 0.0), "k": (0.0, -ORBIT_DEG_PER_FRAME, 0.0),
    "u": (0.0, 0.0, 0.3), "o": (0.0, 0.0, -0.3),
}  # fmt: skip
MIN_DISPLAY_FPS = 4.0  # lowest adaptive display rate [frames/s]
MIN_RATE_STEPS = 20  # producer steps before its measured rate sets the display rate
# Gripper moves off Space and C (they pause and take over here); speed keys stay as in manual teleop.
HUMAN_SWITCHES = {"g": "gripper", "=": "faster", "-": "slower"}
HELP = (
    "C policy/human | Space pause | Enter save | Backspace/D discard\n"
    "N next seed | R redo | E end episode | Esc quit\n"
    "human: arrows = x/y, W/S = z, G gripper, =/- speed, Shift fine\n"
    "view: drag orbit, right/shift-drag pan, wheel zoom\n"
    "I/J/K/L orbit, U/O zoom, V next view"
)
STEPS_PREFIX = "steps"  # sidecar of shard_<n>.npz; does not match the `shard_*.npz` glob
POLICY_COLOR, HUMAN_COLOR = (60, 200, 90), (255, 150, 30)
SEED_RANGE = (8_000_000, 9_000_000)  # disjoint from collection, manual (7 M), broken (6 M) and eval
# ("down" | "up" | "release", canonical key name) or ("orbit" | "pan", (dx, dy) px) or ("zoom", clicks)
KeyEvent = tuple[str, Any]


class ScriptedKeys:
    """Key events injected by loop iteration, for tests and smoke runs without a window."""

    def __init__(self, script: dict[str, list[str]]) -> None:
        """Store the script.

        Args:
            script: Loop iteration (counted over the whole run, as a string) to its entries:
                "down:<key>", "up:<key>" or "tap:<key>" (down then up in the same iteration), or
                the mouse: "orbit:<dx>:<dy>", "pan:<dx>:<dy>" (pixels) and "zoom:<clicks>".
        """
        self.script = {int(frame): entries for frame, entries in script.items()}

    def poll(self, frame: int) -> list[KeyEvent]:
        """Events of one loop iteration.

        Args:
            frame: Loop iteration since the run started.
        """
        events: list[KeyEvent] = []

        for entry in self.script.get(frame, []):
            kind, _, name = entry.partition(":")

            if kind in ("orbit", "pan"):
                dx, dy = (float(v) for v in name.split(":"))
                events.append((kind, (dx, dy)))
            elif kind == "zoom":
                events.append((kind, float(name)))
            else:
                events += [("down", name), ("up", name)] if kind == "tap" else [(kind, name)]

        return events


class WindowKeys:
    """Key and mouse events of the pygame window.

    The mouse drives the viewer camera only while a drag that started inside the big pane is held:
    left button orbits, right button or Shift + left button pans, the wheel zooms.
    """

    def __init__(self, front_rect: pygame.Rect, scale: float = 1.0) -> None:
        """No drag in progress.

        Args:
            front_rect: Window pixels of the big pane; a drag must start inside it.
            scale: Window scale; drag distances are divided by it so the camera moves the same per
                image pixel at any window size.
        """
        self.front_rect, self.scale = front_rect, scale
        self.dragging = False

    def poll(self, frame: int) -> list[KeyEvent]:
        """Events since the last call.

        Args:
            frame: Loop iteration since the run started (unused; same signature as `ScriptedKeys`).
        """
        events: list[KeyEvent] = []

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                events.append(("down", "escape"))
            elif event.type == pygame.KEYDOWN:
                events.append(("down", key_name(event.key)))
            elif event.type == pygame.KEYUP:
                events.append(("up", key_name(event.key)))
            elif event.type == pygame.WINDOWFOCUSLOST:
                events.append(("release", ""))  # the key-up goes to another window
                self.dragging = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                x, y = event.pos
                self.dragging = self.front_rect.collidepoint(x, y)
            elif event.type == pygame.MOUSEBUTTONUP and event.button in (1, 3):
                self.dragging = False
            elif event.type == pygame.MOUSEWHEEL:
                events.append(("zoom", float(event.y)))
            elif event.type == pygame.MOUSEMOTION and self.dragging:
                left, _, right = event.buttons
                rel = (event.rel[0] / self.scale, event.rel[1] / self.scale)
                shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)

                if right or (left and shift):
                    events.append(("pan", rel))
                elif left:
                    events.append(("orbit", rel))

        return events


@dataclass
class EpisodeState:
    """Everything one running episode owns."""

    scene_name: str
    seed: int
    obs: dict[str, Any]
    recorder: EpisodeRecorder
    snapshot: dict[str, Any]
    human: bool = False
    paused: bool = False
    ended: bool = False  # the operator ended it (the env may not have)
    result: dict[str, Any] | None = None  # env metrics once the env ended the episode
    info: dict[str, Any] | None = None
    step: int = 0
    n_handbacks: int = 0
    playing: bool = False  # buffered policy mode: the display is draining the buffer
    snapshot_now: dict[str, Any] | None = None  # env snapshot of the frame on screen
    goal_now: np.ndarray | None = None  # hand goal executed by the step on screen
    actors: list[str] = field(default_factory=list)
    goals: list[np.ndarray] = field(default_factory=list)
    next_mj_states: list[np.ndarray] = field(
        default_factory=list
    )  # full physics state after each step
    next_states: list[np.ndarray] = field(default_factory=list)  # 31-d RL obs after each step
    terminals: list[bool] = field(default_factory=list)
    truncateds: list[bool] = field(default_factory=list)


class ReviewRun:
    """Runs episodes under shared control and writes the kept ones."""

    def __init__(
        self, session: LiveSession, keyboard: KeyboardInput, input_settings: dict[str, Any],
        keys: ScriptedKeys | WindowKeys, window: EpisodeWindow | None, out_dir: Path,
        policy_name: str, checkpoint: Path, realtime: bool = True, buffer_s: float | None = None,
        prebuffer_s: float = 1.0, adaptive_fps: bool = True, free_camera: bool = True,
    ) -> None:  # fmt: skip
        """Create the run.

        Args:
            session: Loaded policy and scenes; its policy acts, its env steps.
            keyboard: Key state; its switches are replaced by `HUMAN_SWITCHES`.
            input_settings: `ManualInput` options: accel_s, decel_s, servo_gain, max_lag,
                servo_damping (the `manual_collection` keyboard values).
            keys: Where key events come from.
            window: Display, or None for a headless run.
            out_dir: Run directory; episodes go to `out_dir/<scene>/shard_*.npz`.
            policy_name: Name stored in each episode's meta.
            checkpoint: Checkpoint directory stored in each episode's meta.
            realtime: Hold the loop to the display rate (the policy may be slower). False makes
                every loop iteration show exactly one policy step (it waits for the producer).
            buffer_s: Seconds of policy play the producer may run ahead [s]; None runs the
                synchronous loop (policy and render in the loop, no thread).
            prebuffer_s: Lead the buffer must reach before the display starts or resumes after
                running dry [s].
            adaptive_fps: Lower the display rate to the producer's measured rate when that is below
                `FPS`, so the buffer does not run dry.
            free_camera: Draw the big pane with the movable viewer camera and its circles; False
                draws the fixed front camera.
        """
        self.session, self.keyboard, self.input_settings = session, keyboard, input_settings
        self.keys, self.window = keys, window
        self.view_size = FRONT_SIZE if window is None else window.front_size
        self.out_dir, self.policy_name, self.checkpoint = Path(out_dir), policy_name, checkpoint
        self.realtime, self.adaptive_fps, self.free_camera = realtime, adaptive_fps, free_camera
        self.capacity = None if buffer_s is None else max(1, round(buffer_s * FPS))
        self.prebuffer = (
            1 if self.capacity is None else min(self.capacity, max(1, round(prebuffer_s * FPS)))
        )
        keyboard.switches = dict(HUMAN_SWITCHES)
        self.inputs: dict[str, ManualInput] = {}
        self.viewers: dict[str, ViewerRenderer] = {}
        self.writers: dict[str, ShardWriter] = {}
        self.producer: PolicyProducer | None = None
        self.clock = pygame.time.Clock()
        self.frame = 0
        self.saved = 0
        self.underruns = 0
        self.max_interval = 0.0  # longest wall time between two displayed policy steps [s]
        self.last_shown: float | None = None
        self.display_fps = FPS
        self.rng = random.Random()

    def random_seed(self) -> int:
        """A fresh scene seed from `SEED_RANGE`."""
        return self.rng.randrange(*SEED_RANGE)

    def close(self) -> None:
        """Stop the producer thread and release the viewer renderers."""

        if self.producer is not None:
            self.producer.stop()
            self.producer = None

        for viewer in self.viewers.values():
            viewer.close()

    def run(self, scene_name: str, first_seed: int | None) -> int:
        """Play episodes until the operator quits.

        Args:
            scene_name: Scene of the first episode.
            first_seed: Seed of the first episode; None draws a random one.

        Returns:
            Number of episodes saved.
        """
        seed = self.random_seed() if first_seed is None else int(first_seed)

        while True:
            outcome = self.play_episode(scene_name, seed)

            if outcome == "quit":
                break

            seed = seed if outcome == "restart" else self.random_seed()

        return self.saved

    def play_episode(self, scene_name: str, seed: int) -> str:
        """One episode, until the operator saves, drops, skips, restarts or quits it.

        Args:
            scene_name: Scene to play.
            seed: Scene seed.

        Returns:
            "saved", "discarded", "next", "restart" or "quit".
        """
        state = self._begin(scene_name, seed)

        try:
            return self._loop(state)
        finally:
            self._halt_producer()

    def _loop(self, state: EpisodeState) -> str:
        """The frame loop of one episode.

        Args:
            state: Episode just begun.

        Returns:
            The outcome, as `play_episode`.
        """

        while True:
            command = self._handle_keys(state)
            self.frame += 1

            if command == "save" and state.step > 0:
                self._save(state)
                return "saved"

            if command in ("discard", "next", "restart", "quit"):
                return "discarded" if command == "discard" else command

            if self._buffered_policy(state):
                self._show_next(state)
            elif not state.paused and not state.ended and state.result is None:
                self._advance(state)

            self._draw(state)

            if self.realtime:
                self.clock.tick(self._tick_rate())

    def _buffered_policy(self, state: EpisodeState) -> bool:
        """Whether the producer drives this episode right now.

        Args:
            state: Running episode.
        """
        return self.producer is not None and not state.human

    def _tick_rate(self) -> float:
        """Display rate of the loop [frames/s]: `FPS`, lowered to the producer's rate if adaptive."""

        if not self.adaptive_fps or self.producer is None or self.producer.steps < MIN_RATE_STEPS:
            self.display_fps = FPS
        else:
            self.display_fps = min(FPS, max(MIN_DISPLAY_FPS, 0.97 * self.producer.throughput()))

        return self.display_fps

    def _begin(self, scene_name: str, seed: int) -> EpisodeState:
        """Reset env and policy to `seed` and open the recording.

        Args:
            scene_name: Scene to play.
            seed: Scene seed.
        """
        self.session.start(scene_name, seed)
        scene = self.session.scene

        if scene_name not in self.inputs:
            task = scene.env.task
            self.inputs[scene_name] = ManualInput(
                None, self.keyboard, None, self.input_settings["accel_s"],
                self.input_settings["decel_s"], task.max_delta, self.input_settings["servo_gain"],
                self.input_settings["max_lag"], None, task.action_rate_limit,
                self.input_settings["servo_damping"],
            )  # fmt: skip

        if self.free_camera and scene_name not in self.viewers:
            self.viewers[scene_name] = ViewerRenderer(scene.env, self.view_size)

        if self.capacity is not None and self.producer is None:
            self.producer = PolicyProducer(self.session, self.capacity)

        self.keyboard.release_all()
        recorder = EpisodeRecorder({"xy_err_mm": 1000.0 * scene.env.xy_err()})
        snapshot = scene.env.get_snapshot()
        state = EpisodeState(
            scene_name, int(seed), self.session.observation, recorder, snapshot,
            snapshot_now=snapshot,
        )  # fmt: skip
        self.last_shown = None

        if self.producer is not None:
            self.producer.start_seed(scene_name, seed)

        return state

    def _halt_producer(self) -> None:
        """Stop the producer and drop its buffer, if there is one."""

        if self.producer is not None:
            self.producer.halt()

    def _handle_keys(self, state: EpisodeState) -> str | None:
        """Apply this iteration's key and mouse events.

        Args:
            state: Running episode; control, pause and end flags change here.

        Returns:
            "save", "discard", "next", "restart" or "quit" when the episode is to leave, else None.
        """
        leaving = None
        viewer = self.viewers.get(state.scene_name)

        for action, name in self.keys.poll(self.frame):
            if action in ("orbit", "pan", "zoom"):
                self._move_view(viewer, action, name)
            elif action == "release":
                self.keyboard.release_all()
            elif action == "up":
                self.keyboard.key_up(name)
            else:
                self.keyboard.key_down(name)
                command = CONTROL_KEYS.get(name)

                if command == "control":
                    self._toggle_control(state)
                elif command == "pause":
                    state.paused = not state.paused
                elif command == "view" and viewer is not None:
                    viewer.camera.cycle_preset()
                elif command == "end" and state.step > 0:
                    self._halt_producer()
                    state.ended = True
                elif command in ("save", "discard", "next", "restart", "quit"):
                    leaving = leaving or command

        self._hold_view_keys(viewer)
        return leaving

    @staticmethod
    def _move_view(
        viewer: ViewerRenderer | None, kind: str, amount: tuple[float, float] | float
    ) -> None:
        """Apply one mouse event to the viewer camera.

        Args:
            viewer: Viewer of the current scene, or None when the free camera is off.
            kind: "orbit", "pan" or "zoom".
            amount: (dx, dy) pixels for orbit and pan, wheel clicks for zoom.
        """

        if viewer is None:
            return

        if kind == "orbit":
            viewer.camera.orbit(-amount[0] * ORBIT_DEG_PER_PX, -amount[1] * ORBIT_DEG_PER_PX)
        elif kind == "pan":
            viewer.camera.pan(*amount)
        else:
            viewer.camera.zoom(amount)

    def _hold_view_keys(self, viewer: ViewerRenderer | None) -> None:
        """Move the viewer camera for the view keys held this iteration.

        Args:
            viewer: Viewer of the current scene, or None when the free camera is off.
        """

        if viewer is None:
            return

        for name in self.keyboard.down & VIEW_KEYS.keys():
            d_azimuth, d_elevation, clicks = VIEW_KEYS[name]
            viewer.camera.orbit(d_azimuth, d_elevation)
            viewer.camera.zoom(clicks)

    def _toggle_control(self, state: EpisodeState) -> None:
        """Hand the episode from the policy to the operator, or back.

        To the operator: the producer stops and its buffer is dropped, the env goes back to the
        snapshot of the frame on screen, and the jaw command and the servo start from what the policy
        last executed, so the hand holds still. Back to the policy: its action queue and observation
        history are dropped, so its next chunk is planned from the current observation, and the
        producer restarts from the current state.

        Args:
            state: Running episode.
        """

        if state.ended or state.result is not None:
            return

        state.human = not state.human
        scene = self.session.scene
        manual = self.inputs[state.scene_name]

        if state.human:
            self._halt_producer()

            if self.producer is not None:
                scene.env.reset_to_snapshot(state.snapshot_now)

            prev_action = scene.env.get_snapshot()["prev_action"]
            manual.set_gripper(bool(prev_action[3] > 0))
            manual.reset(scene.env.ee_pos(), prev_action)
            return

        state.n_handbacks += 1
        self.session.policy.reset_slot(0, state.seed + state.n_handbacks)
        state.playing = False

        if self.producer is not None:
            snapshot = scene.env.get_snapshot()
            state.snapshot_now = snapshot
            self.producer.start_snapshot(state.scene_name, snapshot)

    def _advance(self, state: EpisodeState) -> None:
        """One env step in this thread under whoever is in control; records it.

        Args:
            state: Running episode.
        """
        scene = self.session.scene
        env = scene.env

        if state.human:
            command, _ = self.inputs[state.scene_name].poll(env.ee_pos(), 1.0 / env.task.ctrl_hz)
        else:
            command = self.session.policy.act_batch({0: state.obs})[0]

        self._commit(
            state, execute_step(scene, state.obs, command, "human" if state.human else "policy")
        )

    def _show_next(self, state: EpisodeState) -> None:
        """Show the next buffered policy step, once the buffer is full enough; BUFFERING if empty.

        Args:
            state: Running episode under the policy.
        """
        producer = self.producer

        if state.paused or state.ended or state.result is not None:
            return

        if self.realtime and not state.playing:
            fill = producer.fill()
            state.playing = fill >= self.prebuffer or (fill > 0 and not producer.is_running())

        if not self.realtime or state.playing:
            record = producer.take(timeout=0.0 if self.realtime else 600.0)

            if record is None:
                state.playing = False
                self.underruns += 1
                return

            self._commit(state, record)
            self._sync_display_env(record)

    def _sync_display_env(self, record: StepRecord) -> None:
        """Put the main env's physics on a shown record, for the viewer and the HUD.

        Args:
            record: The step on screen.
        """
        env = self.session.scene.env
        mujoco.mj_setState(env.model, env.data, record.snapshot["mj_state"], SNAPSHOT_SPEC)
        mujoco.mj_forward(env.model, env.data)

    def _commit(self, state: EpisodeState, record: StepRecord) -> None:
        """Add one shown step to the episode.

        Args:
            state: Running episode.
            record: The step to keep.
        """
        agent_id = MANUAL_ID if record.actor == "human" else COLLECTOR_ID
        state.recorder.add(record.state_before, record.command, agent_id)
        state.recorder.after(record.info, record.reward)
        state.obs = record.observation
        state.goals.append(record.goal)
        state.actors.append(record.actor)
        state.next_mj_states.append(record.snapshot["mj_state"])
        state.next_states.append(record.next_state)
        state.terminals.append(record.terminated)
        state.truncateds.append(record.truncated)
        state.info, state.step = record.info, state.step + 1
        state.snapshot_now, state.goal_now = record.snapshot, record.goal
        state.result = record.result
        now = time.perf_counter()

        if record.actor == "policy" and self.last_shown is not None:
            self.max_interval = max(self.max_interval, now - self.last_shown)

        self.last_shown = now if record.actor == "policy" else None

    def _hud(self, state: EpisodeState) -> str:
        """Status text of the current frame (the key help `HELP` is drawn apart).

        Args:
            state: Running episode.
        """
        env = self.session.scene.env
        info = state.info
        flags = success_at_tolerances(env, info) if info else {}
        status = " ENDED" if (state.ended or state.result is not None) else ""
        status += "  PAUSED" if state.paused else ""
        buffering = ""

        if self._buffered_policy(state) and not state.paused and not state.playing and not status:
            buffering = "  BUFFERING"

        viewer = self.viewers.get(state.scene_name)
        lead = ""

        if self.producer is not None:
            lead = f"  buffer {self.producer.fill()}/{self.capacity} {self.display_fps:.0f} fps"

        return "\n".join([
            f"CONTROL: {'HUMAN' if state.human else 'POLICY'}{status}{buffering}{lead}",
            f"scene {state.scene_name}  seed {state.seed}  step {state.step}/{env.task.max_steps}"
            f"  saved {self.saved}  takeovers {self._n_interventions(state)}",
            f"xy err {1000.0 * env.xy_err():.1f} mm  grasped {bool(info and info['grasped'])}"
            f"  placed {bool(info and info['placed'])}  success_5mm {flags.get(5, False)}",
            *([viewer.camera.label()] if viewer is not None else []),
            *(["Enter save | Backspace discard | N next seed | R redo"]
              if (state.ended or state.result is not None) else []),
        ])  # fmt: skip

    def _draw(self, state: EpisodeState) -> None:
        """Render the scene and the HUD (skipped without a window).

        Args:
            state: Running episode.
        """

        if self.window is None:
            return

        env = self.session.scene.env
        viewer = self.viewers.get(state.scene_name)

        if viewer:
            front = viewer.render(env, state.goal_now)
        else:
            raise_offscreen(env.model, self.view_size)
            front = env.render("front", self.view_size)

        self.window.draw(
            front, {c: state.obs[c] for c in self.session.cameras}, None,
            self._hud(state), HUMAN_COLOR if state.human else POLICY_COLOR, HELP,
        )  # fmt: skip

    @staticmethod
    def _n_interventions(state: EpisodeState) -> int:
        """Number of separate human stretches so far.

        Args:
            state: Running episode.
        """
        return count_rising_edges(np.array([a == "human" for a in state.actors], dtype=bool))

    def _writer(self, scene_name: str) -> ShardWriter:
        """The shard writer of a scene; each saved episode is its own shard file.

        Args:
            scene_name: Scene the episode was played in.
        """

        if scene_name not in self.writers:
            root = self.out_dir / scene_name
            writer = ShardWriter(root, 1, asdict(self.session.scene.env.task))
            writer.shards_written = len(list_shards(root))  # never overwrite an earlier shard
            self.writers[scene_name] = writer

        return self.writers[scene_name]

    @staticmethod
    def _write_steps(path: Path, state: EpisodeState) -> None:
        """Write the per-step physics states next to the shard, for IL and offline RL.

        Args:
            path: `steps_<n>.npz`, same index as the shard of the episode.
            state: Running episode with at least one step.
        """
        np.savez_compressed(
            path,
            mj_state=np.stack([state.snapshot["mj_state"], *state.next_mj_states]),
            next_state=np.stack(state.next_states),
            terminal=np.array(state.terminals, dtype=bool),
            truncated=np.array(state.truncateds, dtype=bool),
        )

    def _save(self, state: EpisodeState) -> None:
        """Write the episode as a raw shard with the review fields in its meta.

        Args:
            state: Running episode with at least one step.
        """
        env = self.session.scene.env
        task = env.task
        info = state.info
        success_at = success_at_tolerances(env, info)
        human = np.array([a == "human" for a in state.actors], dtype=bool)
        scene_dir = self.session.scene_dirs[state.scene_name]
        meta = {
            "episode_type": "normal",
            "seed": state.seed,
            "failure_type": "review",
            "source": "review_policy",
            "policy": self.policy_name,
            "checkpoint": str(self.checkpoint),
            "scene": state.scene_name,
            "randomization": read_scene(scene_dir).get("randomization"),
            "p_nut_on_side": float(env.randomization.p_nut_on_side),
            "success_any_resting_pose": bool(env.task.success_any_resting_pose),
            "n_interventions": count_rising_edges(human),
            "human_step_fraction": float(human.mean()),
            "ended_by": "env" if state.result is not None else "operator",
            "success_at_mm": success_at,
            "grasped": bool(info["grasped"]),
            "placed": bool(info["placed"]),
            "actor": state.actors,
            "intervention": human.tolist(),
            "goal_xyz": np.round(np.array(state.goals), 5).tolist(),
        }
        episode = _finish_episode(env, state.recorder, state.snapshot, info, meta)
        episode["meta"]["success"] = bool(
            info["placed"]
            and info["xy_err_mm"] <= task.success_xy_tol * 1000
            and info["tilt_deg"] <= task.success_tilt_limit_deg
        )
        episode["meta"] = jsonable(episode["meta"])
        writer = self._writer(state.scene_name)
        steps_path = writer.root / f"{STEPS_PREFIX}_{writer.shards_written:05d}.npz"
        writer.add(episode)
        self._write_steps(steps_path, state)
        self.saved += 1
        print(
            f"saved {state.scene_name} seed {state.seed}: {state.step} steps, "
            f"{meta['n_interventions']} takeovers, human {meta['human_step_fraction']:.2f}, "
            f"success {episode['meta']['success']} -> {self.out_dir / state.scene_name}",
            flush=True,
        )


def read_key_script(path: Path | None) -> ScriptedKeys | None:
    """Load a key script, e.g. `{"40": ["tap:c"], "45": ["down:up"], "60": ["up:up"]}`.

    Args:
        path: JSON file, or None for no script.
    """

    if path is None:
        return None

    with open(path) as handle:
        return ScriptedKeys(json.load(handle))


def default_run_name(policy_name: str) -> str:
    """`<policy>_<YYYY-MM-DD>`, the run directory name when none is given.

    Args:
        policy_name: Policy type, e.g. "act".
    """
    return f"{policy_name}_{time.strftime('%Y-%m-%d')}"


def run_review(
    session: LiveSession, scene_name: str, seed: int | None, out_dir: Path, policy_name: str,
    checkpoint: Path, keyboard_settings: dict[str, Any], script: ScriptedKeys | None,
    headless: bool, playback: dict[str, Any],
) -> int:  # fmt: skip
    """Open the window (unless headless) and run the review loop until the operator quits.

    Args:
        session: Loaded policy and scenes.
        scene_name: Scene of the first episode.
        seed: Seed of the first episode; None draws a random one.
        out_dir: Run directory for the saved episodes.
        policy_name: Policy type stored in the meta.
        checkpoint: Checkpoint directory stored in the meta.
        keyboard_settings: speeds, speed_index, fine_scale plus the `ManualInput` options
            (accel_s, decel_s, servo_gain, max_lag, servo_damping).
        script: Injected key events (tests), or None to read the window.
        headless: No window; needs a script to quit.
        playback: sync (true runs the synchronous loop), buffer_s, prebuffer_s, adaptive_fps and
            free_camera (see `ReviewRun`), and window_scale (window size factor, see `EpisodeWindow`).

    Returns:
        Number of saved episodes.
    """
    keyboard = KeyboardInput(
        tuple(keyboard_settings["speeds"]), int(keyboard_settings["speed_index"]),
        float(keyboard_settings["fine_scale"]),
    )  # fmt: skip
    window = (
        None if headless else EpisodeWindow(
            session.cameras, show_demo=False, scale=float(playback["window_scale"]), text_strip=True
        )
    )  # fmt: skip
    keys = script or (None if window is None else WindowKeys(window.front_rect, window.scale))
    run = ReviewRun(
        session, keyboard, keyboard_settings, keys, window, out_dir,
        policy_name, checkpoint, realtime=not headless,
        buffer_s=None if playback["sync"] else float(playback["buffer_s"]),
        prebuffer_s=float(playback["prebuffer_s"]), adaptive_fps=bool(playback["adaptive_fps"]),
        free_camera=bool(playback["free_camera"]),
    )  # fmt: skip

    if window is not None:
        pygame.display.set_caption("Policy review (C = take over)")

    try:
        return run.run(scene_name, seed)
    finally:
        run.close()

        if window is not None:
            window.close()
