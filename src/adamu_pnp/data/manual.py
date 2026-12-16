"""Hand-driven demos: input devices, the real-time teleoperation loop and the episode recording.

The operator drives the same env the policies use (same 4-d action, rate limiter, control rate,
scripted hand lift and success check). Each episode is stored in the raw shard format of
`data.collection`, so `data.render.replay_episode` replays it bit-exactly. Action noise is forced to
0 in the stored start snapshot, because a replay restores the snapshot's own episode params.
"""

import fcntl
import glob
import math
import os
import struct
import sys
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from adamu_pnp.data.agents import Agent, load_agent
from adamu_pnp.data.collection import ShardWriter, list_shards
from adamu_pnp.data.episodes import RECOVERY_ID, EpisodeRecorder, _finish_episode
from adamu_pnp.sim.env import AdamUPickPlaceEnv

MANUAL_ID = 3  # agent_id of a human step (0 collector, 1 recovery, 2 scripted retreat)
BROKEN_SEED_BASE = 6_000_000  # meta seed of a broken start = base + held-out index
JS_EVENT = struct.Struct("IhBB")  # Linux joystick API: time ms, value, type, number
JS_BUTTON, JS_AXIS, JS_INIT = 0x01, 0x02, 0x80
JS_AXIS_MAX = 32767.0
EVENTS = ("restart", "next", "discard", "gripper")
DEFAULT_PAD = {
    "x_axis": 1,
    "x_sign": -1.0,  # left stick up -> +x
    "y_axis": 0,
    "y_sign": -1.0,  # left stick left -> +y
    "z_axis": 4,
    "z_sign": -1.0,  # right stick up -> +z
    "deadzone": 0.12,
    "buttons": {
        "gripper": 0,
        "next": 1,
        "restart": 2,
        "discard": 3,
        "policy": 4,
        "save": 5,
        "end": 7,
    },  # A B X Y LB RB Start
}
KEYBOARD_HELP = (
    "keyboard: Up/Down = forward/back (x), Left/Right = left/right (y), W/S = up/down (z), "
    "Space gripper, = / - speed up / down, hold Shift = fine, R restart, N next, Backspace discard, "
    "P recovery policy on / off, E end the episode, Enter save (at the episode end)"
)


MOUSE_HELP = (
    "mouse: left-drag the circle at the gripper tip (cyan) to move the goal (orange) in the plane "
    "at the goal height; wheel WHILE dragging = goal height (1 cm per notch); right / middle drag = "
    "rotate the camera, wheel otherwise = zoom; C gripper, arrows / W / S nudge the goal, "
    "R restart, N next, Backspace discard, "
    "P recovery policy on / off, E end the episode, Enter save (after the end), Esc quit"
)


def joystick_info(path: str) -> tuple[str, int, int]:
    """Name, axis count and button count of a Linux joystick device.

    Args:
        path: Device node such as /dev/input/js0.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)

    try:
        axes, buttons, name = bytearray(1), bytearray(1), bytearray(128)
        fcntl.ioctl(fd, 0x80016A11, axes)  # JSIOCGAXES
        fcntl.ioctl(fd, 0x80016A12, buttons)  # JSIOCGBUTTONS
        fcntl.ioctl(fd, 0x80000000 | (128 << 16) | (0x6A << 8) | 0x13, name)  # JSIOCGNAME(128)
    finally:
        os.close(fd)

    return bytes(name).split(b"\0")[0].decode(errors="replace"), axes[0], buttons[0]


def find_joystick(path: str, min_axes: int = 4) -> str | None:
    """The joystick node to use: `path` itself, or with "auto" the first node that looks like a gamepad.

    A gamepad has two sticks, so a device with fewer than `min_axes` axes (a drawing tablet's pad
    also shows up as a joystick) is skipped in auto mode.

    Args:
        path: A device node, "auto", or "none" to disable.
        min_axes: Axis count an auto-detected device needs.
    """

    if path == "none":
        return None

    if path != "auto":
        return path

    for candidate in sorted(glob.glob("/dev/input/js*")):
        try:
            name, axes, buttons = joystick_info(candidate)
        except OSError:
            continue

        if axes >= min_axes:
            return candidate

        print(f"[joystick] skip {candidate}: {name!r} has {axes} axes, {buttons} buttons")

    return None


class JoystickReader:
    """Non-blocking reader of a Linux joystick device (or any fd that carries js events)."""

    def __init__(self, path: str | None = None, fd: int | None = None) -> None:
        """Open the device.

        Args:
            path: Device node to open read-only and non-blocking.
            fd: An already open descriptor instead (a pipe in tests).
        """
        self.fd = fd if fd is not None else os.open(str(path), os.O_RDONLY | os.O_NONBLOCK)
        self.axes: dict[int, float] = {}

    def poll(self) -> list[int]:
        """Read every pending event; keep the axis values and return the buttons pressed since the last call."""
        pressed: list[int] = []

        while True:
            try:
                raw = os.read(self.fd, JS_EVENT.size * 64)
            except BlockingIOError:
                break

            if not raw:
                break

            for offset in range(0, len(raw) - JS_EVENT.size + 1, JS_EVENT.size):
                _, value, kind, number = JS_EVENT.unpack_from(raw, offset)

                if kind & JS_INIT:
                    kind &= ~JS_INIT

                if kind == JS_AXIS:
                    self.axes[number] = max(-1.0, value / JS_AXIS_MAX)
                elif kind == JS_BUTTON and value == 1:
                    pressed.append(number)

        return pressed

    def close(self) -> None:
        """Close the descriptor."""
        os.close(self.fd)


class KeyboardInput:
    """Keyboard state: the keys currently held, fed by the window's key down/up events.

    Holding a key commands its axis and releasing it commands zero at once. Keys are canonical
    names: "up", "down", "left", "right", "space", "backspace", "shift", or the lower-case character.
    """

    def __init__(
        self,
        speeds: tuple[float, ...] = (0.25, 0.5, 1.0),
        speed_index: int = 1,
        fine_scale: float = 0.3,
    ) -> None:
        """Create the state.

        Args:
            speeds: Speed levels, as fractions of the full action (max_delta per step).
            speed_index: Index of the starting level in `speeds`.
            fine_scale: Factor on the command while Shift is held.
        """
        self.speeds, self.speed_index, self.fine_scale = tuple(speeds), speed_index, fine_scale
        self.down: set[str] = set()
        self.events: list[str] = []
        self.axes = {
            "up": ("x", 1.0), "down": ("x", -1.0), "left": ("y", 1.0), "right": ("y", -1.0),
            "w": ("z", 1.0), "s": ("z", -1.0),
        }  # fmt: skip
        self.switches = {
            "space": "gripper", "c": "gripper", "r": "restart", "n": "next", "backspace": "discard",
            "=": "faster", "-": "slower", "p": "policy", "e": "end", "return": "save", "enter": "save",
        }  # fmt: skip

    @property
    def speed(self) -> float:
        """Current speed level (fraction of full speed)."""
        return self.speeds[self.speed_index]

    def key_down(self, name: str) -> None:
        """A key went down; a repeat of a held key is ignored.

        Args:
            name: Canonical key name.
        """

        if name in self.down:
            return

        self.down.add(name)

        if name in self.switches:
            self.events.append(self.switches[name])

    def key_up(self, name: str) -> None:
        """A key went up.

        Args:
            name: Canonical key name.
        """
        self.down.discard(name)

    def release_all(self) -> None:
        """Drop every held key (the window lost focus, so no key-up will arrive)."""
        self.down.clear()

    def xyz(self) -> np.ndarray:
        """Current (3,) command from the held keys, before the speed scale."""
        out = np.zeros(3)

        for name in self.down:
            if name in self.axes:
                axis, sign = self.axes[name]
                out["xyz".index(axis)] += sign

        return np.clip(out, -1.0, 1.0)

    def scale(self) -> float:
        """Speed level times the Shift fine factor."""
        return self.speed * (self.fine_scale if "shift" in self.down else 1.0)

    def pop_events(self) -> list[str]:
        """Switch events since the last call; speed events are applied here and not returned."""
        events, self.events = self.events, []

        for name in events:
            if name == "faster":
                self.speed_index = min(self.speed_index + 1, len(self.speeds) - 1)
            elif name == "slower":
                self.speed_index = max(self.speed_index - 1, 0)

        return [e for e in events if e not in ("faster", "slower")]


class GoalTarget:
    """The hand goal of mouse teleoperation: a point the hand chases, clipped to the env workspace.

    The goal is the same point the env controls: `env.ee_pos()` is the "ee" site, the pinch point
    between the two jaw pads, so no offset is needed between the two.
    """

    def __init__(self, low: tuple[float, ...], high: tuple[float, ...]) -> None:
        """Create the goal at the workspace centre.

        Args:
            low: (3,) lower workspace corner [m] (task.ee_low, what the env clips its hand goal to).
            high: (3,) upper workspace corner [m] (task.ee_high).
        """
        self.low, self.high = np.array(low, dtype=np.float64), np.array(high, dtype=np.float64)
        self.goal = (self.low + self.high) / 2.0
        self.clipped = np.zeros(3, dtype=bool)

    def set(self, point: np.ndarray) -> None:
        """Move the goal to `point`, clipped to the workspace; `clipped` marks the axes that were cut.

        Args:
            point: (3,) wanted goal [m].
        """
        wanted = np.asarray(point, dtype=np.float64)
        self.goal = np.clip(wanted, self.low, self.high)
        self.clipped = wanted != self.goal

    def reset(self, ee: np.ndarray) -> None:
        """Put the goal on the hand (an episode start), so the hand holds still.

        Args:
            ee: Hand position [m].
        """
        self.set(ee)


class ManualInput:
    """Joystick plus keyboard -> one (4,) env action and discrete events.

    The keyboard command is ramped (finite acceleration), scaled by the speed level, and then turned
    into the env action by a position servo: the env moves the hand by `action * max_delta` from the
    hand's *measured* position, and after a push the arm keeps creeping (IK anchors on the lagging,
    tilted hand) until the workspace limit. The servo integrates the command into a hold target and
    sends `gain * (target - hand) / max_delta`, so with no key down the target stands still and the
    hand returns to it and stops.
    """

    def __init__(
        self,
        joystick: JoystickReader | None,
        keyboard: KeyboardInput,
        pad: dict[str, Any] | None = None,
        accel_s: float = 0.15,
        decel_s: float = 0.1,
        max_delta: float = 0.015,
        servo_gain: float = 0.8,
        max_lag: float = 0.04,
        target: GoalTarget | None = None,
        rate_limit: float = 0.0,
        servo_damping: float = 0.6,
    ) -> None:
        """Create the mapper.

        Args:
            joystick: Reader, or None for keyboard only.
            keyboard: Key state fed by the window's key events.
            pad: Axis and button mapping, see `DEFAULT_PAD`.
            accel_s: Time for the keyboard command to ramp from 0 to full [s].
            decel_s: Time for it to ramp from full to 0 [s].
            max_delta: Hand displacement per step at action 1 [m] (task.max_delta).
            servo_gain: Fraction of the hold-target error corrected per step; 0 turns the servo off
                (the raw command is sent).
            max_lag: Largest distance the hold target may lead the hand [m] (stops wind-up when the
                hand is blocked).
            target: Mouse-mode goal. When set, the action chases `target.goal` (the keys and sticks
                nudge the goal) instead of integrating a hold target.
            rate_limit: The env's largest |action change| per xyz dim and step
                (task.action_rate_limit); <= 0 = no limit. Only the goal servo uses it.
            servo_damping: Fraction of the hand's last displacement the goal servo subtracts from its
                command; without it the lagging arm overshoots and circles the goal.
        """
        self.target = target
        self.rate_limit, self.servo_damping = rate_limit, servo_damping
        self.chase_action = np.zeros(3)  # last goal-servo output, mirrors the env's executed action
        self.last_ee: np.ndarray | None = None
        self.joystick, self.keyboard = joystick, keyboard
        self.pad = {**DEFAULT_PAD, **(pad or {})}
        self.accel_s, self.decel_s = accel_s, decel_s
        self.max_delta, self.servo_gain, self.max_lag = max_delta, servo_gain, max_lag
        self.gripper_closed = False
        self.ramped = np.zeros(3)
        self.hold: np.ndarray | None = None

    def set_gripper(self, closed: bool) -> None:
        """Set the jaw command that the next action carries (an episode start resets it).

        Args:
            closed: True = close command.
        """
        self.gripper_closed = closed

    def reset(
        self,
        ee: np.ndarray | None = None,
        prev_action: np.ndarray | None = None,
        last_ee: np.ndarray | None = None,
    ) -> None:
        """Zero the ramp and hold the hand where it is (an episode start).

        Args:
            ee: Hand position [m], or None.
            prev_action: (4,) executed action the env starts from; None = zero.
            last_ee: Hand position one step earlier, so the servo damps a moving hand from the start;
                None = the hand is at rest.
        """
        self.ramped = np.zeros(3)
        self.hold = None if ee is None else np.array(ee, dtype=np.float64)
        self.chase_action = (
            np.zeros(3) if prev_action is None else np.array(prev_action[:3], np.float64)
        )
        self.last_ee = None if last_ee is None else np.array(last_ee, dtype=np.float64)

        if self.target is not None and ee is not None:
            self.target.reset(np.asarray(ee, dtype=np.float64))

    def ramp(self, target: np.ndarray, dt: float) -> np.ndarray:
        """Move the ramped keyboard command toward `target` at the accel / decel rate.

        Args:
            target: (3,) wanted command (key state times speed).
            dt: Step time [s].
        """
        speeding = np.abs(target) > np.abs(self.ramped) + 1e-9
        step = np.where(speeding, dt / max(self.accel_s, 1e-6), dt / max(self.decel_s, 1e-6))
        self.ramped = self.ramped + np.clip(target - self.ramped, -step, step)
        return self.ramped

    def stick_xyz(self) -> np.ndarray:
        """(3,) command from the sticks: dead zone, then rescaled so the edge of the zone is 0."""

        if self.joystick is None:
            return np.zeros(3)

        out = np.zeros(3)
        dead = float(self.pad["deadzone"])

        for index, axis in enumerate("xyz"):
            raw = self.joystick.axes.get(int(self.pad[f"{axis}_axis"]), 0.0)
            raw *= float(self.pad[f"{axis}_sign"])
            out[index] = np.sign(raw) * (abs(raw) - dead) / (1.0 - dead) if abs(raw) > dead else 0.0

        return out

    def servo(self, command: np.ndarray, ee: np.ndarray) -> np.ndarray:
        """Hold-target servo: integrate the command, return the xyz action that tracks the target.

        Args:
            command: (3,) operator command in [-1, 1].
            ee: Measured hand position [m].
        """

        if self.hold is None:
            self.hold = ee.copy()

        self.hold = self.hold + command * self.max_delta
        self.hold = np.clip(self.hold, ee - self.max_lag, ee + self.max_lag)
        return np.clip(self.servo_gain * (self.hold - ee) / self.max_delta, -1.0, 1.0)

    def chase(self, command: np.ndarray, ee: np.ndarray) -> np.ndarray:
        """Goal servo: nudge the goal by the command, return the xyz action that moves the hand to it.

        The env changes its executed action by at most `rate_limit` per step and the arm lags that
        action. A plain proportional command therefore brakes too late and circles the goal. Here the
        speed points straight at the goal, is capped by what the limiter can still brake from, is
        damped by the measured hand motion, and changes no faster than the limiter allows.

        Args:
            command: (3,) key / stick nudge in [-1, 1] (0 when only the mouse moves the goal).
            ee: Measured hand position [m].
        """
        assert self.target is not None

        if np.any(command):
            self.target.set(self.target.goal + command * self.max_delta)

        error = (self.target.goal - ee) / self.max_delta  # [full-action steps]
        distance = float(np.linalg.norm(error))
        speed = min(1.0, self.servo_gain * distance)

        if self.rate_limit > 0:
            # Braking at half the limit leaves the other half to absorb the arm's lag.
            speed = min(speed, math.sqrt(self.rate_limit * distance))

        velocity = np.zeros(3) if self.last_ee is None else (ee - self.last_ee) / self.max_delta
        self.last_ee = ee.copy()
        wanted = error / max(distance, 1e-9) * speed - self.servo_damping * velocity
        change = wanted - self.chase_action
        largest = float(np.abs(change).max())

        if 0 < self.rate_limit < largest:
            change *= self.rate_limit / largest  # one common factor keeps the direction

        self.chase_action = np.clip(self.chase_action + change, -1.0, 1.0)
        return self.chase_action.copy()

    def poll(self, ee: np.ndarray | None = None, dt: float = 0.05) -> tuple[np.ndarray, list[str]]:
        """Read all devices once.

        Args:
            ee: Measured hand position [m]; None sends the command unchanged (no servo).
            dt: Time one env step lasts [s].

        Returns:
            (action, events): the (4,) action [dx, dy, dz, jaw] in [-1, 1] and the discrete
            events ("restart", "next", "discard") since the last call. A gripper event is applied
            here (it toggles the jaw command) and not returned.
        """
        events = self.keyboard.pop_events()

        if self.joystick is not None:
            names = {int(v): k for k, v in self.pad["buttons"].items()}
            events += [names[b] for b in self.joystick.poll() if b in names]

        for _ in range(events.count("gripper")):
            self.gripper_closed = not self.gripper_closed

        keys = self.ramp(self.keyboard.xyz() * self.keyboard.scale(), dt)
        xyz = np.clip(self.stick_xyz() + keys, -1.0, 1.0)

        if ee is not None and self.target is not None:
            xyz = self.chase(xyz, np.asarray(ee, dtype=np.float64))
        elif ee is not None and self.servo_gain > 0:
            xyz = self.servo(xyz, np.asarray(ee, dtype=np.float64))

        action = np.array([*xyz, 1.0 if self.gripper_closed else -1.0], dtype=np.float32)
        return action, [e for e in events if e != "gripper"]

    def mapping_text(self) -> str:
        """Human-readable control mapping for the start banner."""
        buttons = self.pad["buttons"]
        pad = (
            f"gamepad: x = axis {self.pad['x_axis']}, y = axis {self.pad['y_axis']}, "
            f"z = axis {self.pad['z_axis']}; buttons gripper={buttons['gripper']} "
            f"next={buttons['next']} restart={buttons['restart']} discard={buttons['discard']}"
            if self.joystick is not None
            else "gamepad: none"
        )
        return pad + "\n" + (MOUSE_HELP if self.target is not None else KEYBOARD_HELP)


class ManualStart:
    """An episode start of a manual session."""

    def __init__(
        self, mode: str, seed: int, snapshot_id: int | None, snapshot: dict[str, Any] | None
    ) -> None:
        """Hold the start.

        Args:
            mode: "manual_broken" or "manual_new".
            seed: Reset seed (new) or BROKEN_SEED_BASE + index (broken).
            snapshot_id: Held-out buffer index of a broken start, else None.
            snapshot: The held-out snapshot of a broken start, else None.
        """
        self.mode, self.seed, self.snapshot_id, self.snapshot = mode, seed, snapshot_id, snapshot


def find_failed_indices(
    checkpoint: str, task: Any, randomization: Any, snapshots: list[dict[str, Any]]
) -> list[int]:
    """Indices of the snapshots the policy fails, one deterministic CPU pass.

    The policy starts each episode with a zero hidden state and the snapshot's own params and noise
    stream, as in the recovery eval, so the pass is repeatable. Success is the stored rule: placed,
    xy error <= 2 mm and tilt <= `task.success_max_tilt_deg`.

    Args:
        checkpoint: Policy `.ckpt`.
        task: Task of the policy (edge rule off).
        randomization: Randomization of the env (snapshots restore their own params).
        snapshots: Reachable held-out snapshots, in buffer order.
    """
    env = AdamUPickPlaceEnv(task, randomization)
    agent = load_agent(checkpoint, True)
    failed: list[int] = []

    for index, snapshot in enumerate(snapshots):
        obs, _ = env.reset_to_snapshot(snapshot, fresh_budget=True)
        agent.start(None)
        done = False

        while not done:
            obs, _, terminated, truncated, info = env.step(agent.act(obs))
            done = terminated or truncated

        flat = info["tilt_deg"] <= task.success_tilt_limit_deg

        if not (info["placed"] and info["xy_err_mm"] <= 2.0 and flat):
            failed.append(index)

    env.close()
    return failed


class ManualSession:
    """Plays a list of starts by hand and writes the accepted episodes."""

    def __init__(
        self,
        env: AdamUPickPlaceEnv,
        manual_input: ManualInput,
        out_root: Path,
        save_failures: bool,
        window: Any | None = None,
        realtime: bool = True,
        pause_s: float = 1.0,
        agent: Agent | None = None,
        ask_save: bool = False,
    ) -> None:
        """Create the session.

        Args:
            env: State-only env with the task of the recovery agent and action noise off.
            manual_input: Device mapper.
            out_root: Output folder; episodes go to `out_root/shard_*.npz` (the start mode is in
                each episode's meta).
            save_failures: Also save episodes that ended unsuccessfully (not discarded).
            window: A `ManualWindow` (own pygame window), or None for headless.
            realtime: Sleep so one env step takes 1 / ctrl_hz seconds.
            pause_s: Pause after an episode before the next start [s].
            agent: Policy the operator can switch on and off during an episode, or None.
            ask_save: Ask the operator to save or discard each finished episode (needs a window);
                otherwise successes are saved, and failures only with `save_failures`.
        """
        self.env, self.input, self.out_root = env, manual_input, Path(out_root)
        self.save_failures, self.window = save_failures, window
        self.realtime, self.pause_s = realtime, pause_s
        self.agent, self.ask_save = agent, ask_save
        self.policy_active = False
        self.wanted: int | None = None  # episodes to store before `run` stops; None = all starts
        self.writers: dict[str, ShardWriter] = {}
        self.counts: Counter = Counter()

    def writer(self, mode: str) -> ShardWriter:
        """The shard writer of a start mode; each saved episode is its own shard file.

        Args:
            mode: "manual_broken" or "manual_new".
        """

        if mode not in self.writers:
            writer = ShardWriter(self.out_root, 1, asdict(self.env.task))
            writer.shards_written = len(list_shards(self.out_root))  # never overwrite a shard
            self.writers[mode] = writer

        return self.writers[mode]

    def restore(self, start: ManualStart) -> tuple[np.ndarray, dict[str, Any]]:
        """Put the env at the start with action noise off.

        A snapshot start gets its stored noise std zeroed first, so the snapshot saved with the
        episode (and used by a replay) already describes a noise-free run.

        Args:
            start: The start to restore.
        """

        if start.snapshot is not None:
            snapshot = {**start.snapshot, "episode_params": dict(start.snapshot["episode_params"])}
            snapshot["episode_params"]["action_noise_std"] = 0.0
            obs, info = self.env.reset_to_snapshot(snapshot, fresh_budget=True)
        else:
            obs, info = self.env.reset(seed=start.seed)

        prev_action = self.env.get_snapshot()["prev_action"]
        self.input.set_gripper(bool(prev_action[3] > 0))
        self.input.reset(self.env.ee_pos(), prev_action)
        return obs, info

    def show(self, start: ManualStart, step: int, info: dict[str, Any]) -> None:
        """Print the live status line and draw the window.

        Args:
            start: Current start.
            step: Steps taken in this episode.
            info: Latest status info (xy error, tilt, grasped).
        """
        jaw = "CLOSED" if self.input.gripper_closed else "open"
        left = (
            f"{start.mode} #{start.snapshot_id if start.snapshot_id is not None else start.seed}\n"
            f"step {step}/{self.env.task.max_steps}\nxy err {info['xy_err_mm']:.1f} mm\n"
            f"tilt {info['tilt_deg']:.1f} deg\ngrasped {info['grasped']}\njaw {jaw}\n"
            f"speed {self.input.keyboard.scale():.2f}\n"
            f"driver {'POLICY' if self.policy_active else 'YOU'}"
        )
        right = f"{self.saved_text()}\nok {self.counts['success']}  fail {self.counts['failure']}"

        if self.window is not None:
            self.window.draw(left, right)

        print(
            f"\r{start.mode} step {step:3d}/{self.env.task.max_steps} xy {info['xy_err_mm']:6.1f} mm "
            f"tilt {info['tilt_deg']:5.1f} deg grasped {int(info['grasped'])} jaw {jaw:6s} "
            f"speed {self.input.keyboard.scale():.2f} driver {'POLICY' if self.policy_active else 'YOU':6s}",
            end="",
            flush=True,
        )

    def saved_text(self) -> str:
        """Progress line: episodes stored so far, out of the wanted number if there is one."""
        total = "" if self.wanted is None else f"/{self.wanted}"
        return f"saved {self.counts['saved']}{total}"

    def idle(self, until: float) -> None:
        """Wait until `until` (monotonic time), serving window events so the window stays live.

        Args:
            until: Monotonic deadline [s].
        """

        while time.monotonic() < until:
            if self.window is not None:
                self.window.pump()

            time.sleep(min(0.005, max(0.0, until - time.monotonic())))

    def switch_driver(self, recorder: EpisodeRecorder, last_ee: np.ndarray | None) -> None:
        """Hand the episode from the operator to the policy, or back.

        The policy first reads the episode so far, so its memory matches the state it takes over.
        On the way back the jaw command and the servo restart from what the policy last executed,
        so the handback neither opens the jaw nor pulls the hand to an old goal.

        Args:
            recorder: Recording of the running episode.
            last_ee: Hand position one step earlier, or None at the first step.
        """
        self.policy_active = not self.policy_active

        if self.policy_active:
            self.agent.start(np.stack(recorder.states) if recorder.states else None)
            return

        prev_action = self.env.get_snapshot()["prev_action"]
        self.input.set_gripper(bool(prev_action[3] > 0))
        self.input.reset(self.env.ee_pos(), prev_action, last_ee)

    def play(self, start: ManualStart) -> str:
        """Drive one start until it ends or the operator leaves it.

        The stored goal of a policy step is the hand goal the env built from its action.

        Args:
            start: The start to play.

        Returns:
            "saved", "unsaved" (ended, not saved), "next", "discard" or "quit".
        """

        while True:
            obs, info = self.restore(start)
            snapshot = self.env.get_snapshot()
            recorder = EpisodeRecorder(info)
            self.policy_active = False
            step, tick = 0, time.monotonic()
            last_ee: np.ndarray | None = None
            goals: list[np.ndarray] = []
            result = ""

            while not result:
                if self.window is not None and not self.window.pump():
                    return "quit"

                ee = self.env.ee_pos()
                action, events = self.input.poll(ee, 1.0 / self.env.task.ctrl_hz)

                if self.agent is None:
                    events = [e for e in events if e != "policy"]  # P is inert without a policy

                if "policy" in events:
                    self.switch_driver(recorder, last_ee)
                    tick = time.monotonic()

                if "end" in events and step > 0:  # an episode with no step cannot be stored
                    result = "end"
                    break

                leaving = [e for e in events if e in ("restart", "next", "discard")]

                if leaving:
                    result = leaving[0]
                    break

                if "policy" in events:
                    continue  # the next poll acts for the new driver

                if self.policy_active:
                    action = self.agent.act(obs)

                    if self.input.target is not None:
                        self.input.target.reset(ee)  # the goal circle follows the hand

                recorder.add(obs, action, RECOVERY_ID if self.policy_active else MANUAL_ID)
                last_ee = ee
                goal = None if self.input.target is None else self.input.target.goal.copy()
                obs, reward, terminated, truncated, info = self.env.step(action)
                recorder.after(info, reward)

                if goal is not None:
                    if self.policy_active:
                        moved = ee + info["executed_action"][:3] * self.env.task.max_delta
                        goal = np.clip(moved, self.env.task.ee_low, self.env.task.ee_high)

                    goals.append(goal)

                step += 1
                self.show(start, step, info)

                if self.realtime:
                    tick += 1.0 / self.env.task.ctrl_hz
                    self.idle(tick)

                if terminated or truncated:
                    result = "end"

            print()

            if result == "end":
                result = self.finish(start, recorder, snapshot, info, goals)
            elif result in ("next", "discard"):
                self.counts[result] += 1

            if result != "restart":
                return result

    def choose_save(self, ok: bool, info: dict[str, Any]) -> str:
        """Decide what happens to a finished episode.

        With `ask_save` and a window, wait for the operator's key; otherwise apply the automatic rule.

        Args:
            ok: The episode ended successfully.
            info: Info of the last step.

        Returns:
            "save", "discard", "restart" or "quit".
        """

        if self.window is None or not self.ask_save:
            return "save" if ok or self.save_failures else "discard"

        self.input.poll()  # drop presses made while the episode was still running
        verdict = "SUCCESS" if ok else "FAILED"
        prompt = (
            f"{verdict}\nxy err {info['xy_err_mm']:.1f} mm\nEnter = save\nBackspace = drop\nR = redo"
        )
        print(f"episode {verdict}: Enter = save, Backspace = drop, R = redo, Esc = quit", flush=True)
        choices = {"save": "save", "discard": "discard", "next": "discard", "restart": "restart"}

        while True:
            if not self.window.pump():
                return "quit"

            for event in self.input.poll()[1]:
                if event in choices:
                    return choices[event]

            self.window.draw(prompt, self.saved_text())
            time.sleep(0.03)

    def finish(
        self,
        start: ManualStart,
        recorder: EpisodeRecorder,
        snapshot: dict[str, Any],
        info: dict[str, Any],
        goals: list[np.ndarray] | None = None,
    ) -> str:
        """Score a finished episode and save it if the rules say so.

        Args:
            start: The start that was played.
            recorder: Its recording.
            snapshot: Env snapshot taken at the start (noise already off).
            info: Info of the last step.
            goals: Mouse goal [m] in force at each step (action i chased goals[i]), or None.

        Returns:
            "saved", "unsaved", "restart" or "quit".
        """
        meta = {
            "episode_type": "recovery" if start.mode == "manual_broken" else "normal",
            "seed": int(start.seed),
            "failure_type": "manual" if start.snapshot is None else "manual_broken",
            "source": "manual",
            "manual_mode": start.mode,
            "snapshot_id": start.snapshot_id,
        }

        if goals:
            meta["goal_xyz"] = np.round(
                np.array(goals), 5
            ).tolist()  # absolute-goal labels, (length, 3)

        episode = _finish_episode(self.env, recorder, snapshot, info, meta)
        task = self.env.task
        # The shared collection score is fixed at 2 mm; a hand-driven episode is scored by its task.
        ok = bool(
            info["placed"]
            and info["xy_err_mm"] <= task.success_xy_tol * 1000
            and info["tilt_deg"] <= task.success_tilt_limit_deg
        )
        episode["meta"]["success"] = ok
        choice = self.choose_save(ok, info)

        if choice != "restart":
            self.counts["success" if ok else "failure"] += 1

        if choice == "save":
            writer = self.writer(start.mode)
            writer.add(episode)
            writer.flush()
            self.counts["saved"] += 1

        print(
            f"episode {'SUCCESS' if ok else 'FAILED'}: xy {info['xy_err_mm']:.1f} mm, "
            f"{len(recorder.actions)} steps -> {'saved' if choice == 'save' else 'not saved'}"
        )

        if choice in ("restart", "quit"):
            return choice

        if self.realtime and not self.ask_save:
            self.idle(time.monotonic() + self.pause_s)

        return "saved" if choice == "save" else "unsaved"

    def run(self, starts: Iterable[ManualStart], wanted: int | None = None) -> None:
        """Play the starts until `wanted` episodes are stored, they run out, or the window closes.

        Args:
            starts: Starts to play in order; may be endless when `wanted` is set.
            wanted: Number of episodes to store; None = play every start.
        """
        self.wanted = wanted
        print(self.input.mapping_text(), flush=True)

        for start in starts:
            if self.play(start) == "quit":
                break

            if wanted is not None and self.counts["saved"] >= wanted:
                break

        print(f"done: {self.saved_text()}, {dict(self.counts)}", file=sys.stdout)
