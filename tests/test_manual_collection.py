"""Manual collection: js event parsing, input-to-action mapping, and a driven episode that replays bit-exactly."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # pygame window without a display

from dataclasses import replace
from pathlib import Path

import numpy as np
import pygame
import pytest

from adamu_pnp.data.collection import list_shards, read_shard
from adamu_pnp.data.episodes import EpisodeRecorder
from adamu_pnp.data.manual import (
    BROKEN_SEED_BASE,
    DEFAULT_PAD,
    JS_AXIS,
    JS_AXIS_MAX,
    JS_BUTTON,
    JS_EVENT,
    GoalTarget,
    JoystickReader,
    KeyboardInput,
    ManualInput,
    ManualSession,
    ManualStart,
)
from adamu_pnp.data.manual_view import ManualWindow, PinholeView
from adamu_pnp.data.render import replay_episode
from adamu_pnp.paths import DATA
from adamu_pnp.rl.reachability import load_held_out_snapshots
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig, task_from_stored

BUFFER = DATA / "snapshots" / "collector_failures_v3.pkl"
RAND = Randomization(p_nut_on_side=0.0, action_noise_std=0.0)


def js_write(fd: int, kind: int, number: int, value: int) -> None:
    """Write one joystick event to the pipe the reader polls."""
    os.write(fd, JS_EVENT.pack(0, value, kind, number))


def stick_to_axis(command: float) -> int:
    """Raw axis value that maps to `command` on an axis with sign -1 (undoes the dead zone)."""
    dead = DEFAULT_PAD["deadzone"]
    raw = np.sign(command) * (abs(command) * (1.0 - dead) + dead) if command else 0.0
    return int(round(-raw * JS_AXIS_MAX))


class DrivenInput(ManualInput):
    """Writes joystick events from the env state before each poll, as a human hand would."""

    def __init__(self, env: AdamUPickPlaceEnv, write_fd: int, reader: JoystickReader) -> None:
        super().__init__(reader, KeyboardInput())
        self.env, self.write_fd, self.phase, self.wait = env, write_fd, 0, 0

    def drive(self) -> None:
        """Pick, carry and place with stick commands and one gripper press per jaw change."""
        env = self.env
        ee, nut, target = env.ee_pos(), env.nut_pos(), env.target_xy
        goal, grip = ee.copy(), False
        carry_z = env._ee_low[2] + 0.12

        if self.phase == 0:  # over the nut
            goal[:2] = nut[:2]
            self.phase += int(np.linalg.norm(ee[:2] - nut[:2]) < 0.003)
        elif self.phase == 1:  # down to the nut
            goal[:2], goal[2] = nut[:2], max(nut[2], env._ee_low[2])
            self.phase += int(ee[2] - goal[2] < 0.003)
        elif self.phase == 2:  # close
            grip, self.phase = True, 3
        elif self.phase == 3:  # let the jaw close
            self.wait += 1
            self.phase += int(self.wait > 8)
        elif self.phase == 4:  # lift
            goal[2] = carry_z
            self.phase += int(ee[2] > carry_z - 0.01)
        elif self.phase == 5:  # carry
            goal[:2], goal[2] = target, carry_z
            self.phase += int(np.linalg.norm(ee[:2] - target) < 0.0015)
        elif self.phase == 6:  # lower
            goal[:2], goal[2] = target, env._ee_low[2]
            self.phase += int(ee[2] <= env._ee_low[2] + 0.002)
        elif self.phase == 7:  # open: the env then starts its scripted retreat
            grip, self.phase = True, 8

        command = np.clip((goal - ee) / (env.task.max_delta * 10.0), -1.0, 1.0)

        for axis, value in zip("xyz", command):
            js_write(
                self.write_fd, JS_AXIS, DEFAULT_PAD[f"{axis}_axis"], stick_to_axis(float(value))
            )

        if grip:
            js_write(self.write_fd, JS_BUTTON, DEFAULT_PAD["buttons"]["gripper"], 1)

    def poll(self, ee: np.ndarray | None = None, dt: float = 0.05) -> tuple[np.ndarray, list[str]]:
        self.drive()
        return super().poll(ee, dt)


def new_task(max_steps: int = 300) -> TaskConfig:
    """Recovery-style task: edge rule off, limiter and scripted retreat on."""
    return task_from_stored({"max_steps": max_steps, "edge_rule": False})


def replay_exact(shard_root: Path, task: TaskConfig) -> int:
    """Replay every saved episode with the env's own checker; returns how many replayed exactly."""
    env = AdamUPickPlaceEnv(task, cameras=["top"], image_size=64)
    count = 0

    for shard in list_shards(shard_root):
        episodes, _ = read_shard(shard)

        for episode in episodes:
            replay_episode(env, episode)  # asserts states and final MuJoCo state are identical
            count += 1

    return count


def test_joystick_parse_and_mapping() -> None:
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    reader = JoystickReader(fd=read_fd)
    mapper = ManualInput(reader, KeyboardInput())
    js_write(write_fd, JS_AXIS, 1, -32767)  # left stick up -> +x
    js_write(write_fd, JS_AXIS, 0, 3000)  # inside the dead zone -> 0
    js_write(write_fd, JS_BUTTON, 0, 1)  # gripper toggle
    action, events = mapper.poll()
    assert np.allclose(action, [1.0, 0.0, 0.0, 1.0]) and events == []
    js_write(write_fd, JS_BUTTON, 3, 1)
    assert mapper.poll()[1] == ["discard"]
    os.close(write_fd)
    reader.close()


def test_driven_new_scene_replays_bit_exactly(tmp_path: Path) -> None:
    task = new_task()
    env = AdamUPickPlaceEnv(task, RAND)
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    manual = DrivenInput(env, write_fd, JoystickReader(fd=read_fd))
    session = ManualSession(env, manual, tmp_path, save_failures=True, realtime=False)
    outcome = session.play(ManualStart("manual_new", 7_000_001, None, None))
    assert outcome == "saved"
    episodes, _ = read_shard(list_shards(tmp_path)[0])
    meta = episodes[0]["meta"]
    print("driven episode:", meta["success"], meta["length"], meta["final_xy_err_mm"])
    assert meta["manual_mode"] == "manual_new" and meta["episode_params"]["action_noise_std"] == 0.0
    assert replay_exact(tmp_path, task) == 1


@pytest.mark.skipif(not BUFFER.exists(), reason="failure buffer missing")
def test_broken_start_replays_bit_exactly(tmp_path: Path) -> None:
    task = new_task()
    snapshots = load_held_out_snapshots(BUFFER, None, task)
    env = AdamUPickPlaceEnv(task, RAND)
    keyboard = KeyboardInput()
    session = ManualSession(env, ManualInput(None, keyboard), tmp_path, True, realtime=False)
    start = ManualStart("manual_broken", BROKEN_SEED_BASE + 5, 5, snapshots[5])
    assert session.play(start) == "saved"  # zero action: the budget runs out
    episodes, _ = read_shard(list_shards(tmp_path)[0])
    assert episodes[0]["meta"]["snapshot_id"] == 5
    assert episodes[0]["meta"]["episode_params"]["action_noise_std"] == 0.0
    assert replay_exact(tmp_path, task) == 1


def test_gamepad_covers_every_action() -> None:
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    mapper = ManualInput(JoystickReader(fd=read_fd), KeyboardInput())

    for axis, sign in ((1, -1), (0, -1), (4, -1)):  # stick x, y, z at full deflection
        js_write(write_fd, JS_AXIS, axis, int(sign * JS_AXIS_MAX))

    action, _ = mapper.poll()
    assert np.allclose(action, [1.0, 1.0, 1.0, -1.0])  # jaw still open
    js_write(write_fd, JS_BUTTON, DEFAULT_PAD["buttons"]["gripper"], 1)
    assert mapper.poll()[0][3] == 1.0

    for name in ("restart", "next", "discard"):
        js_write(write_fd, JS_BUTTON, DEFAULT_PAD["buttons"][name], 1)
        assert mapper.poll()[1] == [name]


def poll_n(mapper: ManualInput, count: int, env: AdamUPickPlaceEnv | None = None) -> np.ndarray:
    """Poll `count` steps (stepping `env` if given, with the hand position fed back) and return the last action."""
    action = np.zeros(4)

    for _ in range(count):
        action, _ = mapper.poll(None if env is None else env.ee_pos())

        if env is not None:
            env.step(action)

    return action


def test_keyboard_covers_every_action() -> None:
    keyboard = KeyboardInput(speed_index=2)  # full speed
    mapper = ManualInput(None, keyboard, servo_gain=0.0)

    for key, expected in (("up", [1, 0, 0]), ("down", [-1, 0, 0]), ("left", [0, 1, 0]),
                          ("right", [0, -1, 0]), ("w", [0, 0, 1]), ("s", [0, 0, -1])):  # fmt: skip
        keyboard.key_down(key)
        assert np.allclose(poll_n(mapper, 10)[:3], expected)
        keyboard.key_up(key)

    mapper.reset()

    for _ in range(2):  # each press toggles the jaw
        keyboard.key_down("space")
        keyboard.key_up("space")
        action = mapper.poll()[0]

    assert action[3] == -1.0
    keyboard.key_down("space")
    keyboard.key_up("space")
    assert mapper.poll()[0][3] == 1.0

    for key, name in (("r", "restart"), ("n", "next"), ("backspace", "discard")):
        keyboard.key_down(key)
        keyboard.key_up(key)
        assert mapper.poll()[1] == [name]


def test_pressed_set_hold_release_and_repeat() -> None:
    keyboard = KeyboardInput(speed_index=2)
    mapper = ManualInput(None, keyboard, servo_gain=0.0)
    keyboard.key_down("up")
    keyboard.key_down("up")  # X11 key repeat: no second edge
    assert np.allclose(poll_n(mapper, 10)[:3], [1, 0, 0])
    keyboard.key_up("up")
    assert np.allclose(poll_n(mapper, 3)[:3], 0.0)  # released: zero within 3 steps (0.15 s)
    keyboard.key_down("space")
    keyboard.key_down("space")
    keyboard.key_up("space")
    assert mapper.poll()[0][3] == 1.0 and mapper.poll()[0][3] == 1.0  # one toggle, not two


def test_ramp_is_gradual() -> None:
    keyboard = KeyboardInput(speed_index=2)
    mapper = ManualInput(None, keyboard, accel_s=0.15, decel_s=0.1, servo_gain=0.0)
    keyboard.key_down("up")
    rise = [mapper.poll(None, 0.05)[0][0] for _ in range(4)]
    assert (
        rise[0] < 0.5 and np.all(np.diff(rise[:3]) > 0) and np.isclose(rise[2], 1.0)
    )  # full in 0.15 s
    keyboard.key_up("up")
    fall = [mapper.poll(None, 0.05)[0][0] for _ in range(3)]
    assert np.isclose(fall[0], 0.5) and np.isclose(fall[1], 0.0) and fall[2] == 0.0  # zero in 0.1 s


def test_speed_levels_and_shift() -> None:
    keyboard = KeyboardInput(speeds=(0.25, 0.5, 1.0), speed_index=1, fine_scale=0.3)
    mapper = ManualInput(None, keyboard, servo_gain=0.0)
    keyboard.key_down("up")
    assert np.isclose(poll_n(mapper, 10)[0], 0.5)
    keyboard.key_down("=")
    keyboard.key_up("=")
    assert np.isclose(poll_n(mapper, 10)[0], 1.0) and keyboard.speed == 1.0
    keyboard.key_down("=")  # already at the top
    keyboard.key_up("=")
    mapper.poll()
    assert keyboard.speed == 1.0

    for _ in range(3):
        keyboard.key_down("-")
        keyboard.key_up("-")
        mapper.poll()

    assert keyboard.speed == 0.25
    keyboard.key_down("shift")
    assert np.isclose(poll_n(mapper, 10)[0], 0.25 * 0.3)


def test_single_press_stops_the_hand() -> None:
    """One short press moves the hand a little and then it stands still; no key = no motion.

    Without the hold servo the env keeps creeping after the command is zero (IK re-anchors on the
    lagging hand) until the workspace limit, which was the "never stops" report.
    """
    env = AdamUPickPlaceEnv(new_task(), RAND)
    env.reset(seed=1)
    start = env.ee_pos()
    keyboard = KeyboardInput(speed_index=2)
    mapper = ManualInput(None, keyboard, max_delta=env.task.max_delta)
    mapper.reset(start)
    keyboard.key_down("up")
    poll_n(mapper, 4, env)  # 0.2 s press
    keyboard.key_up("up")
    poll_n(mapper, 10, env)  # 0.5 s after release: settled (the hand overshoots ~1 cm and returns)
    settled = env.ee_pos()
    poll_n(mapper, 40, env)  # 2 s with no key
    final = env.ee_pos()
    assert np.linalg.norm(final - settled) < 0.003
    assert 0.02 < final[0] - start[0] < 0.12  # moved forward, nowhere near the 15 cm workspace limit
    raw = AdamUPickPlaceEnv(new_task(), RAND)  # control: the raw command creeps to the limit
    raw.reset(seed=1)
    raw_mapper = ManualInput(None, KeyboardInput(speed_index=2), servo_gain=0.0)
    raw_mapper.keyboard.key_down("up")
    poll_n(raw_mapper, 4, raw)
    raw_mapper.keyboard.key_up("up")
    poll_n(raw_mapper, 40, raw)
    assert raw.ee_pos()[0] - start[0] > 0.12


def test_hand_speed_per_level() -> None:
    env = AdamUPickPlaceEnv(new_task(), RAND)

    for index, expected in enumerate((7.5, 15.0, 30.0)):  # cm/s = level * max_delta * ctrl_hz
        env.reset(seed=1)
        keyboard = KeyboardInput(speed_index=index)
        mapper = ManualInput(None, keyboard, max_delta=env.task.max_delta)
        mapper.reset(env.ee_pos())
        keyboard.key_down("w")  # z has room both ways
        poll_n(mapper, 5, env)
        z0 = env.ee_pos()[2]
        poll_n(mapper, 5, env)
        speed = (env.ee_pos()[2] - z0) / (5 / env.task.ctrl_hz) * 100.0
        print("level", index, "speed cm/s", round(speed, 1))

        if index < 2:
            assert abs(speed - expected) < 0.2 * expected


def test_keyboard_and_gamepad_add_and_clip() -> None:
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    keyboard = KeyboardInput(speed_index=2)
    mapper = ManualInput(JoystickReader(fd=read_fd), keyboard, servo_gain=0.0)
    js_write(write_fd, JS_AXIS, 1, -32767)  # +x from the stick
    js_write(write_fd, JS_AXIS, 0, 32767)  # -y from the stick
    keyboard.key_down("up")  # +x again: clipped to 1
    keyboard.key_down("left")  # +y cancels the stick's -y
    action = poll_n(mapper, 10)
    assert np.allclose(action[:3], [1.0, 0.0, 0.0])


def key_event(kind: int, key: int) -> None:
    """Post one synthetic pygame key event."""
    pygame.event.post(pygame.event.Event(kind, key=key))


def test_window_key_events_reach_the_keyboard() -> None:
    """W, S, R, Space, Backspace, = and - arrive as plain names; Esc and close quit; focus loss releases."""
    env = AdamUPickPlaceEnv(new_task(), RAND)
    keyboard = KeyboardInput(speed_index=1)
    window = ManualWindow(
        env,
        keyboard,
        {"azimuth": 0.0, "elevation": -45.0, "distance": 1.3, "lookat": [0.45, -0.2, 0.95]},
    )

    try:
        for key in (pygame.K_w, pygame.K_UP, pygame.K_LSHIFT, pygame.K_SPACE, pygame.K_EQUALS):
            key_event(pygame.KEYDOWN, key)

        assert window.pump() and keyboard.down == {"w", "up", "shift", "space", "="}
        assert keyboard.pop_events() == ["gripper"] and keyboard.speed_index == 2
        key_event(pygame.KEYUP, pygame.K_w)
        key_event(pygame.KEYUP, pygame.K_LSHIFT)
        window.pump()
        assert keyboard.down == {"up", "space", "="}
        pygame.event.post(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        window.pump()
        assert keyboard.down == set()
        key_event(pygame.KEYDOWN, pygame.K_BACKSPACE)
        window.pump()
        assert keyboard.pop_events() == ["discard"]
        key_event(pygame.KEYDOWN, pygame.K_ESCAPE)
        assert window.pump() is False
    finally:
        window.close()


def test_window_close_button_quits() -> None:
    env = AdamUPickPlaceEnv(new_task(), RAND)
    window = ManualWindow(
        env,
        KeyboardInput(),
        {"azimuth": 0.0, "elevation": -45.0, "distance": 1.3, "lookat": [0.45, -0.2, 0.95]},
    )

    try:
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        assert window.pump() is False
    finally:
        window.close()


def test_headless_render_does_not_touch_the_physics(tmp_path: Path) -> None:
    """One frame renders non-blank, and stepping with the window gives the same state as without."""
    cam = {"azimuth": 0.0, "elevation": -45.0, "distance": 1.3, "lookat": [0.45, -0.2, 0.95]}
    plain, shown = AdamUPickPlaceEnv(new_task(), RAND), AdamUPickPlaceEnv(new_task(), RAND)
    plain.reset(seed=3)
    shown.reset(seed=3)
    window = ManualWindow(shown, KeyboardInput(), cam)

    try:
        for step in range(5):
            action = np.array([0.5, -0.2, 0.3, -1.0], dtype=np.float32)
            plain.step(action)
            shown.step(action)
            window.draw(f"step {step}", "ok 0")

        path = tmp_path / "frame.png"
        window.screenshot(path)
        frame = pygame.surfarray.array3d(window.screen)
        assert frame.shape[:2] == (960 + 320, 720) and frame.std() > 10.0
        assert path.stat().st_size > 1000
        assert np.array_equal(plain.data.qpos, shown.data.qpos)  # rendering is read-only
    finally:
        window.close()


CAM = {"azimuth": 0.0, "elevation": -45.0, "distance": 1.3, "lookat": [0.45, -0.2, 0.95]}


def mouse_rig(
    seed: int = 1, max_steps: int = 300
) -> tuple[AdamUPickPlaceEnv, ManualInput, ManualWindow, KeyboardInput]:
    """Env, mouse-mode mapper and window sharing one goal."""
    env = AdamUPickPlaceEnv(new_task(max_steps), RAND)
    env.reset(seed=seed)
    keyboard = KeyboardInput()
    target = GoalTarget(env.task.ee_low, env.task.ee_high)
    manual = ManualInput(None, keyboard, max_delta=env.task.max_delta, target=target)
    manual.reset(env.ee_pos())
    return env, manual, ManualWindow(env, keyboard, CAM, target=target), keyboard


def mouse_event(kind: int, pos: tuple[float, float], button: int = 1) -> None:
    """Post one synthetic mouse event."""

    if kind == pygame.MOUSEMOTION:
        pygame.event.post(pygame.event.Event(kind, pos=pos, rel=(0, 0), buttons=(1, 0, 0)))
    else:
        pygame.event.post(pygame.event.Event(kind, pos=pos, button=button))


def test_projection_round_trip() -> None:
    """World point -> pixel -> ray-plane at the point's height gives the point back (free and fixed cameras)."""
    env, _, window, _ = mouse_rig()

    try:
        window.cam.azimuth, window.cam.elevation = 25.0, -35.0
        views = ((window.main_view(), 0.001), (PinholeView.fixed(env, "top", (240, 320)), 0.001))

        for view, tol in views:
            for point in ([0.45, -0.2, 0.9], [0.3, -0.35, 1.0], [0.55, 0.0, 0.8]):
                pixel = view.project(np.array(point))
                back = view.hit_plane(pixel, point[2])
                assert np.linalg.norm(back - point) < tol

        window.renderer.update_scene(
            env.data, camera=window.cam
        )  # same frame as MuJoCo's own camera
        eyes = window.renderer.scene.camera  # left and right eye; the free camera sits between them
        assert np.allclose(window.main_view().pos, (eyes[0].pos + eyes[1].pos) / 2.0, atol=1e-4)
        assert np.allclose(window.main_view().forward, eyes[0].forward, atol=1e-4)
    finally:
        window.close()


def test_mouse_drag_moves_goal_and_wheel_sets_height() -> None:
    env, _, window, _ = mouse_rig()
    target = window.target

    try:
        view = window.main_view()
        start = target.goal.copy()
        press = view.project(start)
        end_world = start + np.array([0.05, -0.08, 0.0])
        end = view.project(end_world)
        mouse_event(
            pygame.MOUSEBUTTONDOWN, (press[0] + 3, press[1] - 2)
        )  # a few px off the circle centre
        mouse_event(pygame.MOUSEMOTION, (end[0] + 3, end[1] - 2))
        window.pump()
        assert np.allclose(
            target.goal, end_world, atol=0.002
        )  # no jump at the press, then the offset is kept
        pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=3))
        window.pump()
        assert np.isclose(target.goal[2], start[2] + 0.03, atol=1e-9)
        mouse_event(pygame.MOUSEBUTTONUP, end)
        pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-1))  # not dragging: zoom
        distance = window.cam.distance
        window.pump()
        assert np.isclose(target.goal[2], start[2] + 0.03) and window.cam.distance > distance
        mouse_event(pygame.MOUSEBUTTONDOWN, (5, 5))  # far from both circles: no drag
        mouse_event(pygame.MOUSEMOTION, (400, 300))
        window.pump()
        assert np.isclose(target.goal[0], end_world[0], atol=1e-3)  # unchanged by the stray press
        far = view.project(
            np.array([0.9, -0.2, start[2]])
        )  # outside the workspace: clipped and flagged
        mouse_event(pygame.MOUSEBUTTONDOWN, view.project(target.goal))
        mouse_event(pygame.MOUSEMOTION, far)
        window.pump()
        assert target.clipped[0] and np.isclose(target.goal[0], env.task.ee_high[0])
    finally:
        window.close()


def test_right_drag_rotates_camera_and_left_does_not() -> None:
    _, _, window, _ = mouse_rig()

    try:
        azimuth = window.cam.azimuth
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(600, 500), button=3))
        pygame.event.post(
            pygame.event.Event(pygame.MOUSEMOTION, pos=(620, 500), rel=(20, 0), buttons=(0, 0, 1))
        )
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(620, 500), button=3))
        window.pump()
        assert window.cam.azimuth < azimuth - 3.0 and window.grab is None
    finally:
        window.close()


def test_hand_reaches_dragged_goal_and_holds() -> None:
    env, manual, window, _ = mouse_rig()

    try:
        goal = env.ee_pos() + np.array([0.06, -0.05, 0.04])
        window.target.set(goal)

        for _ in range(60):
            env.step(manual.poll(env.ee_pos())[0])

        reached = env.ee_pos()
        err = np.linalg.norm(reached - goal)
        print("goal error [mm] after 60 steps:", round(err * 1000, 2))
        assert err < 0.005

        for _ in range(100):  # let go: no creep
            env.step(manual.poll(env.ee_pos())[0])

        assert np.linalg.norm(env.ee_pos() - reached) < 0.002
    finally:
        window.close()


def test_c_toggles_the_gripper() -> None:
    _, manual, window, keyboard = mouse_rig()

    try:
        for expected in (1.0, -1.0):
            key_event(pygame.KEYDOWN, pygame.K_c)
            key_event(pygame.KEYUP, pygame.K_c)
            window.pump()
            assert manual.poll()[0][3] == expected
    finally:
        window.close()


def test_mouse_episode_replays_bit_exactly_and_stores_goals(tmp_path: Path) -> None:
    env, manual, window, _ = mouse_rig(max_steps=60)
    window.close()
    start = env.ee_pos()

    class Driven(ManualInput):
        """Moves the goal each step as a dragging hand would, and presses C once."""

        count = 0

        def poll(
            self, ee: np.ndarray | None = None, dt: float = 0.05
        ) -> tuple[np.ndarray, list[str]]:
            self.count += 1
            self.target.set(start + np.array([0.04, -0.04, -0.03]) * min(self.count / 20.0, 1.0))

            if self.count == 30:
                self.keyboard.key_down("c")
                self.keyboard.key_up("c")

            return super().poll(ee, dt)

    driven = Driven(None, KeyboardInput(), max_delta=env.task.max_delta, target=manual.target)
    session = ManualSession(env, driven, tmp_path, save_failures=True, realtime=False)
    assert session.play(ManualStart("manual_new", 7_000_001, None, None)) == "saved"
    episodes, _ = read_shard(list_shards(tmp_path)[0])
    goals = np.array(episodes[0]["meta"]["goal_xyz"])
    assert goals.shape == (episodes[0]["meta"]["length"], 3) and goals[-1, 2] < goals[0, 2]
    assert episodes[0]["action"][-1][3] == 1.0  # C closed the jaw
    assert replay_exact(tmp_path, env.task) == 1


def test_mouse_goal_jump_settles_under_rate_limit() -> None:
    """A hard drag of the goal must end with the hand on the goal, not circling it.

    The env's action rate limiter delays braking, so an unaware proportional servo overshoots and
    orbits.
    """
    env = AdamUPickPlaceEnv(replace(new_task(), action_rate_limit=0.25), RAND)
    env.reset(seed=7_000_000)
    target = GoalTarget(env.task.ee_low, env.task.ee_high)
    mapper = ManualInput(
        None, KeyboardInput(), max_delta=env.task.max_delta, target=target,
        rate_limit=env.task.action_rate_limit,
    )  # fmt: skip
    mapper.reset(env.ee_pos())
    target.set(env.ee_pos() + np.array([0.10, 0.0, 0.0]))
    poll_n(mapper, 100, env)
    errors = []

    for _ in range(20):
        poll_n(mapper, 1, env)
        errors.append(float(np.linalg.norm(env.ee_pos() - target.goal)))

    env.close()
    assert max(errors) < 0.005


class ScriptedWindow:
    """Stands in for `ManualWindow`: presses a key at a given control step and at the save prompt."""

    def __init__(self, keyboard: KeyboardInput, presses: dict[int, str], at_prompt: str) -> None:
        self.keyboard, self.presses, self.at_prompt, self.steps = keyboard, presses, at_prompt, 0

    def press(self, key: str) -> None:
        self.keyboard.key_down(key)
        self.keyboard.key_up(key)

    def pump(self) -> bool:
        return True

    def draw(self, left: str, right: str) -> None:
        if "Enter = save" in left:
            self.press(self.at_prompt)
            return

        self.steps += 1

        if self.steps in self.presses:
            self.press(self.presses[self.steps])


class JawCloser:
    """A policy that closes the jaw and holds still."""

    history = 0

    def start(self, obs_history: np.ndarray | None) -> None:
        self.history = len(obs_history)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, 1.0], np.float32)


@pytest.mark.parametrize(("key", "shards"), [("return", 1), ("backspace", 0)])
def test_policy_toggle_and_save_choice(tmp_path: Path, key: str, shards: int) -> None:
    """P hands over and back without ending the episode, and the operator decides what is stored."""
    env = AdamUPickPlaceEnv(new_task(max_steps=30), RAND)
    keyboard = KeyboardInput()
    window = ScriptedWindow(keyboard, {5: "p", 12: "p"}, key)
    agent = JawCloser()
    session = ManualSession(
        env,
        ManualInput(None, keyboard),
        tmp_path,
        False,
        window,
        realtime=False,
        agent=agent,
        ask_save=True,
    )
    session.play(ManualStart("manual_new", 7_000_002, None, None))
    assert agent.history == 5
    assert len(list_shards(tmp_path)) == shards

    if shards:
        episode = read_shard(list_shards(tmp_path)[0])[0][0]
        assert list(episode["agent_id"]) == [3] * 5 + [1] * 7 + [3] * 18
        assert np.all(episode["action"][5:, 3] == 1.0)  # the jaw stays closed after the handback
        assert replay_exact(tmp_path, env.task) == 1


class EnderWindow(ScriptedWindow):
    """Presses E on the third step of every episode and Enter at every save prompt."""

    def draw(self, left: str, right: str) -> None:
        if "Enter = save" in left:
            self.steps = 0
            self.press("return")
            return

        self.steps += 1

        if self.steps == 3:
            self.press("e")


def test_end_key_stores_a_short_episode_and_the_run_stops_at_the_wanted_number(
    tmp_path: Path,
) -> None:
    """E ends an episode before the limit, and `run` stops once enough episodes are stored."""
    env = AdamUPickPlaceEnv(new_task(max_steps=40), RAND)
    keyboard = KeyboardInput()
    window = EnderWindow(keyboard, {}, "return")
    session = ManualSession(
        env, ManualInput(None, keyboard), tmp_path, False, window, realtime=False, ask_save=True
    )
    session.run((ManualStart("manual_new", 7_000_000 + i, None, None) for i in range(5)), 2)
    shards = list_shards(tmp_path)
    assert len(shards) == 2
    assert [read_shard(shard)[0][0]["meta"]["length"] for shard in shards] == [3, 3]
    assert replay_exact(tmp_path, env.task) == 2


def test_success_uses_the_task_tolerance(tmp_path: Path) -> None:
    """A placement inside a 5 mm task tolerance is stored as a success."""
    env = AdamUPickPlaceEnv(replace(new_task(), success_xy_tol=0.005), RAND)
    obs, info = env.reset(seed=7_000_000)
    snapshot = env.get_snapshot()
    recorder = EpisodeRecorder(info)
    action = np.array([0.0, 0.0, 0.0, -1.0], np.float32)
    recorder.add(obs, action, 3)
    obs, reward, _, _, info = env.step(action)
    recorder.after(info, reward)
    session = ManualSession(env, ManualInput(None, KeyboardInput()), tmp_path, False, realtime=False)
    info = {**info, "placed": True, "xy_err_mm": 4.0, "tilt_deg": 0.0}
    start = ManualStart("manual_new", 7_000_000, None, None)
    assert session.finish(start, recorder, snapshot, info) == "saved"
    assert read_shard(list_shards(tmp_path)[0])[0][0]["meta"]["success"]


def test_p_does_nothing_without_a_policy(tmp_path: Path) -> None:
    """With no policy, P neither hands over nor ends or shortens the episode."""
    env = AdamUPickPlaceEnv(new_task(max_steps=10), RAND)
    keyboard = KeyboardInput()
    window = ScriptedWindow(keyboard, {3: "p"}, "return")
    session = ManualSession(
        env, ManualInput(None, keyboard), tmp_path, False, window, realtime=False, ask_save=True
    )
    assert session.play(ManualStart("manual_new", 7_000_000, None, None)) == "saved"
    episode = read_shard(list_shards(tmp_path)[0])[0][0]
    assert list(episode["agent_id"]) == [3] * 10
