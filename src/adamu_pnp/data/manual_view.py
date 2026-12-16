"""Own window for hand-driven demos: a pygame window that shows MuJoCo offscreen renders.

The MuJoCo passive viewer binds W, S, R, Space, Backspace, = and - to its own actions and cannot
switch them off, so those keys clash with the teleop map. This window owns every key. It renders
with `mujoco.Renderer` (read-only on `env.data`, so physics and recordings are unaffected): a large
third-person view plus the dataset cameras, a status overlay and the key help. In mouse mode it also
draws the hand and goal circles on the third-person view (a `PinholeView` projects world points) and
turns left-drag on a circle into goal moves via ray-plane intersection.

GL backend: on an X11 display, EGL contexts fail with BadAccess once SDL has opened its window, so
the runner sets MUJOCO_GL=glfw before mujoco loads (GLFW makes its own hidden window). Under
SDL_VIDEODRIVER=dummy (tests) the default EGL works.
"""

import textwrap
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pygame

from adamu_pnp.data.manual import KEYBOARD_HELP, GoalTarget, KeyboardInput
from adamu_pnp.sim.env import AdamUPickPlaceEnv
from adamu_pnp.sim.scene import TABLE_TOP_Z

MAIN_SIZE = (720, 960)  # third-person pane (height, width) [px]
PANES = ("top", "wrist")  # dataset cameras, stacked right of the main pane
PANE_SIZE = (240, 320)  # (height, width) [px]
WHEEL_ZOOM = 0.9  # distance factor per wheel notch
DRAG_GAIN = 0.3  # degrees per pixel of mouse drag
GRAB_PX = 36  # a left press this close to the hand or goal circle starts a goal drag [px]
HEIGHT_STEP = 0.01  # goal height change per wheel notch while dragging [m]
HAND_COLOR, GOAL_COLOR, CLIPPED_COLOR = (0, 230, 255), (255, 160, 0), (255, 50, 50)
PYGAME_KEY_NAMES = {
    "left shift": "shift", "right shift": "shift", "[+]": "=", "[-]": "-", "+": "=", "_": "-",
}  # fmt: skip


def key_name(key: int) -> str:
    """Canonical name of a pygame key code (see `KeyboardInput`).

    Args:
        key: `event.key` of a pygame KEYDOWN / KEYUP event.
    """
    name = pygame.key.name(key)
    return PYGAME_KEY_NAMES.get(name, name)


class PinholeView:
    """A pinhole camera: world point <-> pixel, for the overlay and for the mouse ray."""

    def __init__(
        self,
        pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        forward: np.ndarray,
        fovy_deg: float,
        size: tuple[int, int],
    ) -> None:
        """Store the camera frame.

        Args:
            pos: (3,) camera position in the world [m].
            right: (3,) unit vector of image +x in the world.
            up: (3,) unit vector of image up in the world.
            forward: (3,) unit viewing direction in the world.
            fovy_deg: Vertical field of view [deg].
            size: Image (height, width) [px].
        """
        self.pos, self.right, self.up, self.forward = pos, right, up, forward
        self.size = size
        self.focal = (size[0] / 2.0) / np.tan(np.radians(fovy_deg) / 2.0)  # focal length [px]

    @classmethod
    def free(cls, cam: mujoco.MjvCamera, fovy_deg: float, size: tuple[int, int]) -> "PinholeView":
        """The view of a MuJoCo free camera (lookat, distance, azimuth, elevation).

        Args:
            cam: The free camera.
            fovy_deg: Vertical field of view of the free camera, model.vis.global_.fovy [deg].
            size: Image (height, width) [px].
        """
        az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.array([np.sin(az), -np.cos(az), 0.0])  # horizontal, to the right of the view
        return cls(
            cam.lookat - cam.distance * forward,
            right,
            np.cross(right, forward),
            forward,
            fovy_deg,
            size,
        )

    @classmethod
    def fixed(cls, env: AdamUPickPlaceEnv, name: str, size: tuple[int, int]) -> "PinholeView":
        """The view of a named model camera in the env's current state.

        Args:
            env: The env (its data holds the camera pose).
            name: Camera name, e.g. "top".
            size: Image (height, width) [px] the camera is rendered at.
        """
        index = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        axes = env.data.cam_xmat[index].reshape(3, 3)  # columns: right, up, backward
        return cls(
            env.data.cam_xpos[index].copy(),
            axes[:, 0],
            axes[:, 1],
            -axes[:, 2],
            float(env.model.cam_fovy[index]),
            size,
        )

    def project(self, point: np.ndarray) -> tuple[float, float] | None:
        """Pixel (x, y) of a world point, or None if it is behind the camera.

        Args:
            point: (3,) world point [m].
        """
        rel = np.asarray(point, dtype=np.float64) - self.pos
        depth = float(rel @ self.forward)

        if depth <= 1e-6:
            return None

        height, width = self.size
        return (
            width / 2.0 + self.focal * float(rel @ self.right) / depth,
            height / 2.0 - self.focal * float(rel @ self.up) / depth,
        )

    def hit_plane(self, pixel: tuple[float, float], z: float) -> np.ndarray | None:
        """Where the ray through a pixel meets the horizontal plane at height `z`.

        Args:
            pixel: Image (x, y) [px].
            z: Plane height [m].

        Returns:
            (3,) world point, or None if the ray is parallel to the plane or points away from it.
        """
        height, width = self.size
        direction = (
            self.forward
            + self.right * (pixel[0] - width / 2.0) / self.focal
            - self.up * (pixel[1] - height / 2.0) / self.focal
        )

        if abs(direction[2]) < 1e-9:
            return None

        along = (z - self.pos[2]) / direction[2]
        return self.pos + along * direction if along > 0 else None


class ManualWindow:
    """A pygame window: third-person view, two camera panes, status text, key events in."""

    def __init__(
        self,
        env: AdamUPickPlaceEnv,
        keyboard: KeyboardInput,
        camera: dict[str, Any],
        help_text: str = KEYBOARD_HELP,
        target: GoalTarget | None = None,
    ) -> None:
        """Open the window and the offscreen renderer.

        Args:
            env: The env to draw (only read).
            keyboard: Receives every key down / up event of the window.
            camera: Third-person view: azimuth, elevation, distance [deg, deg, m] and lookat (3,).
            help_text: Key help drawn under the camera panes.
            target: Mouse-mode goal. When set, a left drag on the hand or goal circle moves it and
                right / middle drag rotates the camera; when None, left drag rotates the camera.
        """
        self.env, self.keyboard, self.help_text = env, keyboard, help_text
        self.camera, self.target = camera, target
        self.quit, self.rotating, self.grab = False, False, None
        pygame.init()
        height, width = MAIN_SIZE
        pane_h, pane_w = PANE_SIZE
        self.screen = pygame.Surface((width + pane_w, height))  # the frame, composed on the CPU
        # Plain display surface: the _sdl2 texture path showed a black window on X11 (mutter) while
        # MuJoCo's GLFW context lives in the same process.
        self.window = pygame.display.set_mode(self.screen.get_size())
        pygame.display.set_caption("Manual collection")
        self.font = pygame.font.Font(None, 26)
        self.small = pygame.font.Font(None, 20)
        vis = env.model.vis.global_  # the offscreen buffer must hold the main pane
        vis.offheight, vis.offwidth = max(vis.offheight, height), max(vis.offwidth, width)
        self.renderer = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.reset_camera()
        self.pane_h = pane_h
        self.fovy = float(env.model.vis.global_.fovy)

    def main_view(self) -> PinholeView:
        """The current third-person view as a pinhole camera."""
        return PinholeView.free(self.cam, self.fovy, MAIN_SIZE)

    def start_grab(self, pixel: tuple[float, float]) -> None:
        """Begin a goal drag if the press is near the hand or goal circle.

        A press on the hand circle first puts the goal on the hand. The grab offset keeps the goal
        from jumping to the cursor.

        Args:
            pixel: Mouse position in the window [px].
        """
        view, target = self.main_view(), self.target
        hand, goal = view.project(self.env.ee_pos()), view.project(target.goal)
        near = [
            (np.hypot(pixel[0] - p[0], pixel[1] - p[1]), name)
            for name, p in (("hand", hand), ("goal", goal))
            if p is not None
        ]

        if not near:
            return

        distance, name = min(near)

        if distance > GRAB_PX:
            return

        if name == "hand":
            target.set(self.env.ee_pos())

        hit = view.hit_plane(pixel, float(target.goal[2]))

        if hit is not None:
            self.grab = target.goal[:2] - hit[:2]

    def drag_goal(self, pixel: tuple[float, float]) -> None:
        """Move the goal in the horizontal plane at its height to where the mouse ray lands.

        Args:
            pixel: Mouse position in the window [px].
        """
        hit = self.main_view().hit_plane(pixel, float(self.target.goal[2]))

        if hit is not None:
            self.target.set(np.array([*(hit[:2] + self.grab), self.target.goal[2]]))

    def reset_camera(self) -> None:
        """Back to the configured third-person view."""
        cam = self.cam
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation = self.camera["azimuth"], self.camera["elevation"]
        cam.distance = self.camera["distance"]
        cam.lookat[:] = list(self.camera["lookat"])

    def pump(self) -> bool:
        """Handle window events: keys into the keyboard, mouse into the camera.

        Returns:
            False once the operator asked to quit (Esc or the window close button).
        """

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self.quit = True
            elif event.type == pygame.KEYDOWN:
                self.keyboard.key_down(key_name(event.key))
            elif event.type == pygame.KEYUP:
                self.keyboard.key_up(key_name(event.key))
            elif event.type == pygame.WINDOWFOCUSLOST:
                self.keyboard.release_all()  # the key-up goes to another window
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self.mouse_down(event)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.grab = None

                if event.button in self.rotate_buttons():
                    self.rotating = False
            elif event.type == pygame.MOUSEMOTION:
                if self.grab is not None:
                    self.drag_goal(event.pos)
                elif self.rotating:
                    self.cam.azimuth -= event.rel[0] * DRAG_GAIN
                    self.cam.elevation = float(
                        np.clip(self.cam.elevation - event.rel[1] * DRAG_GAIN, -89.0, 89.0)
                    )
            elif event.type == pygame.MOUSEWHEEL:
                if self.grab is not None:  # wheel while dragging = goal height
                    self.target.set(self.target.goal + np.array([0.0, 0.0, HEIGHT_STEP * event.y]))
                else:
                    self.cam.distance *= WHEEL_ZOOM**event.y

        return not self.quit

    def rotate_buttons(self) -> tuple[int, ...]:
        """Mouse buttons that rotate the camera: right / middle with a goal, left without."""
        return (1,) if self.target is None else (2, 3)

    def mouse_down(self, event: pygame.event.Event) -> None:
        """A mouse button went down: start a camera rotation or a goal drag.

        Args:
            event: The MOUSEBUTTONDOWN event.
        """

        if event.button in self.rotate_buttons():
            self.rotating = True
        elif event.button == 1 and self.target is not None and event.pos[0] < MAIN_SIZE[1]:
            self.start_grab(event.pos)

    def draw_overlay(self) -> None:
        """Draw the hand circle, the goal circle, the hand-goal line, the drop line and shadow.

        Everything stays on the third-person pane: the dataset camera panes show exactly what the
        cameras see.
        """
        view, target = self.main_view(), self.target
        hand, goal = view.project(self.env.ee_pos()), view.project(target.goal)
        floor = view.project(np.array([*target.goal[:2], TABLE_TOP_Z]))
        goal_color = CLIPPED_COLOR if target.clipped.any() else GOAL_COLOR

        if hand is not None and goal is not None:
            pygame.draw.line(self.screen, (255, 255, 255), hand, goal, 1)

        if goal is not None and floor is not None:
            pygame.draw.line(self.screen, goal_color, goal, floor, 1)  # drop line: depth cue
            pygame.draw.ellipse(
                self.screen, (10, 10, 10), (floor[0] - 7, floor[1] - 3, 14, 6)
            )  # shadow dot

        if goal is not None:
            pygame.draw.circle(self.screen, goal_color, goal, 12, 3)

        if hand is not None:
            pygame.draw.circle(self.screen, HAND_COLOR, hand, 14, 3)
            pygame.draw.circle(self.screen, HAND_COLOR, hand, 2)

        if target.clipped.any():
            axes = "".join(a for a, c in zip("xyz", target.clipped) if c)
            self.text(f"goal clipped to workspace ({axes})", (10, MAIN_SIZE[0] - 28), self.font)

    def draw(self, left: str, right: str) -> None:
        """Render the three views and the overlay, and show them.

        Args:
            left: Status text, one line per row, top left of the main pane.
            right: Counter text, top right of the main pane.
        """
        self.renderer.update_scene(self.env.data, camera=self.cam)
        self.blit(self.renderer.render(), (0, 0))
        main_w = MAIN_SIZE[1]

        for row, name in enumerate(PANES):
            self.blit(self.env.render(name, PANE_SIZE), (main_w, row * self.pane_h))

        if self.target is not None:
            self.screen.set_clip(pygame.Rect(0, 0, main_w, MAIN_SIZE[0]))
            self.draw_overlay()
            self.screen.set_clip(None)

        self.screen.fill(
            (20, 20, 20), (main_w, len(PANES) * self.pane_h, PANE_SIZE[1], MAIN_SIZE[0])
        )
        self.text(left, (10, 8), self.font)
        self.text(right, (main_w - 170, 8), self.font)
        self.text(self.help_wrapped(), (main_w + 8, len(PANES) * self.pane_h + 8), self.small)
        self.window.blit(self.screen, (0, 0))
        pygame.display.flip()

    def blit(self, image: np.ndarray, position: tuple[int, int]) -> None:
        """Draw an (H, W, 3) uint8 image at `position`.

        Args:
            image: RGB image.
            position: Top-left pixel (x, y).
        """
        height, width = image.shape[:2]  # frombuffer shares the bytes: far faster than surfarray
        self.screen.blit(
            pygame.image.frombuffer(np.ascontiguousarray(image).tobytes(), (width, height), "RGB"),
            position,
        )

    def text(self, text: str, position: tuple[int, int], font: pygame.font.Font) -> None:
        """Draw multi-line text with a dark outline so it reads on any background.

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

    def help_wrapped(self) -> str:
        """The key help broken into lines that fit the right column."""
        lines = textwrap.wrap(self.help_text, width=36)
        camera = (
            "right / middle drag = camera" if self.target is not None else "drag / wheel = camera"
        )
        return "\n".join([*lines, f"Esc quit; {camera}"])

    def screenshot(self, path: Path) -> None:
        """Save the window surface as an image.

        Args:
            path: Output file (.png).
        """
        pygame.image.save(self.screen, str(path))

    def close(self) -> None:
        """Release the renderer and the window."""
        self.renderer.close()
        pygame.quit()
