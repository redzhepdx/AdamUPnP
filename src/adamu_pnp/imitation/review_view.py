"""Human-only viewer camera of the policy review window, with navigation circles.

The viewer camera is a MuJoCo free camera (`mujoco.MjvCamera`) that the operator moves by mouse
and keyboard. It is rendered by its own `mujoco.Renderer`, so the policy's observation cameras
(the env's renderers, `env.render(name, size)`) are never touched. The circles are scene geoms added
to that renderer's `mjvScene` after `update_scene`; they are not model geoms or sites, so no policy
camera can see them.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from adamu_pnp.sim.env import AdamUPickPlaceEnv

VIEW_SIZE = (480, 640)  # viewer render (height, width) [px]
ORBIT_DEG_PER_PX = 0.4  # mouse orbit speed [deg/px]
ORBIT_DEG_PER_FRAME = 2.0  # keyboard orbit speed while a key is held [deg/frame]
ZOOM_FACTOR = 0.9  # distance factor per wheel click or keyboard zoom frame
PAN_PER_PX = 0.0016  # mouse pan, as a fraction of the camera distance per pixel
MIN_DISTANCE, MAX_DISTANCE = 0.15, 4.0  # camera distance limits [m]
MAX_ELEVATION = 89.0  # |elevation| limit [deg]; +-90 would flip the view up vector
PRESETS = ("front", "top", "side", "target close-up")
SUCCESS_5MM = 0.005  # inner success radius [m]
RING_RGBA = {
    "5mm": (0.1, 0.9, 0.2, 1.0),
    "15mm": (1.0, 0.85, 0.1, 1.0),
    "nut": (1.0, 0.3, 0.2, 1.0),
}
MARKER_RGBA = {
    "goal": (1.0, 0.1, 0.9, 1.0),
    "hand": (0.2, 0.8, 1.0, 1.0),
    "target": (0.1, 0.9, 0.2, 1.0),
}
RING_SEGMENTS = 48
NUT_RING_RADIUS = 0.018  # ring round the nut xy [m]
LINE_WIDTH = 0.002  # ring and marker line radius at 1 m camera distance [m]


def raise_offscreen(model: mujoco.MjModel, size: tuple[int, int]) -> None:
    """Make the model's offscreen buffer at least `size`, so a larger `mujoco.Renderer` can be built.

    Args:
        model: Model whose `vis.global_` buffer size is raised (never lowered).
        size: Image (height, width) [px].
    """
    vis = model.vis.global_
    vis.offheight, vis.offwidth = max(vis.offheight, size[0]), max(vis.offwidth, size[1])


@dataclass
class ViewMarkers:
    """World positions the viewer overlay draws (all on the table plane except the hand)."""

    target_xy: np.ndarray  # (2,) target centre [m]
    success_tol: float  # outer success radius [m]
    table_z: float  # height of the target marker plane [m]
    hand: np.ndarray  # (3,) gripper position [m]
    goal_xy: np.ndarray  # (2,) executed hand goal, xy [m]
    nut_xy: np.ndarray  # (2,) nut centre [m]


def view_markers(env: AdamUPickPlaceEnv, goal: np.ndarray | None) -> ViewMarkers:
    """Overlay positions of the env's current state.

    Args:
        env: Env whose data holds the state to draw.
        goal: (3,) hand goal the last step executed [m]; None uses the hand position.
    """
    hand = env.ee_pos()
    target_z = float(env.data.xpos[env.model.body("target").id][2])
    return ViewMarkers(
        np.array(env.target_xy, dtype=np.float64), float(env.task.success_xy_tol), target_z + 0.002,
        np.array(hand, dtype=np.float64), np.array(hand if goal is None else goal)[:2],
        np.array(env.nut_pos(), dtype=np.float64)[:2],
    )  # fmt: skip


class ViewerCamera:
    """Orbit / pan / zoom state of the free camera, with a few preset views."""

    def __init__(self, env: AdamUPickPlaceEnv) -> None:
        """Start on the `front` preset of `env`'s scene.

        Args:
            env: Env whose "front" camera and target define the presets.
        """
        self.presets = self._presets(env)
        self.preset = 0
        self.lookat = np.zeros(3)
        self.distance, self.azimuth, self.elevation = 1.0, 0.0, -30.0
        self.free = False  # moved off the preset since it was applied
        self.apply_preset(0)

    @staticmethod
    def _presets(env: AdamUPickPlaceEnv) -> list[dict[str, float | np.ndarray]]:
        """Camera parameters of each name in `PRESETS`.

        Args:
            env: Env after a reset (its data holds the front camera pose).
        """
        index = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        position = env.data.cam_xpos[index]
        backward = env.data.cam_xmat[index].reshape(3, 3)[:, 2]
        forward = -backward
        center = np.array(
            [*env.task.target_center, float(env.data.xpos[env.model.body("target").id][2])]
        )
        distance = float(np.linalg.norm(center - position))
        azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
        elevation = float(np.degrees(np.arcsin(forward[2])))
        front = {"lookat": center, "distance": distance, "azimuth": azimuth, "elevation": elevation}
        return [
            front,
            {**front, "elevation": -MAX_ELEVATION, "distance": 0.9},
            {**front, "azimuth": azimuth + 90.0, "elevation": -20.0},
            {**front, "distance": 0.45, "elevation": -35.0},
        ]  # fmt: skip

    def apply_preset(self, index: int) -> None:
        """Jump to one preset.

        Args:
            index: Position in `PRESETS`.
        """
        self.preset = index % len(PRESETS)
        view = self.presets[self.preset]
        self.lookat = np.array(view["lookat"], dtype=np.float64)
        self.distance, self.azimuth = float(view["distance"]), float(view["azimuth"])
        self.elevation = float(view["elevation"])
        self.free = False

    def cycle_preset(self) -> None:
        """Next preset; the cycle returns to the default front view."""
        self.apply_preset(self.preset + 1)

    def orbit(self, d_azimuth: float, d_elevation: float) -> None:
        """Rotate round the look-at point.

        Args:
            d_azimuth: Azimuth change [deg], positive turns the view counter-clockwise from above.
            d_elevation: Elevation change [deg], positive looks more upward.
        """
        self.free = self.free or bool(d_azimuth or d_elevation)
        self.azimuth = (self.azimuth + d_azimuth + 180.0) % 360.0 - 180.0
        self.elevation = float(np.clip(self.elevation + d_elevation, -MAX_ELEVATION, MAX_ELEVATION))

    def pan(self, dx: float, dy: float) -> None:
        """Slide the look-at point in the image plane.

        Args:
            dx: Pixels dragged to the right (the scene follows the mouse).
            dy: Pixels dragged down.
        """
        self.free = self.free or bool(dx or dy)
        azimuth, elevation = np.radians(self.azimuth), np.radians(self.elevation)
        forward = np.array([
            np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)
        ])  # fmt: skip
        right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        up = np.cross(right, forward)
        self.lookat = self.lookat + self.distance * PAN_PER_PX * (-dx * right + dy * up)

    def zoom(self, clicks: float) -> None:
        """Move the camera towards (positive) or away from the look-at point.

        Args:
            clicks: Wheel clicks; each scales the distance by `ZOOM_FACTOR`.
        """
        self.free = self.free or bool(clicks)
        self.distance = float(
            np.clip(self.distance * ZOOM_FACTOR**clicks, MIN_DISTANCE, MAX_DISTANCE)
        )

    def mjv_camera(self) -> mujoco.MjvCamera:
        """The state as a MuJoCo free camera."""
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self.lookat
        camera.distance, camera.azimuth, camera.elevation = (
            self.distance, self.azimuth, self.elevation,
        )  # fmt: skip
        return camera

    def label(self) -> str:
        """Short status text of the view; "free" once it has moved off its preset."""
        name = "free" if self.free else PRESETS[self.preset]
        return (
            f"view {name}  az {self.azimuth:.0f}  el {self.elevation:.0f}"
            f"  dist {self.distance:.2f} m"
        )


class ViewerRenderer:
    """Renders the free camera of the env's current state, with the circle overlay."""

    def __init__(self, env: AdamUPickPlaceEnv, size: tuple[int, int] = VIEW_SIZE) -> None:
        """Create the camera state; the GL renderer is built at the first render.

        Args:
            env: Env to draw (its model is shared, the policy renderers stay the env's own).
            size: Image (height, width) [px]; the model's offscreen buffer is raised to fit it.
        """
        self.model, self.size = env.model, size
        raise_offscreen(env.model, size)
        self.camera = ViewerCamera(env)
        self.overlay = True
        self.renderer: mujoco.Renderer | None = None

    def render(self, env: AdamUPickPlaceEnv, goal: np.ndarray | None) -> np.ndarray:
        """RGB image (H, W, 3) uint8 of the env's current state from the free camera.

        Args:
            env: Env whose data holds the state to draw.
            goal: (3,) hand goal of the last executed step [m]; None draws it at the hand.
        """

        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, *self.size)

        self.renderer.update_scene(env.data, camera=self.camera.mjv_camera())

        if self.overlay:
            self._add_markers(self.renderer.scene, view_markers(env, goal))

        return self.renderer.render().copy()

    def close(self) -> None:
        """Release the GL renderer."""

        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _add_markers(self, scene: mujoco.MjvScene, markers: ViewMarkers) -> None:
        """Append the circles and markers to the viewer's scene (not to the model).

        Args:
            scene: Scene of the viewer renderer, after `update_scene`.
            markers: Positions to draw.
        """
        width = LINE_WIDTH * max(self.camera.distance, 0.3)
        z = markers.table_z
        target = np.array([*markers.target_xy, z])
        goal = np.array([*markers.goal_xy, z])
        hand_floor = np.array([*markers.hand[:2], z])
        nut = np.array([*markers.nut_xy, z])
        self._add_ring(scene, target, SUCCESS_5MM, width, RING_RGBA["5mm"])
        self._add_ring(scene, target, markers.success_tol, width, RING_RGBA["15mm"])
        self._add_ring(scene, nut, NUT_RING_RADIUS, width, RING_RGBA["nut"])
        self._add_ring(scene, goal, 0.006, width * 1.5, MARKER_RGBA["goal"])
        self._add_ring(scene, hand_floor, 0.003, width * 1.5, MARKER_RGBA["hand"])
        self._add_line(scene, hand_floor, markers.hand, width * 0.6, MARKER_RGBA["hand"])
        self._add_line(
            scene, target - [0.004, 0, 0], target + [0.004, 0, 0], width, MARKER_RGBA["target"]
        )
        self._add_line(
            scene, target - [0, 0.004, 0], target + [0, 0.004, 0], width, MARKER_RGBA["target"]
        )

    @staticmethod
    def _add_line(
        scene: mujoco.MjvScene, start: np.ndarray, end: np.ndarray, width: float,
        rgba: tuple[float, float, float, float],
    ) -> None:  # fmt: skip
        """One capsule between two world points.

        Args:
            scene: Scene to add to.
            start: (3,) first end [m].
            end: (3,) second end [m].
            width: Capsule radius [m].
            rgba: Colour.
        """

        if scene.ngeom >= scene.maxgeom:
            return

        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
            np.array(rgba, dtype=np.float32),
        )  # fmt: skip
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width, start, end)
        geom.emission = 1.0
        scene.ngeom += 1

    def _add_ring(
        self, scene: mujoco.MjvScene, center: np.ndarray, radius: float, width: float,
        rgba: tuple[float, float, float, float],
    ) -> None:  # fmt: skip
        """A horizontal circle of capsules.

        Args:
            scene: Scene to add to.
            center: (3,) circle centre [m].
            radius: Circle radius [m].
            width: Capsule radius [m].
            rgba: Colour.
        """
        angles = np.linspace(0.0, 2.0 * np.pi, RING_SEGMENTS + 1)
        points = center + radius * np.stack(
            [np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1
        )

        for start, end in zip(points[:-1], points[1:]):
            self._add_line(scene, start, end, width, rgba)
