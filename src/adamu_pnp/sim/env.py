"""Gymnasium env: the ADAM-U right arm picks a hex nut from a table and places it at a target."""

import copy
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must be set before mujoco loads

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation

from adamu_pnp.sim.kinematics import ArmIK
from adamu_pnp.sim.randomization import Randomization, sample_episode_params
from adamu_pnp.sim.scene import (
    JAW_CLOSED,
    JAW_JOINTS,
    NUT_HALF_H,
    RIGHT_ARM,
    TABLE_TOP_Z,
    WAIST_LEAN,
    build_model,
)
from adamu_pnp.sim.task import TaskConfig

# Layout of the 31-d privileged state vector. prev_action (the previous executed action, after the
# rate limiter and before noise; zeros at reset) is the last 4 entries, so a policy can keep its
# actions smooth.
STATE_LAYOUT = {
    "arm_qpos": slice(0, 7),
    "arm_qvel": slice(7, 14),
    "ee_pos": slice(14, 17),
    "jaw": slice(17, 18),
    "nut_pos": slice(18, 21),
    "nut_quat": slice(21, 25),
    "target_xy": slice(25, 27),
    "prev_action": slice(27, 31),
}
STATE_DIM = 31
SNAPSHOT_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION  # time, qpos, qvel, act, ctrl, mocap, warmstart
NUT_CORNER_RADIUS = 0.0127  # half of the 25.4 mm across-corners width [m]
NUT_APOTHEM = NUT_CORNER_RADIUS * float(
    np.cos(np.radians(30.0))
)  # centre height standing on a side face
# Success bonus per reward type, paid on the step success becomes true.
SUCCESS_BONUS = {"sparse": 1.0, "dense": 2000.0, "precise": 4000.0}
# Named parts of the dense reward (see `_dense_terms`); "edge" is the edge-rule and edge-shaping
# extras, "other" the whole reward of the sparse and precise modes. Scripted retreat steps pay "success" only.
REWARD_TERMS = (
    "reach",
    "jaw",
    "grasp",
    "lift",
    "transport",
    "time",
    "placed",
    "action",
    "smooth",
    "hold",
    "nut_speed",
    "success",
    "edge",
    "other",
)


class AdamUPickPlaceEnv(gym.Env):
    """Right-arm pick-and-place with a 4-d action: end-effector delta xyz and a jaw command.

    Observation: the 31-d privileged state (STATE_LAYOUT). With `cameras`, a dict
    {"state": (31,), "<camera>": (H, W, 3) uint8, ...}.

    Placed now (`is_placed_now`): true nut xy within task.success_xy_tol of the target, height
    within task.success_z_tol of resting on the table, jaw open, nut at rest, lifted >=
    success_min_lift at some point, and flat (tilt <= success_max_tilt_deg; either hex face may
    point down). With task.success_any_resting_pose the flat and rest-height checks are replaced by
    "lowest point of the nut within success_z_tol of the table" (any resting pose counts).
    Success (`is_success`), first rule that applies:
      autoretreat   the first placed-now step starts a scripted retreat (see TaskConfig); success is
                    latched true at its end if the nut stayed within tolerance and flat throughout
                    and is placed now with the hand >= success_retreat_height above it.
      v2            (success_hold_steps > 0) placed now for that many consecutive steps, then the
                    pinch point >= success_retreat_height above the nut with the jaw open.
      v1            placed now.

    Action path: policy output -> clip to [-1, 1] -> rate limiter (task.action_rate_limit, xyz) ->
    executed action (float32; obs prev-action slot, metrics, info["executed_action"]) -> action
    noise -> applied action (info["applied_action"]). During the scripted retreat the policy's
    action is ignored and the script's target goes through the same limiter; info["scripted"] marks
    those steps and info["script_next"] says the next step is scripted.

    Episode metrics (info["episode_metrics"] at the end of an episode; the same flags are in
    every step's info):
      grasped       nut held between both jaw pads (pad contacts) while >= grasp_min_lift above rest.
      carried       while held after a grasp, nut centre came within carry_xy_radius of the target in xy.
      dropped       grasp lost while the nut is > drop_min_height above rest and farther than
                    carry_xy_radius from the target, or the nut fell off the table.
      placed        is_success() was true (the episode ends there).
      hand_lift_started  the scripted retreat began (placed now at task tolerance once).
      hold_count    consecutive placed-now steps at the end.
      hand_move_change, largest_move_change, gripper_open_close_count
                    mean ||da_xyz|| and max |da_xyz| per dim of the executed action over policy
                    steps 2.. (scripted steps excluded), and jaw sign changes on policy steps.
      speed_capped_share  share of policy steps where the rate limiter changed the xyz command.
      left_flipped  final tilt > success_max_tilt_deg.
      xy_err_mm, tilt_deg  final true xy error to the target and tilt from flat [deg].
      episode_len, mean_action_change  steps taken (scripted included) and mean ||a_t - a_{t-1}||
                    of the executed action over policy steps (a_{-1} = 0).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        task: TaskConfig | None = None,
        randomization: Randomization | None = None,
        cameras: tuple[str, ...] | list[str] = (),
        image_size: int = 224,
        deterministic_render: bool = False,
    ) -> None:
        """Build the scene and the IK solver.

        Args:
            task: Task definition; defaults to TaskConfig().
            randomization: Per-episode perturbation ranges; defaults to none.
            cameras: Cameras rendered into the observation ("front", "top", "wrist"). Empty = state only.
            image_size: Side of the square camera images [px].
            deterministic_render: Turn off the offscreen multisampling. With it on, the same
                physics state can render a pixel one grey level apart from one call to the next
                (the GPU resolves samples in a varying order), so a closed-loop policy run is not
                repeatable. Off removes that noise but also the antialiasing the training frames have.
        """
        self.task = task or TaskConfig()
        self.randomization = randomization or Randomization()
        self.cameras = list(cameras)
        self.image_size = image_size
        self.model = build_model()

        if deterministic_render:
            self.model.vis.quality.offsamples = 0

        self.data = mujoco.MjData(self.model)
        self.ik = ArmIK(self.model)
        self.n_substeps = int(round(1.0 / self.task.ctrl_hz / self.model.opt.timestep))
        model = self.model
        self._arm_actuators = np.array([model.actuator(n).id for n in RIGHT_ARM])
        self._jaw_actuators = np.array([model.actuator(n).id for n in JAW_JOINTS])
        self._jaw_qpos_idx = np.array([model.jnt_qposadr[model.joint(n).id] for n in JAW_JOINTS])
        self._nut_qpos_idx = model.jnt_qposadr[model.joint("nut_free").id]
        self._nut_qvel_idx = model.jnt_dofadr[model.joint("nut_free").id]
        self._nut_body = model.body("nut").id
        self._nut_geom = model.geom("nut_col").id
        self._pad_geoms = [model.geom(n + "_pad").id for n in JAW_JOINTS]
        self._ee_site = model.site("ee").id
        self._target_mocap = model.body_mocapid[model.body("target").id]
        self._hand_down = np.eye(3)  # fixed hand orientation: pointing down, jaw axis along world x
        self._style_target_marker()
        self._ee_low, self._ee_high = np.array(self.task.ee_low), np.array(self.task.ee_high)
        # Nominal physics values, so each episode's scales apply to the original model.
        self._nominal = {
            "nut_mass": float(model.body_mass[self._nut_body]),
            "nut_inertia": model.body_inertia[self._nut_body].copy(),
            "nut_friction": model.geom_friction[self._nut_geom].copy(),
            "pad_friction": model.geom_friction[self._pad_geoms].copy(),
            "arm_gain": model.actuator_gainprm[self._arm_actuators, 0].copy(),
            "arm_bias": model.actuator_biasprm[self._arm_actuators, 1:3].copy(),
        }

        self.action_space = spaces.Box(
            -1.0, 1.0, (4,), np.float32
        )  # [dx, dy, dz, jaw]; jaw -1 open, +1 closed
        state_space = spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32)

        if self.cameras:
            image_space = spaces.Box(0, 255, (image_size, image_size, 3), np.uint8)
            self.observation_space = spaces.Dict(
                {"state": state_space, **{c: image_space for c in self.cameras}}
            )
        else:
            self.observation_space = state_space

        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._ready_qpos = None
        self._step_count = 0
        self._budget_start = 0  # _step_count at which this episode's time limit starts counting
        self._peak_lift = 0.0
        self._reward_terms: dict[str, float] = {}
        self._reward_peak_lift = (
            0.0  # peak of nut_lift(): the transport gate, equal for any start pose
        )
        self._prev_action = np.zeros(4)
        self._last_goal = None
        self._metrics = self._fresh_metrics()
        self._edge_shaping_on = False
        self._prev_tilt = 0.0
        self._edge_resolved = False  # the edge-standing nut has lain flat (topple judged)
        self._edge_start_xy = np.zeros(2)
        self._push_phi = 0.0
        self.start_layout: dict[str, Any] = {}
        self.episode_params: dict[str, float] = {}
        self.target_xy = np.array(self.task.target_center)

    # ------------------------------------------------------------------ state readers
    def _style_target_marker(self) -> None:
        """Apply the task's marker radius / colour and table colour where they differ from the scene's.

        The disc never collides (contype = conaffinity = 0) and a geom colour has no physics, so only
        the look changes.
        """
        geom = self.model.geom("target_vis").id
        radius = float(self.task.target_radius)
        rgba = np.asarray(self.task.target_rgba, dtype=np.float64)

        if radius != float(self.model.geom_size[geom, 0]):
            self.model.geom_size[geom, 0] = radius

        if not np.array_equal(rgba.astype(np.float32), self.model.geom_rgba[geom]):
            self.model.geom_rgba[geom] = rgba

        self.model.geom_rgba[self.model.geom("table_top").id] = self.task.table_rgba

    def ee_pos(self) -> np.ndarray:
        """(3,) pinch-point position in the world frame."""
        return self.data.site_xpos[self._ee_site].copy()

    def jaw_travel(self) -> float:
        """Mean slide travel of the two pads [m]; 0 = fully open."""
        return float(self.data.qpos[self._jaw_qpos_idx].mean())

    def nut_pos(self) -> np.ndarray:
        """(3,) true nut centre (not the biased observation)."""
        return self.data.qpos[self._nut_qpos_idx : self._nut_qpos_idx + 3].copy()

    def nut_quat(self) -> np.ndarray:
        """(4,) nut orientation, wxyz."""
        return self.data.qpos[self._nut_qpos_idx + 3 : self._nut_qpos_idx + 7].copy()

    def nut_lift(self) -> float:
        """Nut centre height above the height it has when resting on the table in its current pose [m].

        The resting centre height runs from NUT_HALF_H (lying on a hex face) to NUT_APOTHEM
        (standing on a side face) with the tilt, so a standing and a flat nut read 0 at rest and
        the same number at the same height above the table.
        """
        theta = np.radians(self.tilt_deg())
        rest = NUT_HALF_H * np.cos(theta) + NUT_APOTHEM * np.sin(theta)
        return float(self.nut_pos()[2] - TABLE_TOP_Z - rest)

    def nut_axis_z(self) -> float:
        """World z component of the nut's hole axis: +-1 lying on a hex face, 0 standing on a side."""
        return float(self.data.xmat[self._nut_body].reshape(3, 3)[2, 2])

    def tilt_deg(self) -> float:
        """Angle [deg] between the nut axis and vertical, 0..90; 0 = flat on either hex face."""
        return float(np.degrees(np.arccos(np.clip(abs(self.nut_axis_z()), 0.0, 1.0))))

    def is_flat(self) -> bool:
        """Tilt within task.success_max_tilt_deg (upside-down flat counts as flat)."""
        return self.tilt_deg() <= self.task.success_max_tilt_deg

    def xy_err(self) -> float:
        """True nut xy distance to the target [m]."""
        return float(np.linalg.norm(self.nut_pos()[:2] - self.target_xy))

    def pads_hold_nut(self) -> bool:
        """Both jaw pads are in contact with the nut."""
        touching = set()
        data = self.data

        for i in range(data.ncon):
            pair = (data.contact[i].geom1, data.contact[i].geom2)

            if self._nut_geom in pair:
                touching.update(pair)

        return all(pad in touching for pad in self._pad_geoms)

    def nut_touched_by_robot(self) -> bool:
        """Any robot geom (hand, finger, pad) is in contact with the nut; table and world do not count."""
        data, model = self.data, self.model
        table_body = model.body("table").id

        for i in range(data.ncon):
            pair = (data.contact[i].geom1, data.contact[i].geom2)

            if self._nut_geom not in pair:
                continue

            other = pair[0] if pair[1] == self._nut_geom else pair[1]

            if model.geom_bodyid[other] not in (0, table_body, self._nut_body):
                return True

        return False

    def nut_touches_table(self) -> bool:
        """The nut's lowest point is within task.wrong_drop_rest_tol of the table, or it touches the table."""

        if self._nut_clearance() <= self.task.wrong_drop_rest_tol:
            return True

        data = self.data
        table_body = self.model.body("table").id

        for i in range(data.ncon):
            pair = (data.contact[i].geom1, data.contact[i].geom2)

            if self._nut_geom not in pair:
                continue

            other = pair[0] if pair[1] == self._nut_geom else pair[1]

            if self.model.geom_bodyid[other] == table_body:
                return True

        return False

    def nut_speed(self) -> float:
        """Linear speed of the nut [m/s]."""
        return float(np.linalg.norm(self.data.qvel[self._nut_qvel_idx : self._nut_qvel_idx + 3]))

    def nut_ang_speed(self) -> float:
        """Angular speed of the nut [rad/s]."""
        return float(np.linalg.norm(self.data.qvel[self._nut_qvel_idx + 3 : self._nut_qvel_idx + 6]))

    def _state(self) -> np.ndarray:
        """The 31-d observation vector; the nut position carries this episode's perception bias."""
        data = self.data
        observed_nut = self.nut_pos()
        observed_nut[0] += self.episode_params.get("nut_pos_bias_x", 0.0)
        observed_nut[1] += self.episode_params.get("nut_pos_bias_y", 0.0)
        parts = [
            data.qpos[self.ik.qadr],
            data.qvel[self.ik.dadr],
            self.ee_pos(),
            [self.jaw_travel()],
            observed_nut,
            self.nut_quat(),
            self.target_xy,
            self._prev_action,
        ]
        return np.concatenate(parts).astype(np.float32)

    def _obs(self) -> np.ndarray | dict[str, np.ndarray]:
        state = self._state()

        if not self.cameras:
            return state

        obs = {"state": state}

        for camera in self.cameras:
            obs[camera] = self.render(camera, self.image_size)

        return obs

    # ------------------------------------------------------------------ reset helpers
    def _solve_ready_pose(self) -> np.ndarray:
        """IK for the canonical start pose, walked in from the hanging arm so the solution is smooth."""
        data = self.data
        mujoco.mj_resetData(self.model, data)
        data.qpos[self.model.joint("waistPitch").qposadr[0]] = WAIST_LEAN
        mujoco.mj_forward(self.model, data)
        goal = np.array(self.task.ee_start_center)
        start = data.site_xpos[self._ee_site].copy()

        for alpha in np.linspace(0, 1, 21)[1:]:
            q, err = self.ik.solve(
                data.qpos, start + alpha * (goal - start), self._hand_down, iters=60
            )
            data.qpos[self.ik.qadr] = q

        assert err < 2e-3, f"ready pose unreachable (err={err:.4f})"
        return q

    def _apply_physics_params(self, params: dict[str, float]) -> None:
        """Write one episode's scales into the model.

        Args:
            params: Output of `sample_episode_params` (or a stored copy of it, for replay).
        """
        model, nominal = self.model, self._nominal
        model.body_mass[self._nut_body] = nominal["nut_mass"] * params["nut_mass_scale"]
        model.body_inertia[self._nut_body] = nominal["nut_inertia"] * params["nut_mass_scale"]
        model.geom_friction[self._nut_geom] = nominal["nut_friction"] * params["nut_friction_scale"]
        model.geom_friction[self._pad_geoms] = nominal["pad_friction"] * params["pad_friction_scale"]
        kp_scale = params["arm_kp_scale"]
        model.actuator_gainprm[self._arm_actuators, 0] = nominal["arm_gain"] * kp_scale
        model.actuator_biasprm[self._arm_actuators, 1] = nominal["arm_bias"][:, 0] * kp_scale
        model.actuator_biasprm[self._arm_actuators, 2] = nominal["arm_bias"][:, 1] * np.sqrt(
            kp_scale
        )

    def _place_held_nut(self, rng: np.random.Generator) -> None:
        """Curriculum start: put the hand somewhere over the table with the nut gripped.

        Args:
            rng: The env's generator.
        """
        task, data, model = self.task, self.data, self.model

        # Half the starts: right over the target, from table height up (practises lowering + release).
        if rng.random() < 0.5:
            xy = self.target_xy + rng.uniform(-0.025, 0.025, 2)
            hand = np.array([*xy, task.nut_rest_z + rng.uniform(0.0, 0.10)])
        else:
            x = rng.uniform(*task.nut_x)
            y = rng.uniform(task.nut_y[0], -0.05)
            hand = np.array([x, y, task.nut_rest_z + rng.uniform(0.04, 0.10)])

        q, _ = self.ik.solve(data.qpos, hand, self._hand_down, iters=60)
        data.qpos[self.ik.qadr] = q
        data.ctrl[self._arm_actuators] = q
        mujoco.mj_forward(model, data)
        data.qpos[self._nut_qpos_idx : self._nut_qpos_idx + 3] = self.ee_pos()
        data.ctrl[self._jaw_actuators] = JAW_CLOSED

    def _settle(self, seconds: float) -> None:
        """Step physics with the current controls held.

        Args:
            seconds: Simulated time to advance, in s.
        """

        for _ in range(int(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        """Sample a new start: nut pose, target, hand pose and this episode's physics.

        Args:
            seed: Fixes every random draw of the episode (start, physics and action noise).
            options: {"episode_params": dict} overrides the sampled physics, for exact replay.

        Returns:
            (observation, info); info carries the episode params and whether the start is held.
        """
        super().reset(seed=seed)
        rng = self.np_random
        model, data, task = self.model, self.data, self.task

        if self._ready_qpos is None:
            self._ready_qpos = self._solve_ready_pose()

        self.episode_params = sample_episode_params(self.randomization, rng)

        if options and "episode_params" in options:
            self.episode_params = dict(options["episode_params"])

        self._apply_physics_params(self.episode_params)

        mujoco.mj_resetData(model, data)
        data.qpos[model.joint("waistPitch").qposadr[0]] = WAIST_LEAN
        ee_start = np.array(task.ee_start_center) + rng.uniform(-1, 1, 3) * np.array(
            task.ee_start_jitter
        )
        data.qpos[self.ik.qadr] = self._ready_qpos
        q, _ = self.ik.solve(data.qpos, ee_start, self._hand_down, iters=60)
        data.qpos[self.ik.qadr] = q

        margin = self.episode_params["spawn_margin"]
        params = self.episode_params
        nut_x_lo = params.get("nut_x_lo", task.nut_x[0] - margin)
        nut_x_hi = params.get("nut_x_hi", task.nut_x[1] + margin)
        nut_y_lo = params.get("nut_y_lo", task.nut_y[0] - margin)
        nut_y_hi = params.get("nut_y_hi", task.nut_y[1] + margin)
        nut_x = rng.uniform(nut_x_lo, nut_x_hi)
        nut_y = rng.uniform(nut_y_lo, nut_y_hi)
        yaw = rng.uniform(*task.nut_yaw)
        # Lying flat (axis up), or tipped 90 degrees about a horizontal axis so it stands on a side
        # face; dropped from just above its corner radius, it settles onto a flat face.
        on_side = self.episode_params.get("nut_on_side", 0.0) > 0.5
        flipped = self.episode_params.get("nut_flipped", 0.0) > 0.5 and not on_side
        tilt = np.pi / 2 if on_side else (np.pi if flipped else 0.0)
        drop_z = TABLE_TOP_Z + NUT_CORNER_RADIUS + 2e-3 if on_side else task.nut_rest_z + 1e-3
        data.qpos[self._nut_qpos_idx : self._nut_qpos_idx + 3] = [nut_x, nut_y, drop_z]
        nut_rotation = Rotation.from_euler(
            "xz", [tilt, yaw]
        )  # tip about world x, then random heading
        data.qpos[self._nut_qpos_idx + 3 : self._nut_qpos_idx + 7] = nut_rotation.as_quat(
            scalar_first=True
        )
        target_box = task.target_jitter + self.episode_params.get("target_margin", 0.0)
        target_unit = rng.uniform(-1, 1, 2)
        self.target_xy = np.array(task.target_center) + target_unit * target_box

        if "target_x_lo" in params:  # explicit target area: map the same draw onto it
            self.target_xy[0] = params["target_x_lo"] + (target_unit[0] + 1) / 2 * (
                params["target_x_hi"] - params["target_x_lo"]
            )

        if "target_y_lo" in params:
            self.target_xy[1] = params["target_y_lo"] + (target_unit[1] + 1) / 2 * (
                params["target_y_hi"] - params["target_y_lo"]
            )

        min_dist = params.get("min_nut_target_dist", 0.0)

        for _ in range(100):  # redraw a nut that spawned too close to the target (extra draws only)
            if (
                min_dist <= 0
                or np.hypot(nut_x - self.target_xy[0], nut_y - self.target_xy[1]) >= min_dist
            ):
                break

            nut_x, nut_y = rng.uniform(nut_x_lo, nut_x_hi), rng.uniform(nut_y_lo, nut_y_hi)

        data.qpos[self._nut_qpos_idx : self._nut_qpos_idx + 2] = [nut_x, nut_y]
        data.mocap_pos[self._target_mocap] = [*self.target_xy, TABLE_TOP_Z + 1e-3]

        # Hold every actuated joint where it starts; the arm and jaw targets are overwritten each step.
        for i in range(model.nu):
            data.ctrl[i] = data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]]

        data.ctrl[self._jaw_actuators] = 0.0
        # A tipped nut is never pre-gripped: laying it flat is part of what has to be learned.
        held_start = rng.random() < task.p_start_held and not on_side and not flipped

        if held_start:
            self._place_held_nut(rng)
            model.body_gravcomp[self._nut_body] = 1.0  # float the nut while the jaws close on it

        mujoco.mj_forward(model, data)
        self._settle(0.5 if held_start else 0.3)

        if held_start:
            model.body_gravcomp[self._nut_body] = 0.0
            self._settle(0.1)

        mujoco.mj_forward(model, data)
        self._step_count = 0
        self._budget_start = 0
        self._prev_action = np.zeros(4)
        self._last_goal = None
        self._peak_lift = max(0.0, self.nut_pos()[2] - task.nut_rest_z)

        self._reward_peak_lift = max(0.0, self.nut_lift())

        if held_start:  # the curriculum skips the pick, so count the lift as done
            self._peak_lift = max(self._peak_lift, task.success_min_lift)
            self._reward_peak_lift = max(self._reward_peak_lift, task.success_min_lift)

        self._metrics = self._fresh_metrics()
        self._edge_shaping_on = bool(on_side) and task.edge_tilt_shaping > 0.0
        self._prev_tilt = self.tilt_deg()
        self._edge_resolved = False
        self._edge_start_xy = self.nut_pos()[:2].copy()
        self._push_phi = 0.0
        self._note_edge_resting()
        self.start_layout = {
            "nut_xy": np.array([nut_x, nut_y]),
            "nut_yaw": float(yaw),
            "nut_on_side": bool(on_side),
            "nut_flipped": bool(flipped),
            "target_xy": self.target_xy.copy(),
            "ee_start": ee_start,
            "held_start": bool(held_start),
        }
        info = {
            "nut_yaw": float(yaw),
            "nut_on_side": bool(on_side),
            "nut_flipped": bool(flipped),
            "held_start": bool(held_start),
            "episode_params": dict(self.episode_params),
            "start_layout": copy.deepcopy(self.start_layout),
            **self._status_info(),
        }
        return self._obs(), info

    # ------------------------------------------------------------------ snapshot
    def get_snapshot(self) -> dict[str, Any]:
        """Capture everything that determines future steps, as a small picklable dict.

        Holds the full MuJoCo integration state (time, qpos, qvel, act, ctrl, mocap, warmstart)
        plus the env's own variables: step counter, peak lift, previous action, this episode's
        sampled params (the model's mass/friction/kp are rebuilt from them), start layout, target,
        metric accumulators and the action-noise RNG state.

        Returns:
            Dict of numpy arrays and python scalars; pass it to `reset_to_snapshot`.
        """
        state = np.empty(mujoco.mj_stateSize(self.model, SNAPSHOT_SPEC))
        mujoco.mj_getState(self.model, self.data, state, SNAPSHOT_SPEC)
        return {
            "mj_state": state,
            "step_count": self._step_count,
            "peak_lift": self._peak_lift,
            "prev_action": self._prev_action.copy(),
            "episode_params": dict(self.episode_params),
            "target_xy": self.target_xy.copy(),
            "start_layout": copy.deepcopy(self.start_layout),
            "metrics": dict(self._metrics),
            "rng_state": copy.deepcopy(self.np_random.bit_generator.state),
        }

    def reset_to_snapshot(self, snapshot: dict[str, Any], fresh_budget: bool = False) -> tuple:
        """Restore a state captured by `get_snapshot`, in this or a freshly built env.

        The physics and `_step_count` come back bit-exact either way. `fresh_budget` only moves
        the point the time limit counts from: with it, the episode may run `task.max_steps` more
        steps from the restored state; without it the limit counts from the original episode start.
        `_step_count` itself keeps the original count, so step-count based logic (smoothness
        delta skip after the first step) behaves as in the original run.

        Args:
            snapshot: Output of `get_snapshot` (the env must use the same task and scene).
            fresh_budget: Give a full `task.max_steps` from the restored state (recovery training,
                eval and demo takeover). Leave False to keep counting from the original start.

        Returns:
            (observation, info), as `reset` does. Stepping on with the same actions reproduces
            the original run bit-exactly.
        """
        self.episode_params = dict(snapshot["episode_params"])
        self._apply_physics_params(self.episode_params)
        self.model.body_gravcomp[self._nut_body] = 0.0
        mujoco.mj_setState(self.model, self.data, snapshot["mj_state"], SNAPSHOT_SPEC)
        mujoco.mj_forward(self.model, self.data)
        self._step_count = snapshot["step_count"]
        self._budget_start = self._step_count if fresh_budget else 0
        self._peak_lift = snapshot["peak_lift"]
        self._reward_peak_lift = max(0.0, self.nut_lift(), self._peak_lift)
        self._prev_action = snapshot["prev_action"].copy()
        self._last_goal = None
        self.target_xy = snapshot["target_xy"].copy()
        self.start_layout = copy.deepcopy(snapshot["start_layout"])
        self._metrics = {**self._fresh_metrics(), **snapshot["metrics"]}
        self._edge_shaping_on = False  # a restored state is mid-episode: no edge tilt shaping
        self._edge_resolved = False
        self._edge_start_xy = self.nut_pos()[:2].copy()
        self._push_phi = 0.0
        self._note_edge_resting()
        self.np_random.bit_generator.state = copy.deepcopy(snapshot["rng_state"])
        info = {
            "episode_params": dict(self.episode_params),
            "start_layout": copy.deepcopy(self.start_layout),
            **self._status_info(),
        }
        return self._obs(), info

    # ------------------------------------------------------------------ episode metrics
    @staticmethod
    def _fresh_metrics() -> dict[str, Any]:
        return {
            "grasped": False,
            "carried": False,
            "dropped": False,
            "was_held": False,
            "rate_sum": 0.0,
            "xyz_rate_sum": 0.0,
            "largest_move_change": 0.0,
            "gripper_open_close_count": 0,
            "jaw_sign": 0,
            "hold": 0,
            "release_xy": None,
            "extra_switch": False,
            "policy_steps": 0,
            "limited_steps": 0,
            "script_step": -1,  # steps taken by the retreat script; -1 = not running
            "hand_lift_top_step": -1,  # script step at which the hand reached the retreat height
            "hand_lift_started": False,
            "hand_lift_finished": False,
            "became_flat": False,  # tilt <= success_max_tilt_deg at some step
            "steps_to_flat": -1,  # control step of the first flat state; -1 = never
            "edge_seen": False,  # the nut stood on its edge on the table at some step
            "lifted_while_on_edge": False,  # lifted > edge_lift_height while tilt > edge_lift_tilt_deg
            "stopped_for_edge_lift": False,  # the attempt ended the episode (edge_rule on)
            "toppled": False,  # edge-standing nut became flat on the table (bonus paid if rule on)
            "closed_on_edge": False,  # jaw closing while the nut was on its edge (see task.edge_push_rule)
            "push_mm": 0.0,  # nut xy travel from its start during the edge phase; frozen once flat
            "edge_touched": False,  # a robot geom touched the nut during the edge phase
            "steps_to_topple": -1,  # control step of the valid topple; -1 = none
            "empty_grasp_steps": 0,  # consecutive policy steps with the jaw closed and no nut held
        }

    def _update_metrics(self, fell: bool) -> None:
        """Advance the grasped / carried / dropped flags by one step.

        Args:
            fell: The nut fell off the table.
        """
        task, metrics = self.task, self._metrics
        nut = self.nut_pos()
        lift = nut[2] - task.nut_rest_z
        near_target = self.xy_err() <= task.carry_xy_radius
        held = self.pads_hold_nut()

        if held and lift >= task.grasp_min_lift:
            metrics["grasped"] = True

        if held and metrics["grasped"] and near_target:
            metrics["carried"] = True

        lost = metrics["was_held"] and not held

        if (lost and lift > task.drop_min_height and not near_target) or fell:
            metrics["dropped"] = True

        metrics["was_held"] = held

        if not metrics["became_flat"] and self.is_flat():
            metrics["became_flat"] = True
            metrics["steps_to_flat"] = self._step_count - self._budget_start

    def _status_info(self) -> dict[str, Any]:
        """Current metric flags and the true placement error (always present in info)."""
        metrics = self._metrics
        return {
            "grasped": bool(metrics["grasped"]),
            "carried": bool(metrics["carried"]),
            "dropped": bool(metrics["dropped"]),
            "placed": bool(self.is_success()),
            "left_flipped": bool(self.tilt_deg() > self.task.success_max_tilt_deg),
            "xy_err_mm": 1000.0 * self.xy_err(),
            "tilt_deg": self.tilt_deg(),
            "hold_count": int(self._metrics["hold"]),
            "retreat_mm": 1000.0 * self._retreat_height(),
            "hand_lift_started": bool(metrics["hand_lift_started"]),
        }

    def _episode_metrics(self) -> dict[str, Any]:
        """Final per-episode metrics dict (see the class docstring)."""
        status = self._status_info()
        metrics = self._metrics
        steps = max(metrics["policy_steps"], 1)
        return {
            **status,
            "episode_len": self._step_count - self._budget_start,
            "mean_action_change": metrics["rate_sum"] / steps,
            "hand_move_change": metrics["xyz_rate_sum"] / max(steps - 1, 1),
            "largest_move_change": metrics["largest_move_change"],
            "gripper_open_close_count": float(metrics["gripper_open_close_count"]),
            "speed_capped_share": metrics["limited_steps"] / steps,
            "edge_start": float(bool(self.start_layout.get("nut_on_side", False))),
            "became_flat": float(metrics["became_flat"]),
            "steps_to_flat": float(metrics["steps_to_flat"]),
            "lifted_while_on_edge": float(metrics["lifted_while_on_edge"]),
            "stopped_for_edge_lift": float(metrics["stopped_for_edge_lift"]),
            "toppled": float(metrics["toppled"]),
            "closed_on_edge": float(metrics["closed_on_edge"]),
            "push_distance_mm": float(metrics["push_mm"]),
            "edge_touched": float(metrics["edge_touched"]),
            "edge_resolved": float(self._edge_resolved),
            "steps_to_topple": float(metrics["steps_to_topple"]),
        }

    def step(self, action: np.ndarray) -> tuple:
        """Move the hand by the (limited, noisy) delta, set the jaw, and simulate 1 / ctrl_hz seconds.

        Args:
            action: (4,) in [-1, 1]: delta xyz (scaled by task.max_delta) and the jaw command.
                Ignored while the scripted retreat runs.

        Returns:
            (observation, reward, terminated, truncated, info). info["executed_action"] is the
            action after the rate limiter (or the script); info["applied_action"] is that after
            noise, which is what an open-loop re with noise and limiter off must execute.
        """
        command = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        scripted = self._metrics["script_step"] >= 0

        if scripted:
            executed = self._rate_limited(self._script_target(), self._script_ramp())
        else:
            executed = self._rate_limited(command, self.task.action_rate_limit)

        noise_std = self.episode_params.get("action_noise_std", 0.0)
        applied = executed.copy()

        if noise_std > 0:
            applied[:3] = np.clip(applied[:3] + self.np_random.normal(0.0, noise_std, 3), -1, 1)

        # Execute exactly what gets stored (float32), so an open-loop replay is bit-identical.
        applied = applied.astype(np.float32).astype(np.float64)
        model, data, task = self.model, self.data, self.task
        goal_base = self.ee_pos()

        if task.goal_mode == "hold_last" and self._last_goal is not None:
            goal_base = self._last_goal

        hand_goal = np.clip(goal_base + applied[:3] * task.max_delta, self._ee_low, self._ee_high)
        self._last_goal = hand_goal
        q, ik_err = self.ik.solve(
            data.qpos, hand_goal, self._hand_down, iters=15, rot_weight=task.ik_rot_weight
        )
        data.ctrl[self._arm_actuators] = q
        data.ctrl[self._jaw_actuators] = (applied[3] + 1) / 2 * JAW_CLOSED

        for _ in range(self.n_substeps):
            mujoco.mj_step(model, data)

        # mj_step leaves site poses and contacts one physics step old; refresh them so what the
        # env reads (hand pose, pad contacts) depends only on the integration state a snapshot holds.
        mujoco.mj_forward(model, data)
        self._step_count += 1

        nut = self.nut_pos()
        self._peak_lift = max(self._peak_lift, nut[2] - task.nut_rest_z)
        self._reward_peak_lift = max(self._reward_peak_lift, self.nut_lift())
        fell = nut[2] < TABLE_TOP_Z - 0.02
        self._update_hold(nut)
        script_ended = False

        if scripted:
            script_ended = self._advance_script(fell)
            success = self.is_success()
            reward = SUCCESS_BONUS.get(task.reward, 0.0) * float(success)
            self._reward_terms = {"success": reward}
        else:
            if task.autoretreat and self.is_placed_now():
                self._metrics["script_step"] = 0
                self._metrics["hand_lift_started"] = True

            success = self.is_success()
            self._track_smoothness(executed)
            self._reward_terms = {}
            reward = self._reward(success, nut, executed)

            if not self._reward_terms:
                self._reward_terms = {"other": reward}

            self._metrics["rate_sum"] += float(np.linalg.norm(executed - self._prev_action))
            self._metrics["policy_steps"] += 1
            self._metrics["limited_steps"] += int(not np.array_equal(executed[:3], command[:3]))

        edge_reward, edge_terminated = self._edge_rule(executed)
        edge_total = self._edge_tilt_reward() + edge_reward
        reward += edge_total
        self._reward_terms["edge"] = self._reward_terms.get("edge", 0.0) + edge_total
        self._prev_action = executed
        self._update_metrics(fell)
        info = {
            "is_success": bool(success),
            "fell": bool(fell),
            "nut_target_dist": float(np.linalg.norm(nut[:2] - self.target_xy)),
            "nut_lift": float(nut[2] - task.nut_rest_z),
            "ik_err": ik_err,
            "nut_flat": bool(self.is_flat()),
            "executed_action": executed.astype(np.float32),
            "applied_action": applied.astype(np.float32),
            "scripted": bool(scripted),
            "reward_terms": dict(self._reward_terms),
            "script_next": bool(self._metrics["script_step"] >= 0),
            **self._status_info(),
        }
        terminated = bool(success or fell or script_ended or edge_terminated)
        rule_cause = "" if scripted or terminated else self._failure_rule_cause()
        terminated = bool(terminated or rule_cause)

        if task.fail_on_empty_grasp or task.fail_on_wrong_drop:
            info["termination_cause"] = self._termination_cause(
                success, fell, edge_terminated, script_ended, rule_cause
            )

        # A running retreat is never cut by the time limit (it is at most retreat_max_steps long).
        truncated = (
            self._step_count - self._budget_start >= task.max_steps and not info["script_next"]
        )

        if terminated or truncated:
            info["episode_metrics"] = self._episode_metrics()

        return self._obs(), reward, terminated, truncated, info

    def _failure_rule_cause(self) -> str:
        """Cause of a failure rule that fires on this policy step ("" = none).

        The empty-grasp counter advances here, so call it once per unscripted step. See
        task.fail_on_empty_grasp and task.fail_on_wrong_drop for the exact conditions.
        """
        task, metrics = self.task, self._metrics

        if task.fail_on_empty_grasp:
            empty = self.jaw_travel() >= task.empty_grasp_jaw_closed and not self.pads_hold_nut()
            metrics["empty_grasp_steps"] = metrics["empty_grasp_steps"] + 1 if empty else 0

            if metrics["empty_grasp_steps"] > task.empty_grasp_grace_steps:
                return "empty_grasp"

        if (
            task.fail_on_wrong_drop
            and self._peak_lift >= task.success_min_lift
            and self.nut_touches_table()
            and self.xy_err() > task.success_xy_tol
        ):
            return "wrong_drop"

        return ""

    def _termination_cause(
        self, success: bool, fell: bool, edge: bool, script_ended: bool, rule_cause: str
    ) -> str:
        """Name why the episode ended this step: success, fell, edge, script_ended, a rule cause, timeout or "" (running).

        Args:
            success: The step succeeded.
            fell: The nut fell off the table.
            edge: The edge rule ended the episode.
            script_ended: The scripted retreat ended without success.
            rule_cause: Output of `_failure_rule_cause` for this step.
        """

        if success:
            return "success"

        for name, hit in (("fell", fell), ("edge", edge), ("script_ended", script_ended)):
            if hit:
                return name

        if rule_cause:
            return rule_cause

        running_script = self._metrics["script_step"] >= 0
        timed_out = self._step_count - self._budget_start >= self.task.max_steps

        return "timeout" if timed_out and not running_script else ""

    def _rate_limited(self, target: np.ndarray, limit: float) -> np.ndarray:
        """The executed action: xyz moved from the previous executed action by at most `limit`.

        A target within the limit is taken unchanged, so feeding a stored executed action back in
        reproduces it exactly.

        Args:
            target: (4,) action in [-1, 1] (policy command or script target).
            limit: Largest |change| per xyz dim and step; <= 0 = no limit. The jaw is never limited.

        Returns:
            (4,) float64 holding float32-representable values.
        """
        executed = target.copy()

        if limit > 0:
            previous = self._prev_action[:3]
            change = target[:3] - previous
            clipped = previous + np.clip(change, -limit, limit)
            executed[:3] = np.where(np.abs(change) <= limit, target[:3], clipped)

        return executed.astype(np.float32).astype(np.float64)

    def _edge_tilt_reward(self) -> float:
        """Potential-based tilt shaping, gamma * phi(s') - phi(s) with phi = -w * tilt / 90.

        Zero unless the episode started on a side face and task.edge_tilt_shaping > 0.
        """

        if not self._edge_shaping_on:
            return 0.0

        task = self.task
        tilt = self.tilt_deg()
        reward = task.edge_tilt_shaping * (self._prev_tilt - task.edge_tilt_gamma * tilt) / 90.0
        self._prev_tilt = tilt
        return float(reward)

    def _nut_clearance(self) -> float:
        """Height of the nut's lowest point above the table [m]; <= 0 while it rests (any tilt).

        Uses the circumscribed cylinder (half height, corner radius), so it never exceeds the true
        value: a nut resting on a side face reads slightly below 0, which only delays a lift call.
        """
        theta = np.radians(self.tilt_deg())
        extent = NUT_HALF_H * np.cos(theta) + NUT_CORNER_RADIUS * np.sin(theta)
        return float(self.nut_pos()[2] - TABLE_TOP_Z - extent)

    def _note_edge_resting(self) -> None:
        """Remember that the nut stands on its edge on the table (tilt above the edge limit, not lifted)."""
        task = self.task

        if (
            self.tilt_deg() > task.edge_lift_tilt_deg
            and self._nut_clearance() <= task.edge_lift_height
        ):
            self._metrics["edge_seen"] = True

    def _edge_phase(self) -> bool:
        """The nut stood on its edge on the table and has not lain flat since (the topple is pending)."""
        return bool(self._metrics["edge_seen"]) and not self._edge_resolved

    def _push_potential(self) -> float:
        """phi = edge_push_shaping * min(push, topple_min_push) / topple_min_push for the current push."""
        task = self.task

        if task.edge_push_shaping <= 0.0 or task.topple_min_push <= 0.0:
            return 0.0

        progress = min(self._metrics["push_mm"] / 1000.0 / task.topple_min_push, 1.0)
        return float(task.edge_push_shaping * progress)

    def _edge_rule(self, executed: np.ndarray) -> tuple[float, bool]:
        """Edge-lift, push, close-on-edge and topple events of this step.

        Reward and early end need task.edge_rule (lift) or task.edge_push_rule (close, bonus, push
        shaping); the events are tracked either way.

        Args:
            executed: (4,) executed action of this step (its last entry is the jaw command).

        Returns:
            (reward to add, episode terminated).
        """
        task, metrics = self.task, self._metrics
        reward, terminated = 0.0, False
        self._note_edge_resting()
        tilt = self.tilt_deg()

        if tilt > task.edge_lift_tilt_deg and self._nut_clearance() > task.edge_lift_height:
            metrics["lifted_while_on_edge"] = True

            if task.edge_rule:
                metrics["stopped_for_edge_lift"] = True
                reward, terminated = task.edge_lift_penalty, True

        if self._edge_phase():
            push = float(np.linalg.norm(self.nut_pos()[:2] - self._edge_start_xy))
            metrics["push_mm"] = 1000.0 * push
            metrics["edge_touched"] = metrics["edge_touched"] or self.nut_touched_by_robot()
            phi = self._push_potential()
            reward += task.edge_tilt_gamma * phi - self._push_phi
            self._push_phi = phi
            closing = executed[3] > task.edge_close_cmd or self.jaw_travel() > task.success_jaw_open

            if tilt > task.edge_lift_tilt_deg and closing:
                metrics["closed_on_edge"] = True

                if task.edge_push_rule:
                    reward, terminated = reward + task.edge_close_penalty, True

        at_rest_height = self.nut_pos()[2] - task.nut_rest_z <= task.success_z_tol

        if metrics["edge_seen"] and not self._edge_resolved and self.is_flat() and at_rest_height:
            self._edge_resolved = True
            pushed = metrics["push_mm"] / 1000.0 >= task.topple_min_push

            if pushed and not metrics["toppled"]:
                metrics["toppled"] = True
                metrics["steps_to_topple"] = self._step_count - self._budget_start

                if task.edge_rule or task.edge_push_rule:
                    reward += task.topple_bonus

        return reward, terminated

    # ------------------------------------------------------------------ scripted retreat
    def _script_ramp(self) -> float:
        """Per-step xyz change allowed to the script: the limiter capped at retreat_ramp, or retreat_ramp when it is off.

        The cap keeps the scripted retreat as gentle as with the default limiter when a training
        schedule loosens the limiter for the policy.
        """
        limit = self.task.action_rate_limit
        return min(limit, self.task.retreat_ramp) if limit > 0 else self.task.retreat_ramp

    def _script_target(self) -> np.ndarray:
        """(4,) script target this step: jaw open; z +retreat_speed while lifting, else 0; xy 0 or
        the centring servo (task.retreat_centre_gain)."""
        task, metrics = self.task, self._metrics
        target = np.array([0.0, 0.0, 0.0, -1.0])

        if task.retreat_centre_gain > 0:
            offset = self.nut_pos()[:2] - self.ee_pos()[:2]
            target[:2] = np.clip(task.retreat_centre_gain * offset / task.max_delta, -1.0, 1.0)

        lifting = (
            metrics["script_step"] >= task.retreat_open_steps and metrics["hand_lift_top_step"] < 0
        )

        if lifting:
            target[2] = task.retreat_speed

        return target

    def _advance_script(self, fell: bool) -> bool:
        """Count one scripted step, check the nut, and end the retreat when done or failed.

        Args:
            fell: The nut fell off the table this step.

        Returns:
            True when the retreat ended this step (success is then latched in the metrics).
        """
        task, metrics = self.task, self._metrics
        metrics["script_step"] += 1
        top_height = task.success_retreat_height + task.retreat_margin

        if metrics["hand_lift_top_step"] < 0 and self._retreat_height() >= top_height:
            metrics["hand_lift_top_step"] = metrics["script_step"]

        in_tolerance = self.xy_err() <= task.success_xy_tol and self._pose_ok() and not fell
        settled_long_enough = (
            metrics["hand_lift_top_step"] >= 0
            and metrics["script_step"] - metrics["hand_lift_top_step"] >= task.retreat_settle_steps
        )
        out_of_time = metrics["script_step"] >= task.retreat_max_steps

        if in_tolerance and not settled_long_enough and not out_of_time:
            return False

        metrics["hand_lift_finished"] = bool(
            in_tolerance
            and settled_long_enough
            and self.is_placed_now()
            and self._retreat_height() >= task.success_retreat_height
        )
        metrics["script_step"] = -1
        return True

    # ------------------------------------------------------------------ task logic
    def _retreat_height(self) -> float:
        """Pinch point height above the nut centre [m]."""
        return float(self.ee_pos()[2] - self.nut_pos()[2])

    def _update_hold(self, nut: np.ndarray) -> None:
        """Advance the consecutive placed-now counter and remember where the nut was released.

        Args:
            nut: (3,) true nut position.
        """
        metrics = self._metrics

        if self.is_placed_now():
            if metrics["hold"] == 0:
                metrics["release_xy"] = nut[:2].copy()

            metrics["hold"] += 1
        else:
            metrics["hold"] = 0

    def _track_smoothness(self, action: np.ndarray) -> None:
        """Accumulate the xyz action-rate statistics and count jaw sign changes (dead band 0.3).

        Args:
            action: (4,) executed action of this step; self._prev_action is still the last one.
        """
        metrics = self._metrics

        if self._step_count > 1:  # a_{-1} is a placeholder, so the first step has no real delta
            delta = action[:3] - self._prev_action[:3]
            metrics["xyz_rate_sum"] += float(np.linalg.norm(delta))
            metrics["largest_move_change"] = max(
                metrics["largest_move_change"], float(np.abs(delta).max())
            )

        sign = 1 if action[3] > 0.3 else (-1 if action[3] < -0.3 else metrics["jaw_sign"])
        switched = metrics["jaw_sign"] != 0 and sign != metrics["jaw_sign"]
        metrics["jaw_sign"] = sign
        metrics["gripper_open_close_count"] += int(switched)
        metrics["extra_switch"] = bool(
            switched and metrics["gripper_open_close_count"] > self.task.jaw_free_switches
        )

    def _smoothness_penalty(self, action: np.ndarray) -> float:
        """Weighted xyz action rate plus the penalty for jaw switches beyond the free ones.

        Args:
            action: (4,) executed action of this step.
        """
        task = self.task
        delta = action[:3] - self._prev_action[:3]
        penalty = task.action_rate_penalty * float(np.sum(delta**2))
        return penalty + task.jaw_switch_penalty * float(self._metrics["extra_switch"])

    def _hold_reward(self, nut: np.ndarray, action: np.ndarray) -> float:
        """Success v2 shaping: hold progress and retreat while placed, displacement after release.

        Args:
            nut: (3,) true nut position.
            action: (4,) executed action of this step.
        """
        task, metrics = self.task, self._metrics

        if task.success_hold_steps <= 0 or task.autoretreat:
            return 0.0

        resting = (
            self._peak_lift >= task.success_min_lift
            and self.xy_err() <= task.success_xy_tol
            and abs(nut[2] - task.nut_rest_z) < task.success_z_tol
            and self.is_flat()
        )

        if resting:
            # Lifting the hand pays in proportion to how open the jaw is, so the retreat is
            # learnable before a full hold has ever completed.
            retreat = float(np.clip(self._retreat_height() / task.success_retreat_height, 0.0, 1.0))
            open_fraction = 1.0 - min(self.jaw_travel() / task.success_jaw_open, 1.0)
            progress = min(metrics["hold"] / task.success_hold_steps, 1.0)
            lift = task.lift_action_reward * open_fraction * float(action[2])
            return task.hold_reward * progress + task.retreat_reward * retreat * open_fraction + lift

        if metrics["release_xy"] is not None:
            moved_mm = 1000.0 * float(np.linalg.norm(nut[:2] - metrics["release_xy"]))
            return -task.displacement_penalty * min(moved_mm, 5.0)

        return 0.0

    def is_success(self) -> bool:
        """Autoretreat: the retreat ended successfully. v2: held, then retreated. v1: placed now."""
        task = self.task

        if task.autoretreat:
            return bool(self._metrics["hand_lift_finished"])

        if task.success_hold_steps <= 0:
            return self.is_placed_now()

        return bool(
            self._metrics["hold"] >= task.success_hold_steps
            and self._retreat_height() >= task.success_retreat_height
            and self.is_placed_now()
        )

    def is_placed_now(self) -> bool:
        """Nut resting at the target this instant: see the class docstring."""
        task = self.task
        nut = self.nut_pos()
        return bool(
            self._peak_lift >= task.success_min_lift
            and np.linalg.norm(nut[:2] - self.target_xy) <= task.success_xy_tol
            and self._pose_ok()
            and self.jaw_travel() < task.success_jaw_open
            and self.nut_speed() < task.success_speed
            and self.nut_ang_speed() < task.success_ang_speed
        )

    def _pose_ok(self) -> bool:
        """Pose part of the placed test: flat at rest height, or (success_any_resting_pose) resting on the table in any pose."""
        task = self.task

        if task.success_any_resting_pose:
            return self.nut_resting_on_table()

        return bool(abs(self.nut_pos()[2] - task.nut_rest_z) < task.success_z_tol and self.is_flat())

    def nut_resting_on_table(self) -> bool:
        """The nut's lowest point is within success_z_tol of the table (lying on a face or standing on a side)."""
        return self._nut_clearance() <= self.task.success_z_tol

    def is_grasped(self) -> bool:
        """Jaw closed on the nut (not on air) with the nut centred between the pads."""
        nut, ee, jaw = self.nut_pos(), self.ee_pos(), self.jaw_travel()
        centred = np.linalg.norm(ee[:2] - nut[:2]) < 0.010 and abs(ee[2] - nut[2]) < 0.012
        return bool(0.017 < jaw < 0.034 and centred)

    def _place_reward_allowed(self) -> bool:
        """False while task.place_reward_requires_flat is on and the nut is not flat.

        The precise reward already pays every near-target term inside its flat branch, so the
        flag changes the dense reward only.
        """
        task = self.task
        return not task.place_reward_requires_flat or task.success_any_resting_pose or self.is_flat()

    def _reward(self, success: bool, nut: np.ndarray, action: np.ndarray) -> float:
        """sparse: 1 on success. dense: reach -> close -> lift -> transport -> place -> release.

        Args:
            success: Result of is_success() for this step.
            nut: (3,) true nut position.
            action: (4,) executed action (before noise), for the smoothness penalties.
        """

        if self.task.reward == "sparse":
            return SUCCESS_BONUS["sparse"] * float(success) - self._smoothness_penalty(action)

        if self.task.reward == "precise":
            return self._reward_precise(success, nut, action)

        terms = self._dense_terms(success, nut, action)
        self._reward_terms = terms

        return float(sum(terms.values()))

    def _dense_terms(self, success: bool, nut: np.ndarray, action: np.ndarray) -> dict[str, float]:
        """The dense reward split into named terms; their sum is the step reward.

        Args:
            success: Result of is_success() for this step.
            nut: (3,) true nut position.
            action: (4,) executed action (before noise), for the smoothness penalties.

        Returns:
            Term name -> value, keys in REWARD_TERMS. "placed" is the difference between the
            placed-block value (which replaces the shaping terms) and the shaping it replaces.
        """
        task = self.task
        ee, jaw = self.ee_pos(), self.jaw_travel()
        lift = self.nut_lift()
        dist_to_target = np.linalg.norm(nut[:2] - self.target_xy)
        held = self.is_grasped()
        lifted = self._peak_lift >= task.success_min_lift or not task.place_reward_requires_lift
        terms = dict.fromkeys(REWARD_TERMS, 0.0)
        # Reach: full 3-D distance from the pads to the nut, so going lower always pays.
        reach_dist = np.linalg.norm(ee - nut)
        terms["reach"] = 1.0 * (1 - np.tanh(6 * reach_dist))

        if reach_dist > 0.02:
            terms["jaw"] = 0.3 * (1 - jaw / 0.04)  # keep the jaw open while approaching
        else:
            terms["jaw"] = 1.0 * min(jaw / 0.02, 1.0)  # close it once around the nut

        if held:
            terms["grasp"] = 0.5  # small grasp bonus: must not be worth stalling for
            # Desired nut height: carry height when far from the target, table height over it.
            desired_lift = 0.08 * float(np.clip((dist_to_target - 0.01) / 0.04, 0.0, 1.0))

            # Before the pick the nut must go up everywhere: holding it low at the target pays no lift.
            if not lifted:
                desired_lift = 0.08

            terms["lift"] = 3.0 * (1 - min(abs(lift - desired_lift) / 0.08, 1.0))

            # Transport pays only after a real lift, never for dragging; with place_reward_requires_flat
            # only while the nut lies flat.
            if self._reward_peak_lift >= 0.03 and self._place_reward_allowed():
                terms["transport"] = 4.0 * (1 - min(dist_to_target / 0.30, 1.0)) + 2.0 * (
                    1 - np.tanh(10 * dist_to_target)
                )

        terms["time"] = -0.05
        placed = dist_to_target < task.success_xy_tol and (
            self.nut_resting_on_table()
            if task.success_any_resting_pose
            else abs(nut[2] - task.nut_rest_z) < task.success_z_tol
        )

        # On the table at the target: only an open jaw pays.
        if placed and lifted and self._place_reward_allowed():
            terms["placed"] = 12.0 + 8.0 * (1 - min(jaw / 0.017, 1.0)) - sum(terms.values())

        terms["action"] = -task.action_penalty * float(np.sum(action[:3] ** 2))
        terms["smooth"] = -self._smoothness_penalty(action)
        terms["hold"] = self._hold_reward(nut, action)

        if not held:
            terms["nut_speed"] = -task.free_nut_speed_penalty * self.nut_speed()

        # The success bonus must beat the discounted value of hovering at the target forever.
        terms["success"] = SUCCESS_BONUS["dense"] * float(success)
        return {key: float(value) for key, value in terms.items()}

    def _reward_precise(self, success: bool, nut: np.ndarray, action: np.ndarray) -> float:
        """Lay the nut flat, pick it, centre it on the target to a few mm, release.

        While the nut is tipped only reaching and flattening pay, so carrying it tipped is worth
        nothing. A flat nut earns a constant plus the pick-and-place stages.

        Args:
            success: Result of is_success() for this step.
            nut: (3,) true nut position.
            action: (4,) executed action (before noise), for the smoothness penalties.
        """
        task = self.task
        ee, jaw = self.ee_pos(), self.jaw_travel()
        lift = nut[2] - task.nut_rest_z
        dist = np.linalg.norm(nut[:2] - self.target_xy)
        reach_dist = np.linalg.norm(ee - nut)
        held = self.is_grasped()
        reward = 1.0 * (1 - np.tanh(6 * reach_dist)) - 0.05

        if not self.is_flat():
            reward += 4.0 * self.nut_axis_z() ** 2
        else:
            reward += 4.0

            if reach_dist > 0.02:
                reward += 0.3 * (1 - jaw / 0.04)
            else:
                reward += 1.0 * min(jaw / 0.02, 1.0)

            if held:
                reward += 0.5
                desired_lift = 0.08 * float(np.clip((dist - 0.01) / 0.04, 0.0, 1.0))
                reward += 3.0 * (1 - min(abs(lift - desired_lift) / 0.08, 1.0))

                if self._peak_lift >= 0.03:
                    reward += 4.0 * (1 - min(dist / 0.30, 1.0)) + 2.0 * (1 - np.tanh(10 * dist))
                    reward += 2.0 * (1 - np.tanh(dist / 0.005))  # mm-scale centring

            # Resting on the table near the target after a real pick: centring and release pay most.
            if self._peak_lift >= 0.03 and dist < 0.02 and abs(lift) < task.success_z_tol:
                reward = 14.0 + 4.0 * (1 - np.tanh(dist / 0.004))
                reward += 4.0 * (1 - min(jaw / 0.017, 1.0))

        reward -= task.action_penalty * float(np.sum(action[:3] ** 2))
        reward -= self._smoothness_penalty(action)
        reward += self._hold_reward(nut, action)

        if not held and not (task.edge_push_rule and self._edge_phase()):
            reward -= task.free_nut_speed_penalty * self.nut_speed()

        # Must beat the discounted value (~100 steps) of hovering at the best per-step reward.
        return float(reward + SUCCESS_BONUS["precise"] * success)

    # ------------------------------------------------------------------ rendering
    def render(self, camera: str = "front", size: int | tuple[int, int] = (480, 640)) -> np.ndarray:
        """RGB image (H, W, 3) uint8 from one camera.

        Args:
            camera: "front", "top" or "wrist".
            size: Side of a square image, or (height, width) [px].
        """
        height, width = (size, size) if isinstance(size, int) else size

        if (height, width) not in self._renderers:
            renderer = mujoco.Renderer(self.model, height, width)
            # The first frame a new GL context draws differs from every later frame of the same
            # scene (up to 2 grey levels), so it would make the first episode of an env differ from
            # the rest. Drawing it once here and discarding it gives every frame the same values.
            renderer.update_scene(self.data, camera=camera)
            renderer.render()
            self._renderers[(height, width)] = renderer

        renderer = self._renderers[(height, width)]
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def close(self) -> None:
        """Release the GL renderers."""

        for renderer in self._renderers.values():
            renderer.close()

        self._renderers = {}
