"""Damped-least-squares IK for the 7-DoF right arm, targeting the `ee` (pinch) site."""

import mujoco
import numpy as np

from adamu_pnp.sim.scene import RIGHT_ARM


def rotation_error(target_rot: np.ndarray, current_rot: np.ndarray) -> np.ndarray:
    """Axis-angle vector (3,) that rotates `current_rot` onto `target_rot`, world frame.

    Args:
        target_rot: (3, 3) desired rotation matrix.
        current_rot: (3, 3) current rotation matrix.
    """
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (target_rot @ current_rot.T).ravel())
    axis_angle = np.zeros(3)
    mujoco.mju_quat2Vel(axis_angle, quat, 1.0)
    return axis_angle


class ArmIK:
    """Iterative DLS IK on a private MjData copy, so solving never disturbs the simulation."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site: str = "ee",
        damping: float = 0.05,
        rot_weight: float = 0.5,
    ) -> None:
        """Cache joint indices and limits of the right arm.

        Args:
            model: The compiled scene.
            site: Site whose pose is controlled.
            damping: DLS damping; larger = smoother near singularities, slower convergence.
            rot_weight: Weight of the orientation error relative to position error [m/rad].
        """
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(site).id
        joint_ids = [model.joint(n).id for n in RIGHT_ARM]
        self.qadr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self.lower = model.jnt_range[joint_ids, 0]
        self.upper = model.jnt_range[joint_ids, 1]
        self.damping = damping
        self.rot_weight = rot_weight

    def solve(
        self,
        qpos_full: np.ndarray,
        pos: np.ndarray,
        rot: np.ndarray | None = None,
        iters: int = 30,
        tol: float = 1e-4,
        max_step: float = 0.3,
        rot_weight: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Arm joint angles that put the site at `pos` (and `rot`).

        Args:
            qpos_full: Full qpos of the scene; seeds the solver and fixes the other joints.
            pos: (3,) target site position [m].
            rot: (3, 3) target site orientation, or None for position only.
            iters: Maximum DLS iterations.
            tol: Stop when the position error is below this [m].
            max_step: Largest joint change per iteration [rad].
            rot_weight: Orientation weight for this call; None uses the solver's own.

        Returns:
            (q_arm (7,), final position error [m]).
        """
        model, data = self.model, self.data
        weight = self.rot_weight if rot_weight is None else rot_weight
        data.qpos[:] = qpos_full
        q = data.qpos[self.qadr].copy()
        jac_pos = np.zeros((3, model.nv))
        jac_rot = np.zeros((3, model.nv))

        for _ in range(iters):
            data.qpos[self.qadr] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            pos_err = pos - data.site_xpos[self.site]
            rot_err = (
                np.zeros(3)
                if rot is None
                else rotation_error(rot, data.site_xmat[self.site].reshape(3, 3))
            )

            if np.linalg.norm(pos_err) < tol and np.linalg.norm(rot_err) < 1e-3:
                break

            mujoco.mj_jacSite(model, data, jac_pos, jac_rot, self.site)

            if rot is None:
                jac = jac_pos[:, self.dadr]
                err = pos_err
            else:
                jac = np.vstack([jac_pos[:, self.dadr], weight * jac_rot[:, self.dadr]])
                err = np.concatenate([pos_err, weight * rot_err])

            dq = jac.T @ np.linalg.solve(jac @ jac.T + self.damping**2 * np.eye(jac.shape[0]), err)
            largest = np.abs(dq).max()

            if largest > max_step:
                dq *= max_step / largest

            q = np.clip(q + dq, self.lower, self.upper)

        data.qpos[self.qadr] = q
        mujoco.mj_kinematics(model, data)
        return q, float(np.linalg.norm(pos - data.site_xpos[self.site]))
