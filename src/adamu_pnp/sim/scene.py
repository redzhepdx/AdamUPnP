"""Build the ADAM-U pick-and-place scene programmatically (vendor files in pnd_mujoco/ stay untouched).

Changes w.r.t. pnd_robots/adam_u/scene.xml:
  1. Fixed base: the `floating_base` free joint is deleted (fixed upper body on a lifting column).
  2. Gravity compensation on every robot body. The vendor motors are raw torque motors; a real arm
     runs a low-level controller that compensates gravity.
  3. Arm/waist/neck torque motors are replaced by position servos (PD) with the same torque limits.
  4. Right hand simplified to a parallel-jaw pinch (two flat pads on slide joints, one command).
     The dexterous hand's thumb and index tips meet at a point, so a flat nut cannot be pinched.
  5. Added: table, hex-nut free body (25 g steel), target marker, `ee` site, three cameras.
"""

from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[3]
SCENE_XML = ROOT / "pnd_mujoco/pnd_robots/adam_u/scene.xml"
ASSETS = Path(__file__).parent / "assets"

RIGHT_ARM = [
    "shoulderPitch_Right",
    "shoulderRoll_Right",
    "shoulderYaw_Right",
    "elbow_Right",
    "wristYaw_Right",
    "wristPitch_Right",
    "wristRoll_Right",
]
JAW_JOINTS = ["jaw_l", "jaw_r"]
# Slide travel per jaw [m]. Inner gap = 2 * (0.0325 - travel): 65 mm open; the nut blocks closing.
JAW_OPEN, JAW_CLOSED = 0.0, 0.040

# Task geometry (metres, world frame; robot base at the origin, facing +x).
TABLE_TOP_Z = 0.93  # raised bench: the arm reaches only ~0.66 m below the shoulder
WAIST_LEAN = 0.6  # held waist pitch [rad] that brings the right shoulder over the table
TABLE_CENTER = (0.45, -0.20)
TABLE_HALF = (0.25, 0.45)
NUT_HALF_H = 0.008
NUT_MASS = 0.0254

# `ee` site = jaw centre, 8 mm above the pad bottom edge (= nut centre when the pads touch the
# table), in the wristRollRight frame.
PINCH_LOCAL = (0.0, 0.0, -0.182)

# Position-servo stiffness per joint family [Nm/rad]; damping is derived from it.
KP_BY_PREFIX = {"shoulder": 400.0, "elbow": 300.0, "wrist": 30.0, "waist": 2000.0, "neck": 20.0}

# Fixed cameras (name -> position); all look at the table centre.
STATIC_CAMERAS = {"front": [1.10, -0.20, 1.45], "top": [0.46, -0.20, 1.75]}


def _stiffness_for(joint_name: str) -> float:
    """Servo stiffness for one vendor joint.

    Args:
        joint_name: Vendor joint name, e.g. "elbow_Right".

    Returns:
        kp from KP_BY_PREFIX, or 100 for joints no prefix matches.
    """

    for prefix, kp in KP_BY_PREFIX.items():
        if joint_name.lower().startswith(prefix):
            return kp

    return 100.0


def _convert_motors_to_servos(spec: mujoco.MjSpec) -> None:
    """Turn every vendor torque motor into a PD position servo with the same torque limit.

    Args:
        spec: Scene spec, edited in place.
    """

    for actuator in spec.actuators:
        joint = spec.joint(actuator.target)
        low, high = joint.range
        max_force = float(actuator.ctrlrange[1])  # vendor torque limit

        if actuator.target.startswith(("L_", "R_")):  # fingers: soft, they only hold a pose
            kp, kv, max_force = 3.0, 0.05, 1.0
        else:
            kp = _stiffness_for(actuator.target)
            kv = 0.2 * kp**0.5

        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        actuator.gainprm[:3] = [kp, 0, 0]
        actuator.biasprm[:3] = [0, -kp, -kv]
        actuator.ctrllimited = 1
        actuator.ctrlrange = [low, high]
        actuator.forcelimited = 1
        actuator.forcerange = [-max_force, max_force]


def _add_jaw_gripper(spec: mujoco.MjSpec) -> None:
    """Hide the right fingers and mount two flat pads on slide joints under the right wrist.

    Args:
        spec: Scene spec, edited in place.
    """

    for body in spec.bodies:
        if body.name.startswith("R_"):
            for geom in body.geoms:
                geom.contype = 0
                geom.conaffinity = 0
                geom.rgba = [0, 0, 0, 0]
                geom.material = ""

    wrist = spec.body("wristRollRight")

    for name, side in (("jaw_l", +1), ("jaw_r", -1)):
        jaw = wrist.add_body(name=name, pos=[side * 0.0375, 0, -0.15], gravcomp=1.0)
        jaw.add_joint(
            name=name,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[-side, 0, 0],
            range=[0, 0.05],
            damping=2.0,
        )
        jaw.add_geom(
            name=name + "_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.005, 0.014, 0.04],
            mass=0.05,
            friction=[2.0, 0.02, 0.002],
            condim=4,
            rgba=[0.15, 0.15, 0.17, 1],
            solref=[0.004, 1],
            solimp=[0.95, 0.99, 0.001, 0.5, 2],
        )
        spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            gainprm=[800, 0, 0] + [0] * 7,
            biasprm=[0, -800, -20] + [0] * 7,
            ctrllimited=1,
            ctrlrange=[0, 0.05],
            forcelimited=1,
            forcerange=[-40, 40],
        )

    wrist.add_site(name="ee", pos=list(PINCH_LOCAL), size=[0.005, 0, 0], rgba=[1, 0, 0, 1], group=4)
    # Wrist camera: behind the pads, looking down between them (wrist frame: fingers along -z).
    wrist.add_camera(name="wrist", pos=[0.0, 0.07, -0.06], xyaxes=[1, 0, 0, 0, 1, -0.4], fovy=75)


def _add_table_nut_target(spec: mujoco.MjSpec) -> None:
    """Add the table, the free hex nut, the target disc and the fixed cameras.

    Args:
        spec: Scene spec, edited in place.
    """
    world = spec.worldbody
    table = world.add_body(name="table", pos=[TABLE_CENTER[0], TABLE_CENTER[1], TABLE_TOP_Z - 0.02])
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[*TABLE_HALF, 0.02],
        rgba=[0.55, 0.40, 0.28, 1],
        friction=[1.0, 0.01, 0.001],
        condim=4,
    )
    leg_half_height = (TABLE_TOP_Z - 0.04) / 2

    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        table.add_geom(
            name=f"table_leg{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[
                sx * (TABLE_HALF[0] - 0.03),
                sy * (TABLE_HALF[1] - 0.03),
                leg_half_height - (TABLE_TOP_Z - 0.02),
            ],
            size=[0.025, 0.025, leg_half_height],
            rgba=[0.3, 0.3, 0.3, 1],
            contype=0,
            conaffinity=0,
        )

    spec.assets = {f: (ASSETS / f).read_bytes() for f in ("nut_visual.stl", "nut_collision.stl")}
    spec.add_mesh(name="nut_visual", file="nut_visual.stl")
    spec.add_mesh(name="nut_collision", file="nut_collision.stl")
    nut = world.add_body(name="nut", pos=[0.45, -0.2, TABLE_TOP_Z + NUT_HALF_H + 1e-3])
    nut.add_freejoint(name="nut_free")
    nut.add_geom(
        name="nut_col",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="nut_collision",
        mass=NUT_MASS,
        friction=[1.5, 0.02, 0.002],
        condim=4,
        rgba=[0.75, 0.75, 0.8, 1],
        group=3,
        solref=[0.004, 1],
        solimp=[0.95, 0.99, 0.001, 0.5, 2],
    )
    nut.add_geom(
        name="nut_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="nut_visual",
        rgba=[0.7, 0.7, 0.75, 1],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0,
    )
    target = world.add_body(name="target", mocap=True, pos=[0.45, -0.35, TABLE_TOP_Z + 1e-3])
    target.add_geom(
        name="target_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.02, 0.0005, 0],
        rgba=[0.1, 0.9, 0.2, 0.6],
        contype=0,
        conaffinity=0,
        group=2,
    )

    for name, pos in STATIC_CAMERAS.items():
        world.add_camera(
            name=name, pos=pos, mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="table"
        )


def build_spec() -> mujoco.MjSpec:
    """Load the vendor ADAM-U scene and apply the five changes listed in the module docstring."""
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3

    for joint in list(spec.joints):
        if joint.name == "floating_base":
            spec.delete(joint)

    # Gravity compensation is set before the table and nut exist, so it covers the robot only.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0

    _convert_motors_to_servos(spec)
    _add_jaw_gripper(spec)
    _add_table_nut_target(spec)
    return spec


def build_model() -> mujoco.MjModel:
    """Compile the pick-and-place scene."""
    return build_spec().compile()
