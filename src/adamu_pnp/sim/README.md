# adamu_pnp.sim

The MuJoCo world: scene, Gymnasium env, task parameters, randomization, IK and a scripted expert.

## Setup

```bash
uv sync
source .venv/bin/activate
```

The vendor model must be in `pnd_mujoco/` (see the main README).

## Runners

No runner of its own. Use `from adamu_pnp import AdamUPickPlaceEnv` or `gym.make("AdamUPickPlace-v0")`. Rebuild the nut meshes in `assets/` with `python3 tools/make_nut_assets.py`.

## What is it

```mermaid
flowchart LR
  cfg[TaskConfig + Randomization] --> scene[scene.py] --> env[AdamUPickPlaceEnv]
  ik[ArmIK] --> env
  env --> obs[state, images, reward, success]
```

Changes to the vendor ADAM-U model, all made in code:

1. Fixed base, gravity compensation, and position servos on the arm, waist and neck.
2. The right hand is replaced by a parallel-jaw gripper. The dexterous hand could not lift a 16 mm flat nut.
3. Table at 0.93 m and waist leaned 0.6 rad, so the whole start and target area is in reach.
4. Nut from `challenge/nut.stl`, scaled mm to m, 25.4 g. Collision shape = convex hull.

Action: 4-d in [-1, 1], hand xyz step (up to 1.5 cm) and jaw command. IK turns the hand goal into joint targets. Policy 20 Hz, physics 500 Hz. Success: the nut rests within the tolerance of the target, after a lift of at least 3 cm and a scripted retreat of the hand.

| Module | Content |
|---|---|
| `scene.py` | Scene build from the vendor model (table, nut, target, cameras) |
| `env.py` | `AdamUPickPlaceEnv` |
| `task.py` | `TaskConfig`: reward, success rule, rate limiter |
| `randomization.py` | `Randomization` and per-episode sampling |
| `kinematics.py` | Position IK for the right arm |
| `expert.py` | Scripted state-machine expert |
| `assets/` | Nut meshes |
