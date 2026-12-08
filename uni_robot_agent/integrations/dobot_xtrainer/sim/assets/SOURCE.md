# Upstream Dobot Nova 2 & X-Trainer Asset Provenance

## Upstream Sources

1. **Dobot-Arm/DOBOT_6Axis_ROS2_V4** (`https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4`, `cra_description/urdf/nova2_robot.xacro`, pinned revision `0f21e9839888f188ac06b0a9fea622d13a29a74f`)
   - Source of official Dobot Nova 2 6-DOF kinematics, link transforms, joint limits, and STL visual meshes (`base_link.STL`, `Link1.STL` .. `Link6.STL`).
2. **shiuhou/mujoco-nova-mujoco** (`https://github.com/shiuhou/mujoco-nova-mujoco`, branch `main`)
   - Mirrored official Nova 2 STL visual meshes (`meshes/*.STL`), `UPSTREAM_LICENSE`, MuJoCo Nova 2 link proxy bounds (`nova2.xml`), and nominal gripper baseline (`95 mm` max stroke).
3. **Optional Local X-Trainer CAD Override** (`scripts/dobot_xtrainer/import_xtrainer_step.py`):
   - Users with a local SolidWorks/STEP assembly of the Dobot X-Trainer workstation can export grouped binary STLs under `meshes/xtrainer/` and `xtrainer_cad_geometry.json` (both excluded from Git via `.gitignore`).
   - When absent, `sim/scene.py` automatically falls back to proportional procedural workstation/gantry/gripper geometry while retaining identical arm mounts (`left=(+0.05, +0.53, -0.04)`, `right=(+0.05, -0.53, -0.04)`), `0.70 m × 0.70 m` workspace mat, D405 camera extrinsics, and gripper contact pads.
   - Optional exported files under `meshes/xtrainer/`:
     - `frame_silver.stl`: 4040 aluminum camera gantry extrusions, corner brackets, and baseplate metalwork
     - `plates_dark.stl`: anodized Nova 2 arm mounting plates, master arm bases/plates, and gantry brackets
     - `eva_mat.stl`: `0.70 m × 0.70 m` EVA tabletop mat (top surface aligned to world `z = 0.0`)
     - `control_box.stl`: rear controller chassis
     - `master_arms.stl`: front teleoperation master arms
     - `accents.stl`: dual E-stop switch boxes, signal beacon, and overhead RealSense D405 housing
     - `gripper_body.stl`, `gripper_finger_a.stl`, `gripper_finger_b.stl`: slave parallel-jaw gripper and wrist RealSense D405 mount relative to `Link6` flange (`202 mm` flange-to-tip, `187 mm` nominal grasp center)
4. **embodied-dobot/x-trainer** (`https://github.com/embodied-dobot/x-trainer`) and **HuggingFace Dobot-robot/X-trainer**
   - Source of dual-arm X-Trainer 14-DOF state/action layout (`left_j1..6`, `left_gripper`, `right_j1..6`, `right_gripper`), three RealSense D405 camera roles (`top`, `left_wrist`, `right_wrist`), and 640x480 camera resolution conventions.
5. **kiramint/xtrainer_ros2_sdk** (`https://github.com/kiramint/xtrainer_ros2_sdk`, `xtrainer_description/urdf/x_trainer.urdf`, pinned revision `6a55d89cddb4a4d1c6cd449ed3ca39ef35226a03`)
   - Vendored at `urdf/x_trainer.urdf` as the dual-arm ROS2/MoveIt kinematic reference used for `easy_handeye2` hand-eye calibration (`base_link`, `L1_6`, `L2_6`, `L1_gripper_tip`/`L2_gripper_tip` at `+0.195 m` along `L*_6 +Z`).
   - Exact verified rigid-body frame correspondence to canonical MuJoCo `world` (`EVA` mat center `z=0`):
     - `T_world_from_urdf_base`: `Rz(-90 deg)` with translation `[+0.05, +0.53, -0.04] m` (both share exact `1.06 m` arm base spacing and identical 6-DOF Nova 2 joint directions).
     - `T_mj_left_Link6_from_L1_6`: `Rz(-90 deg)`, `dz = -0.000261 m`; `T_mj_right_Link6_from_L2_6`: `Rz(+90 deg)`, `dz = -0.000261 m`.
   - Local station-specific `easy_handeye2` `.calib` files can be converted via `scripts/dobot_xtrainer/import_handeye_calib.py` into gitignored `xtrainer_handeye_calibration.json` (auto-loaded by `sim/scene.py` and accepted via `--calibration` by both `mujoco_server.py` and `environment/server.py --mode direct`).

## License

The vendored Nova 2 STL meshes under `meshes/` are distributed under the MIT License (`UPSTREAM_LICENSE`, Copyright (c) 2026 Dobot).

## Provenance: Verified Parameters vs Simulation Engineering Assumptions

| Parameter | Classification | Notes |
|---|---|---|
| Nova 2 link transforms & joint limits | Verified upstream | From official `DOBOT_6Axis_ROS2_V4` `nova2_robot.xacro` / `nova2.xml`. |
| Dual-arm base mounts (`x=0.05, y=±0.53, z=-0.04`), gantry, EVA mat, slave gripper & D405 CAD extrinsics | Verified from STEP CAD | Extracted from the official X-Trainer workstation CAD assembly into canonical world coordinates (`EVA` top `z = 0.0`). |
| 14-DOF state/action layout & 3 camera names | Verified upstream | Matches `Dobot-robot/X-trainer`, `embodied-dobot/x-trainer`, and hardware `XTrainerActorBackend`. |
| Parallel gripper max opening (`0.095 m`) & `solref`/`solimp` contact tuning | Simulation engineering | Tuned for stable MuJoCo friction-contact grasping (`elliptic` cone, `implicitfast`, `timestep=0.002`). |
