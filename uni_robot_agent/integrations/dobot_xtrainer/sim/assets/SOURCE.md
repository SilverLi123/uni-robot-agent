# Upstream Dobot Nova 2 & X-Trainer Asset Provenance

## Upstream Sources

1. **Dobot-Arm/DOBOT_6Axis_ROS2_V4** (`https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4`, `cra_description/urdf/nova2_robot.xacro`, pinned revision `0f21e9839888f188ac06b0a9fea622d13a29a74f`)
   - Source of official Dobot Nova 2 6-DOF kinematics, link transforms, joint limits, and STL visual meshes (`base_link.STL`, `Link1.STL` .. `Link6.STL`).
2. **shiuhou/mujoco-nova-mujoco** (`https://github.com/shiuhou/mujoco-nova-mujoco`, branch `main`)
   - Mirrored official Nova 2 STL visual meshes (`assets/*.STL`), `ASSET_LICENSE`, MuJoCo Nova 2 link proxy bounds (`nova2.xml`), parallel-jaw gripper benchmark geometry (`scenes/benchmark_v0/gripper.xml`), and nominal gripper baseline (`gripper_calibration.yaml`: 95 mm max opening, 197 mm nominal flange-to-grasp-center seed).
3. **embodied-dobot/x-trainer** (`https://github.com/embodied-dobot/x-trainer`) and **HuggingFace Dobot-robot/X-trainer** (`https://huggingface.co/datasets/Dobot-robot/X-trainer`)
   - Source of dual-arm X-Trainer 14-DOF state/action layout (`left_j1..6`, `left_gripper`, `right_j1..6`, `right_gripper`), three RealSense D405 camera roles (`top`, `left_wrist`, `right_wrist`), and 640x480 camera resolution conventions.

## License

The vendored Nova 2 STL meshes under `meshes/` are distributed under the MIT License (`UPSTREAM_LICENSE`, Copyright (c) 2026 Dobot).

## File SHA-256 Checksums

- `meshes/base_link.STL` (308,184 B): `944a15e41eccba51aada79332f66703b641c9e1f46ecdd5fe9f0f2e775f0cc2d`
- `meshes/Link1.STL` (470,484 B): `dfa2d03d4d5ef76a16874af3db8303b8ab642182a22d27856b0d16515b710c79`
- `meshes/Link2.STL` (578,484 B): `83f56d3e22493104861db5d3ccc75f95f60f74a16b730381a1e6e58bd8fbb6c2`
- `meshes/Link3.STL` (580,284 B): `a5d536e9807eaee98bee06b504d42e305389b9284494ffbe970ad333b6db2c86`
- `meshes/Link4.STL` (697,584 B): `c62ef326c5f9b7cc2ae314e4592084a9fd5d312f2783cf28a36ea2f52dae0178`
- `meshes/Link5.STL` (727,584 B): `fff9c1170d17d237b157ae2f2ea8fdb05febaedbe9072872b9d4f3e83659dcc8`
- `meshes/Link6.STL` (225,784 B): `872a1c4fa13b45749a482e8c26c2d9144f1f6d8d49dd1109e10c6345f19d197c`
- `UPSTREAM_LICENSE` (1,081 B): `1f11e8247c5ef61f89352c934e79ebd9b375bbd8947b79c42201c69d99d0073e`

## Provenance: Verified Parameters vs Simulation Engineering Assumptions

| Parameter | Classification | Notes |
|---|---|---|
| Nova 2 link transforms & joint limits | Verified upstream | From official `DOBOT_6Axis_ROS2_V4` `nova2_robot.xacro` / `nova2.xml`. |
| 14-DOF state/action layout & 3 camera names | Verified upstream | Matches `Dobot-robot/X-trainer`, `embodied-dobot/x-trainer`, and hardware `XTrainerActorBackend`. |
| Parallel gripper stroke (`0.095 m`) & nominal TCP offset (`0.197 m`) | Verified nominal baseline | `gripper_calibration.yaml` / `benchmark_v0/gripper.xml` (`physically_verified: false`). |
| Dual-arm base mounting spacing (`y = ±0.34 m`, `x = -0.22 m`) | Simulation assumption | Dual-arm tabletop envelope tuned for shared forward bimanual workspace; real rig base offsets require hardware calibration. |
| Camera poses (`top`, `left_wrist`, `right_wrist`) & pinhole `fovy=58 deg` | Simulation assumption | Matches D405 vertical FOV (~58 deg at 640x480); extrinsics are simulation engineering placements, not real-rig hand-eye calibration. |
| Finger pad friction, contact `solref`/`solimp`, and task cube masses | Simulation engineering | Tuned for stable MuJoCo contact grasping (`elliptic` cone, `implicitfast`, `timestep=0.002`). |
