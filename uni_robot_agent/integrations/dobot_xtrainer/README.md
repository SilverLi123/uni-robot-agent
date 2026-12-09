# `dobot_xtrainer` Integration (MuJoCo Physics Sim + Hardware `readonly`/`hybrid`)

Official `uni-robot-agent` integration for the 14-DOF dual-arm **Dobot X-Trainer** platform, supporting both:
1. **MuJoCo Dual-Arm Physics Simulation** (`EpisodeInfo`, protocol `4`): `direct` (`move`/`grasp`/`release`/`hold`), `clean`, `hybrid_direct` (`Direct` + `actor_act`), and `readonly`, with calibrated 640x480 RGB-D cameras, pinhole projection (`locate(method="pixels")`), multi-view triangulation (`locate(method="triangulate")`), optional SAM3 segmentation (`locate(method="segment")`), IK + collision preflight, friction contact grasping, and an independent physics task evaluator.
2. **Real / Fake Hardware Device Service** (`DeviceEpisodeInfo`, `devices-1`): `readonly` telemetry (fail-closed zero motor enable) and `hybrid` (`actor_act` over `CoordinatedDeviceStep` gated behind explicit `--execute`).

## Architecture

```text
+----------------------------------------------------------------------------------+
| macOS / Local Host: uni-robot-agent CLI / Session                                |
|  ClaudeCodeAgent -> ReplanningToolExecutor -> Live Web Dashboard (--monitor)     |
|  - readonly:      skills + capture_scene + finish                                |
|  - direct:        skills + scene (RGB-D/triangulate/SAM3 locate) + gripper       |
|  - hybrid:        + actor_act (DobotXTrainerBinding -> DeviceEpisodeInfo)        |
|  - hybrid_direct: + actor_act (DobotXTrainerSimBinding -> EpisodeInfo)           |
+--------------------+--------------------------------+----------------------------+
                     | HTTP (EpisodeInfo / DeviceEpisodeInfo)
                     v                                | HTTP (Actor v3 / Perception)
+----------------------------------------------+      v
| Sim / Robot Host (macOS / Linux / WSL2)      |   +-------------------------------+
|  Option A: MuJoCo EnvironmentService (:18761)|   | ActorService (--backend xtrainer)
|   -> DobotXTrainerMuJoCoAdapter              |   | PerceptionService (SAM3 /seg) |
|   -> DobotXTrainerMuJoCoSimulator            |   +-------------------------------+
|      - Dual Nova 2 URDF kinematics + STL     |
|      - D405 RGB-D + exact intrinsic/extrinsic|
|      - Independent physics task evaluator    |
|  Option B: Hardware EnvironmentService (:18760)
|   -> DobotTcpArm (29999/30003) + Feetech     |
+----------------------------------------------+
```

## Real Hardware Parameters vs Simulation Assumptions

Physical robot readiness requires hardware calibration; the MuJoCo scene separates verified upstream constants from simulation engineering parameters:

| Parameter | Source / Status | Value / Notes |
|---|---|---|
| Nova 2 link transforms & joint limits | **Verified upstream** (`DOBOT_6Axis_ROS2_V4` `nova2_robot.xacro` rev `0f21e983`) | 6-DOF link offsets/rotations, official `base_link.STL`..`Link6.STL` visual meshes, joint limits `[+-6.28, +-3.14, +-2.79, +-6.28, +-6.28, +-6.28]` rad |
| 14-DOF state/action layout | **Verified upstream** (`embodied-dobot/x-trainer`, `Dobot-robot/X-trainer`) | Ordered `left_j1..6`, `left_gripper`, `right_j1..6`, `right_gripper` (`0=closed`, `1=open`) |
| Parallel gripper stroke & nominal TCP | **CAD nominal + sim stroke** (`scene.py` / optional `xtrainer_cad_geometry.json`, `physically_verified: false`) | Nominal flange-to-grasp-center `0.187 m` along `Link6 +Z` (`flange_to_tip_m = 0.202 m`); max parallel jaw opening `0.095 m` (`GRIPPER_HALF_STROKE_M = 0.0475 m`) |
| Camera names, resolution, vertical FOV | **Verified upstream** (RealSense D405 spec) | `top`, `left_wrist`, `right_wrist` at `640x480`, `fovy = 58 deg` |
| Dual-arm base mounts on workbench | **CAD nominal** (`scene.py` / optional `xtrainer_cad_geometry.json`) | Left mount `[0.05, +0.53, -0.04] m` (`yaw = 0`, `quat_wxyz = [1, 0, 0, 0]`), Right mount `[0.05, -0.53, -0.04] m` (`yaw = pi`, `quat_wxyz = [0, 0, 0, 1]`) over the `0.70 x 0.70 m` EVA mat (`z = 0.0 m`) |
| Camera extrinsic mounting poses | **CAD nominal** (not physical hand-eye calibration) | Fixed gantry `top` at `[-0.48755, 0.0425, 0.91207] m` (`forward = [0.66913, 0.0, -0.74314]`, `up = [0.74314, 0.0, 0.66913]`); wrist D405 cameras on `Link6` at `[-0.003, 0.0863, 0.04022] m` (`forward = [0.0, -0.01898, 0.99982]`, `up = [0.0, -0.99982, -0.01898]`), facing symmetrically inward at home |
| Contact pads, colliders & tabletop props | **Simulation engineering + CAD static boxes** | Box proxy link colliders (`mujoco_nova2`), CAD aluminum gantry & control-box static colliders (`DEFAULT_STATIC_COLLIDERS`), optional CAD workstation/gripper STLs with procedural visual fallback, pad friction `1.4` (`condim=4`), `0.05 m` cubes (`0.08 kg`), `implicitfast` @ `25 Hz` |

## Quick Start

### 1. Install MuJoCo Simulation Extra

```bash
uv pip install -e ".[dobot_xtrainer_sim]"
```

### 2. Local macOS Run (MuJoCo Direct + RGB-D + Live Dashboard)

Terminal 1 (MuJoCo physics & RGB-D environment):

```bash
./scripts/dobot_xtrainer/start_mujoco_server.sh \
  --robot-id xtrainer-mujoco-01 \
  --task-preset pick_place_red_cube \
  --port 18761
```

Available MuJoCo `--task-preset` scenarios (each with an independent physics evaluator):
- `pick_place_red_cube`: Single-arm pick-and-place of the red cube into the green square.
- `dual_arm_sort`: Red/blue cubes on opposite sides; pick the red cube to the center green square.
- `dual_arm_bimanual_sort`: Bimanual sorting requiring **both** arms (`left` places `red_cube` in `red_target_zone`, `right` places `blue_cube` in `blue_target_zone`).
- `dual_arm_handover`: Far-left to far-right transfer requiring finger contact by **both** `left` and `right` arms.
- `stack_red_on_blue`: Stack `red_cube` stably on top of `blue_cube` with XY alignment and vertical stacking verification.
- `obstacle_pick_place`: Pick the cylindrical `amber_cylinder` and carry it over an `8 cm` tabletop divider barrier (`center_barrier`, enforced by collision preflight) into the target square.
- `unscrew_bottle_cap`: Bimanual bottle-cap unscrewing with real MuJoCo helical screw-thread coupling (`4.5 mm/rad` pitch, auto-disengaging at `>= 169°`); requires one arm to stabilize the free-standing water bottle while the other unscrews and places the orange cap onto the target square.

By default, `mujoco_server.py`, `start_mujoco_server.sh`, and `server.py --mujoco` match the real `X-Trainer-Pi05-Lerobot/deploy/xtrainer/real/` driver out of the box with no extra flags: calibrated **RGB-only** (`has_depth=False`), **`33.0 Hz`** control frequency, **`XTRAINER_RESET_POSE`** initial posture, and the local lab hand-eye calibration (`xtrainer_handeye_calibration.json` when present). Optional ablation/robustness flags include:
- `--depth` / `--init-pose home`: Opt into simulated metric depth or the hovering tabletop start posture for ablations.
- `--randomize-xy-m 0.03 --scene-seed 42`: Deterministic tabletop object XY jitter with obstacle/zone clearance checks.
- `--cal-pos-noise-m 0.008 --cal-rot-noise-deg 1.5 --depth-noise-m 0.003 --depth-bias-m 0.002 --noise-seed 7`: Injects fixed per-episode camera extrinsic calibration error and per-frame depth noise/bias without modifying ground-truth physics.

Terminal 2 (Agent + live Web Dashboard at `http://127.0.0.1:18770`):

```bash
ENV_URL=http://127.0.0.1:18761 \
ROBOT_ID=xtrainer-mujoco-01 \
TOOL_PROFILE=direct \
./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent claude_code --model "$UNI_ROBOT_AGENT_MODEL"
```

### 3. Windows WSL2 / Docker Server via SSH + Mac Remote Agent & Dashboard

The local Git history keeps the Hybrid baseline cleanly separable from Direct/MuJoCo development:
- **Hybrid rollback checkpoint**: branch `feature/dobot-xtrainer` and tag `dobot-xtrainer-hybrid-v1`
- **Direct + MuJoCo development branch**: `feature/dobot-xtrainer-direct`

To reuse an existing MuJoCo / Docker environment on a **Windows WSL2 / Linux server** from macOS over SSH:

```bash
# 1. Inspect remote OS, GPU/EGL/OSMesa, MuJoCo Python environments, and Docker containers
REMOTE_HOST=<user>@<host> REMOTE_PORT=22 ./scripts/dobot_xtrainer/remote_wsl_deploy.sh probe

# 2. Sync uni-robot-agent changes (excluding .git, .venv, tests, outputs)
REMOTE_HOST=<user>@<host> REMOTE_PORT=22 ./scripts/dobot_xtrainer/remote_wsl_deploy.sh sync

# 3. Verify remote MuJoCo + GL rendering
REMOTE_HOST=<user>@<host> REMOTE_PORT=22 ./scripts/dobot_xtrainer/remote_wsl_deploy.sh test-remote

# 4. Start the MuJoCo simulation server remotely (pass DOCKER_CONTAINER=<name> if using Docker)
REMOTE_HOST=<user>@<host> REMOTE_PORT=22 ./scripts/dobot_xtrainer/remote_wsl_deploy.sh start-sim

# 5. Forward port 18761 over SSH to macOS
REMOTE_HOST=<user>@<host> REMOTE_PORT=22 ./scripts/dobot_xtrainer/remote_wsl_deploy.sh tunnel
```

If using Docker instead of an existing WSL2 Python environment, build from `scripts/dobot_xtrainer/Dockerfile.mujoco`:

```bash
docker build -f scripts/dobot_xtrainer/Dockerfile.mujoco -t xtrainer-mujoco:latest .
docker run -d --name xtrainer-sim -p 18761:18761 xtrainer-mujoco:latest
```

Then run Direct mode (no Pi0.5/VLA required) + Web Dashboard (`http://127.0.0.1:18770`) on **macOS**:

```bash
ENV_URL=http://127.0.0.1:18761 \
ROBOT_ID=xtrainer-mujoco-01 \
TOOL_PROFILE=direct \
./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent claude_code --model "$UNI_ROBOT_AGENT_MODEL"
```

Pass `SAM3_URL=http://<host>:<port>` if a SAM3 `PerceptionService` is running, or `ACTION_MODEL_URL=http://<host>:8601` + `TOOL_PROFILE=hybrid_direct` with `./scripts/dobot_xtrainer/start_xtrainer_actor.sh` for Hybrid Pi0.5 + Direct control.

### 4. Bottom-Layer Device Interface Parity (`X-Trainer-Pi05-Lerobot`) & Hardware `readonly`/`hybrid`

Both real hardware (`X-Trainer-Pi05-Lerobot/deploy/xtrainer/real/`) and MuJoCo (`sim/devices.py` `build_mujoco_xtrainer_devices`) expose the identical bottom-layer `left_arm` / `right_arm` (`.enable()`, `.disable()`, `.read_joints()`, `.move_joints()`), `left_gripper` / `right_gripper` (`.read()`, `.write()`), `cameras` (`.read_rgb()`), and `XTRAINER_RESET_POSE` contract. You can test the `DeviceEpisodeInfo` server locally against MuJoCo with `--mujoco`:

```bash
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --mujoco --execute --robot-id xtrainer-01 \
  --output-dir outputs/xtrainer_mj_dev \
  --instruction "Test MuJoCo via the DeviceEpisodeInfo adapter." --port 18760
```

Real hardware continues to default to `--tool-profile readonly` (`execute=False`, zero motor enable) and rejects `--tool-profile hybrid` unless the hardware server was started with explicit `--execute`.

### 5. Hardware Direct Control Framework (`--mode direct` + Calibration Manifest)

`environment/server.py` also supports `--mode direct`, which wraps the identical bottom-layer `left_arm` / `right_arm`, `left_gripper` / `right_gripper`, and `cameras` handles behind `DobotXTrainerDirectAdapter` (`EpisodeInfo`, protocol `4`) using:
- A typed JSON calibration manifest (`environment/calibration.py`, `XTrainerCalibrationManifest`, schema `xtrainer-cal-v1`) holding base mounts, gripper TCP/opening model, workspace bounds, and per-camera intrinsics & `T_mount_from_optical` (`world`, `left_link6`, `right_link6`).
- A lazy kinematic-only MuJoCo model for live FK (`control_pose` + wrist camera `T_world_from_optical`), bounded DLS/native IK, workspace bounds enforcement, and self/inter-arm/gantry/workbench collision preflight before any `move_joints()` call.
- A fail-closed physical calibration gate: when running on real hardware (`physical_hardware=True`) with `--execute`, startup is refused unless the manifest sets `physically_verified: true` (or `--allow-unverified-calibration` is passed explicitly).

Offline dry-run with fake hardware or MuJoCo bottom-layer devices (zero physical motors):

```bash
# Fake hardware dry-run (calibrated synthetic RGB, manifest FK extrinsics)
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --mode direct --fake-hardware --execute --robot-id xtrainer-direct-fake \
  --output-dir outputs/xtrainer_direct_fake \
  --instruction "Test hardware Direct adapter on fake devices." --port 18760

# MuJoCo bottom-layer device dry-run (full physics + RGB-D through hardware Direct adapter)
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --mode direct --mujoco --execute --robot-id xtrainer-direct-mj \
  --output-dir outputs/xtrainer_direct_mj \
  --instruction "Test hardware Direct adapter on MuJoCo devices." --port 18760
```

When hardware calibration is completed, pass `--calibration /path/to/station_calibration.json` (with `physically_verified: true`) without changing any control or tool code.

If your station uses ROS2 `easy_handeye2` calibrated against the vendored `sim/assets/urdf/x_trainer.urdf` (from `kiramint/xtrainer_ros2_sdk`), convert the three `.calib` files directly into an `xtrainer-cal-v1` manifest (auto-loaded by MuJoCo simulation and accepted by `--mode direct --calibration`):

```bash
.venv/bin/python scripts/dobot_xtrainer/import_handeye_calib.py \
  --top /path/to/top_cam_cal.calib \
  --left /path/to/left_cam_cal.calib \
  --right /path/to/right_cam_cal.calib \
  --station-id xtrainer-lab-01
```

This writes gitignored `uni_robot_agent/integrations/dobot_xtrainer/sim/assets/xtrainer_handeye_calibration.json`. Both `mujoco_server.py` (which auto-loads it unless `--cad-nominal-cameras` is passed) and `environment/server.py --mode direct --calibration ...` then share the exact hardware camera extrinsics, mirror-symmetric `XTRAINER_RESET_POSE` arm geometry, and `Rz(±90 deg)` gripper flange alignment.

## Safety Invariants

- **Fail-closed `readonly` & `--execute` gates**: Connecting `hybrid`/`direct` to an `execute=False` server fails startup before any motion can occur.
- **Collision & limit preflight**: Both `PoseCommand` and `JointCommand` are validated on a scratch `MjData` (`mj_collision` + joint limits + jump caps) before stepping live MuJoCo state.
- **No privileged truth leakage**: `EnvironmentState` never exposes object poses or evaluator flags; `evaluate_task()` runs only at `finish()`.
- **Fail-closed hardware teardown**: Real/fake hardware server disables all enabled arms in both `finish()` and `close()`.

## Observed Verification Results

All checks below ran on macOS ARM64 (Python 3.12.16, `mujoco 3.17.0`); hardware protocol checks used loopback TCP/serial/WebSocket mocks (no physical motors connected):

| Check / Test | Result | Key Observed Evidence |
|---|---|---|
| `doctor --integration dobot_xtrainer` | PASS | `19 ok, 2 warnings, 0 failures, 2 skipped`; lazy MuJoCo import preserved |
| `scripts/validation/tool_composition.py` | PASS | `8/8` tests (`0.270s`) covering `direct`, `hybrid`, `clean`, and lazy native imports |
| `tests/test_dobot_xtrainer.py` (Route A regression) | PASS | `4/4` tests (`2.289s`): `readonly` + `--execute` gate, loopback Dobot TCP + SMS/STS + WebSocket Pi0.5, Dashboard HTTP 200 |
| `tests/test_mock_robot.py` (baseline regression) | PASS | `6/6` tests (`1.913s`) |
| `tests/test_dobot_xtrainer_mujoco.py` (MuJoCo sim suite) | PASS | `6/6` tests (`7.607s`): FK/IK (`<1 mm`), table/inter-arm collision rejection, RGB-D `pixels` + 2-view `triangulate` + live HTTP `PerceptionService` `segment`, friction contact pick-and-place (`task_success=True`), Hybrid `actor_act` + FK preview + Dashboard, fault replanning, and `DeviceEpisodeInfo` device-interface parity (`build_mujoco_xtrainer_devices`) |
| `tests/verify_dobot_xtrainer_mujoco_e2e.py` (Claude SDK E2E) | PASS (`TASK: PASS`) | Scenario A: `16` turns (`85.2s`), `locate` + contact grasp/lift (`z_max=0.139 m`) + place (`4.4 mm` XY error), `task_success=True`, `65` Dashboard frames. Scenario B (`fault_on_step=3`): `17` turns (`72.7s`), autonomous `capture_scene` replan recovery, `1.1 mm` XY error, `74` Dashboard frames, `task_success=True` |
