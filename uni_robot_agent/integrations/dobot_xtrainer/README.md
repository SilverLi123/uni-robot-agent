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
| Parallel gripper stroke & nominal TCP | **Verified baseline** (`mujoco-nova-mujoco` `gripper_calibration.yaml`, `physically_verified: false`) | Max jaw opening `0.095 m`, nominal flange-to-grasp-center `0.197 m` along `Link6 +Z` |
| Camera names, resolution, vertical FOV | **Verified upstream** (RealSense D405 spec) | `top`, `left_wrist`, `right_wrist` at `640x480`, `fovy = 58 deg` |
| Dual-arm base spacing on workbench | **Simulation assumption** | Left mount `[-0.22, +0.34, 0.0] m`, Right mount `[-0.22, -0.34, 0.0] m` for bimanual reachability |
| Camera extrinsic mounting poses | **Simulation assumption** | Fixed `top` at `[0.52, 0.0, 0.72] m`; wrist cameras at `[0.0, -0.068, 0.045] m` on `Link6`; not hardware hand-eye calibration |
| Contact pads & tabletop props | **Simulation engineering** | Box proxy link colliders (`mujoco_nova2`), pad friction `1.4` (`condim=4`), `0.05 m` cubes (`0.08 kg`), `implicitfast` @ `25 Hz` |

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

Terminal 2 (Agent + live Web Dashboard at `http://127.0.0.1:18770`):

```bash
ENV_URL=http://127.0.0.1:18761 \
ROBOT_ID=xtrainer-mujoco-01 \
TOOL_PROFILE=direct \
./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent claude_code --model "$UNI_ROBOT_AGENT_MODEL"
```

### 3. Windows WSL2 / Linux Server Sim + Mac Remote Agent & Dashboard

On the **Linux / Windows WSL2 server** (bind `0.0.0.0` and set `MUJOCO_GL`):

```bash
# Linux NVIDIA GPU: MUJOCO_GL=egl
# Headless CPU / WSL2 (with OSMesa installed): MUJOCO_GL=osmesa
MUJOCO_GL=egl HOST=0.0.0.0 PORT=18761 \
./scripts/dobot_xtrainer/start_mujoco_server.sh --robot-id xtrainer-mujoco-01
```

On Windows hosts running WSL2, either forward the port from Windows (`netsh interface portproxy add v4tov4 listenport=18761 listenaddress=0.0.0.0 connectport=18761 connectaddress=<WSL2_IP>`) or tunnel over SSH from macOS:

```bash
ssh -N -L 18761:127.0.0.1:18761 <user>@<linux-or-wsl2-host>
```

Then run the Agent + Dashboard on **macOS**:

```bash
ENV_URL=http://127.0.0.1:18761 \
ROBOT_ID=xtrainer-mujoco-01 \
TOOL_PROFILE=direct \
./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent claude_code --model "$UNI_ROBOT_AGENT_MODEL"
```

Pass `SAM3_URL=http://<host>:<port>` if a SAM3 `PerceptionService` is running, or `ACTION_MODEL_URL=http://<host>:8601` + `TOOL_PROFILE=hybrid_direct` with `./scripts/dobot_xtrainer/start_xtrainer_actor.sh` for Hybrid Pi0.5 + Direct control.

### 4. Hardware `readonly` / `hybrid` Mode (`DeviceEpisodeInfo`)

Real hardware continues to default to `--tool-profile readonly` (`execute=False`, zero motor enable) and rejects `--tool-profile hybrid` unless the hardware server was started with explicit `--execute`:

```bash
# Observation-only telemetry (safe default)
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --robot-id xtrainer-01 \
  --left-robot-ip 192.168.5.1 --right-robot-ip 192.168.5.2 \
  --left-gripper-port /dev/ttyUSB1 --right-gripper-port /dev/ttyUSB0 \
  --output-dir outputs/xtrainer_real_ro \
  --instruction "Inspect Dobot X-Trainer telemetry." --port 18760
```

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
| `scripts/validation/tool_composition.py` | PASS | `8/8` tests (`0.304s`) covering `direct`, `hybrid`, `clean`, and lazy native imports |
| `tests/test_dobot_xtrainer.py` (Route A regression) | PASS | `4/4` tests (`2.293s`): `readonly` + `--execute` gate, loopback Dobot TCP + SMS/STS + WebSocket Pi0.5, Dashboard HTTP 200 |
| `tests/test_mock_robot.py` (baseline regression) | PASS | `6/6` tests (`1.755s`) |
| `tests/test_dobot_xtrainer_mujoco.py` (MuJoCo sim suite) | PASS | `5/5` tests (`8.307s`): FK/IK (`<1 mm`), table/inter-arm collision rejection, RGB-D `pixels` + 2-view `triangulate` + live HTTP `PerceptionService` `segment`, friction contact pick-and-place (`task_success=True`), Hybrid `actor_act` + FK preview + Dashboard, fault replanning |
| `tests/verify_dobot_xtrainer_mujoco_e2e.py` (Claude SDK E2E) | PASS (`TASK: PASS`) | Scenario A: `16` turns (`85.2s`), `locate` + contact grasp/lift (`z_max=0.139 m`) + place (`4.4 mm` XY error), `task_success=True`, `65` Dashboard frames. Scenario B (`fault_on_step=3`): `17` turns (`72.7s`), autonomous `capture_scene` replan recovery, `1.1 mm` XY error, `74` Dashboard frames, `task_success=True` |
