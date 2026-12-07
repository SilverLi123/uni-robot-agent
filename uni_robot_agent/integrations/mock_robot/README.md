# `mock_robot` Integration

Lightweight dual-arm simulated integration for `uni-robot-agent` that reuses the official `Session`, `ReplanningToolExecutor`, shared `GripperTools` (`DIRECT_TOOLS` / `CLEAN_TOOLS`), `EnvironmentService`, Web Dashboard (`LiveMonitor` / `monitor`), and ARX ONE's `BodyServer` + `FakeArmDriver`—without heavy simulator/ML dependencies or real robot hardware.

## Architecture

```text
+-----------------------------------------------------------------------------+
| uni-robot-agent CLI / Python SDK (Session)                                  |
|  ClaudeCodeAgent -> ProviderGateway (passthrough.messages)                  |
|                  -> ReplanningToolExecutor (replanning mode)                |
|                  -> DIRECT_TOOLS / CLEAN_TOOLS                              |
|                     (move, grasp, release, hold, capture_scene,             |
|                      view_env_state, locate, list/read_skill, finish)       |
+--------------------------------------+--------------------------------------+
                                       | HTTP (EnvironmentClient /v4)
                                       v
+-----------------------------------------------------------------------------+
| EnvironmentService (FastAPI + ArtifactStore + SnapshotStore)                |
|  -> MockRobotAdapter (workspace & inter-arm collision preflight,            |
|                       wholepath/stepwise execution, fault injection)        |
|     ├── BodyServer + InProcessClient + ControlSession -> FakeArmDriver      |
|     │     (left_arm, right_arm: 6-DOF joints, EEF pose, gripper opening)    |
|     └── Synthetic RGB Renderer (PIL + NumPy: top, left_wrist, right_wrist,  |
|                                 calibrated pinhole K + SE(3) extrinsics)    |
+-----------------------------------------------------------------------------+
                                       ^
                                       | reads trajectory.jsonl + artifacts
                                       +--- Web Dashboard (LiveMonitor / monitor)
```

## Quick Start

Set model environment variables (never commit or log API keys):

```bash
export UNI_ROBOT_AGENT_MODEL="<your-model>"
export UNI_ROBOT_AGENT_PROVIDER_URL="<your-provider-url>"
export UNI_ROBOT_AGENT_API_KEY="<your-api-key>"
```

1. **Start the mock environment service:**

```bash
.venv/bin/python -m uni_robot_agent.integrations.mock_robot.environment.server \
  --output-dir outputs/mock_env \
  --run-id mock-run-1 \
  --instruction "Move left arm to [0.42, 0.22, 0.28, 0, 0, 0], close left gripper, verify, and finish." \
  --port 18760
```

Add `--fault-on-move-call 1` to inject a recoverable `tracking_interrupted` partial motion on the first `move` call.

2. **Run the official agent with live Web Dashboard:**

```bash
.venv/bin/uni-robot-agent run \
  --integration mock_robot \
  --agent claude_code \
  --model "$UNI_ROBOT_AGENT_MODEL" \
  --env-url http://127.0.0.1:18760 \
  --no-sam3 \
  --tool-return-mode immediate \
  --monitor --monitor-host 127.0.0.1 --monitor-port 8765 \
  --output-dir outputs/mock_runs
```

3. **Replay recorded runs in the Web Dashboard:**

```bash
.venv/bin/uni-robot-agent monitor --run-dir outputs/mock_runs --host 127.0.0.1 --port 8765
```

4. **Run offline checks, unit tests, and live closed-loop verification:**

```bash
.venv/bin/uni-robot-agent doctor --integration mock_robot
PYTHONPATH=. .venv/bin/python scripts/validation/tool_composition.py
.venv/bin/python -m unittest discover -s tests -p "test_mock_robot.py" -v
.venv/bin/python tests/verify_mock_robot_e2e.py
```

## Verification Results

All checks below ran on macOS ARM64 (Python 3.12.16) using pure simulated devices:

| Check / Scenario | Command | Result | Key Observed Evidence |
|---|---|---|---|
| Offline doctor | `.venv/bin/uni-robot-agent doctor --integration mock_robot` | PASS | `19 ok, 2 warnings, 0 failures, 2 skipped`; `mock_robot` importable |
| Tool composition | `PYTHONPATH=. .venv/bin/python scripts/validation/tool_composition.py` | PASS | `Ran 8 tests in 0.296s (OK)` |
| Unit / Protocol / Replan / Dashboard | `.venv/bin/python -m unittest discover -s tests -p "test_mock_robot.py" -v` | PASS | `Ran 6 tests in 1.833s (OK)`: dual-arm move/grasp/release/hold, OOB & `<0.06m` separation rejected with `no_execution=true`, `tracking_interrupted` -> `capture_scene` -> replan, `unread_action_result` & `operator_required` guards, `clean` profile, Web Dashboard `/`, `/api/runs`, `/api/runs/{id}`, and media routes HTTP 200 |
| Live E2E Scenario A (Normal + Dashboard) | `.venv/bin/python tests/verify_mock_robot_e2e.py` | PASS | `6` turns, `13.7s`, sequence `capture_scene -> move -> grasp -> capture_scene -> finish`; `left=[0.42, 0.22, 0.28] (g=0.0)`, `right=[0.38, -0.22, 0.24] (g=1.0)`; `monitor.json state=finished`, `26` Dashboard frames |
| Live E2E Scenario B (Fault + Replan) | `.venv/bin/python tests/verify_mock_robot_e2e.py` | PASS | `7` turns, `16.8s`, sequence `list_skills -> read_skill x2 -> move -> capture_scene -> move -> finish`; `faults_triggered=1`, `move_calls=2`, final `left=[0.45, 0.25, 0.26]` |

## Migration Plan to Dobot X-Trainer

Grounded in `X-Trainer-Pi05-Lerobot`, migrating from `mock_robot` to physical Dobot X-Trainer hardware replaces only the integration backend/sensors while keeping `Session`, `ReplanningToolExecutor`, `DIRECT_TOOLS`, and `EnvironmentService` unchanged:

1. **14-DOF state/action layout**: Preserve X-Trainer's canonical ordering (`left_arm[0..5]` rad, `left_gripper[6]` `[0, 1]`, `right_arm[7..12]` rad, `right_gripper[13]` `[0, 1]`).
2. **Hardware drivers (`FakeArmDriver` -> `XTrainerDobotArm` + `XTrainerFeetechGripper`)**:
   - Replace `FakeArmDriver` with `deploy/xtrainer/real/hardware/dobot_xtrainer.py` (`XTrainerDobotArm` over TCP ports `29999` dashboard / `30003` motion using `GetAngle()` and `ServoJ(..., gain=500)` at ~33 Hz) and `deploy/xtrainer/real/hardware/feetech.py` (`XTrainerFeetechGripper`, IDs `21`/`22`).
   - Gate `EnableRobot()` / `DisableRobot()` behind an explicit `--execute` CLI flag and wrap `apply_action` with `XTrainerSafetyConfig` (`max_joint_delta_rad`, `max_gripper_delta`, `joint_position_limit_rad`) plus `confirm_unowned_idle` / stop-confirmation receipts (`physical_hardware=True`).
3. **Kinematics & grasp-site conversion**:
   - Add Dobot CR/Nova URDF FK/IK (e.g., damped least-squares / Pinocchio or analytical IK) plus measured `T_world_from_controller` and `T_native_from_grasp` so `PathCommand` (`wholepath`) and `PoseCommand` map world grasp-site targets to 6-DOF joint trajectories.
4. **Cameras (`renderer.py` -> `XTrainerRealSenseCamera`)**:
   - Replace synthetic frames with `deploy/xtrainer/real/hardware/realsense_camera.py` (`top` serial `409122273405`, `left_wrist` `412622272997`, `right_wrist` `412622271417`, 640x480@30fps), preserving the top-camera crop/180-deg flip convention and measured intrinsics/hand-eye extrinsics in `CameraFrame`.
5. **Optional Hybrid Pi0.5 Actor**:
   - Add a `dobot_xtrainer` `ActorBackend` + integration `action_binding` speaking X-Trainer's WebSocket + MessagePack protocol (`serve_policy.py` with guided RTC) to enable `--tool-profile hybrid` (`actor_act`) alongside Direct tools.
6. **Staged bring-up**:
   - `mock_robot` simulation -> `readonly` camera/joint telemetry check -> single-arm dry-run (`--execute` with reduced `max_joint_delta_rad` and hardware E-stop) -> dual-arm Direct + `replanning` -> Hybrid Pi0.5 closed-loop evaluation.
