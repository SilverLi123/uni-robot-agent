# `dobot_xtrainer` Integration (Readonly + Hybrid Pi0.5)

Official `uni-robot-agent` integration for the 14-DOF dual-arm **Dobot X-Trainer** platform, compatible with `X-Trainer-Pi05-Lerobot`'s hardware protocols (Dobot Dashboard/Motion TCP, Feetech SMS/STS grippers, RealSense RGB cameras) and WebSocket + MessagePack Pi0.5 policy server (`serve_policy.py` / `serve_mock_policy.py`).

## Architecture

```text
+------------------------------------------------------------------------------+
| uni-robot-agent CLI / Session (ClaudeCodeAgent -> ReplanningToolExecutor)    |
|  - readonly: list_skills, read_skill, view_env_state, capture_scene, finish  |
|  - hybrid:   + actor_act (DobotXTrainerBinding -> 14-DOF CoordinatedStep)    |
+--------------------------+-------------------------------+-------------------+
                           | HTTP (DeviceEpisodeInfo)      | HTTP (Actor v3)
                           v                               v
+--------------------------------------+   +-----------------------------------+
| EnvironmentService (/device-steps)   |   | ActorService (backend="xtrainer") |
|  -> DobotXTrainerAdapter             |   |  -> XTrainerActorBackend          |
|     (--execute gate, delta limits,   |   |     (top 20% crop + 180-deg flip, |
|      fail-closed DisableRobot)       |   |      RFC 6455 WS + MessagePack)   |
|  -> DobotTcpArm (29999 / 30003)      |   +-----------------+-----------------+
|  -> FeetechGripper (SMS/STS IDs 21/22|                     | WebSocket + MsgPack
|  -> RealSense / Synthetic RGB        |                     v
+--------------------------------------+   +-----------------------------------+
                   |                       | X-Trainer Pi0.5 serve_policy.py   |
                   v                       | (or serve_mock_policy.py)         |
     Web Dashboard (LiveMonitor / monitor) +-----------------------------------+
```

## Quick Start

### 1. Offline Dry-Run (`--fake-hardware`)

Start an observation-only (`readonly`, motors disabled) or executable fake-hardware environment:

```bash
# Observation-only default (no --execute)
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --fake-hardware --robot-id xtrainer-sim-01 \
  --output-dir outputs/xtrainer_env \
  --instruction "Inspect the Dobot X-Trainer workspace." \
  --port 18760

# Readonly agent check
.venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer --robot-id xtrainer-sim-01 \
  --tool-profile readonly --no-sam3 \
  --agent claude_code --model "$UNI_ROBOT_AGENT_MODEL" \
  --env-url http://127.0.0.1:18760 \
  --output-dir outputs/xtrainer_runs
```

### 2. Real Hardware: `readonly` Telemetry Check (Zero Motor Enable)

```bash
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --robot-id xtrainer-01 \
  --left-robot-ip 192.168.5.1 --right-robot-ip 192.168.5.2 \
  --left-gripper-port /dev/ttyUSB1 --right-gripper-port /dev/ttyUSB0 \
  --output-dir outputs/xtrainer_real_ro \
  --instruction "Observe dual-arm joints and cameras without enabling motors." \
  --port 18760
```

Attempting to connect `--tool-profile hybrid` to a server started without `--execute` is rejected before any session starts.

### 3. Real Hardware: Hybrid Pi0.5 Control (`--execute`)

1. Start the X-Trainer Pi0.5 server (`serve_policy.py` or `serve_mock_policy.py` on port `8000`).
2. Start the `xtrainer` actor bridge:

```bash
.venv/bin/python -m uni_robot_agent.services.actor.server \
  --backend xtrainer \
  --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --host 127.0.0.1 --port 8601 \
  # via TOML config with upstream_url = "ws://127.0.0.1:8000", action_horizon = 50
```

3. Start the environment server with explicit `--execute` and safety delta limits:

```bash
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --execute --robot-id xtrainer-01 \
  --left-robot-ip 192.168.5.1 --right-robot-ip 192.168.5.2 \
  --left-gripper-port /dev/ttyUSB1 --right-gripper-port /dev/ttyUSB0 \
  --max-joint-delta 0.10 --max-gripper-delta 0.30 \
  --output-dir outputs/xtrainer_real_hyb \
  --instruction "Pick and place using Pi0.5 policy chunks." \
  --port 18760
```

4. Run the agent with live Web Dashboard (`--no-vla-review` is required when using `claude_code` without a separate Responses reviewer endpoint):

```bash
.venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer --robot-id xtrainer-01 \
  --tool-profile hybrid --no-vla-review \
  --agent claude_code --model "$UNI_ROBOT_AGENT_MODEL" \
  --env-url http://127.0.0.1:18760 \
  --action-model-url http://127.0.0.1:8601 \
  --action-model-checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --no-sam3 --tool-return-mode immediate \
  --monitor --monitor-host 127.0.0.1 --monitor-port 8765 \
  --output-dir outputs/xtrainer_runs
```

## Safety Invariants

- **Default `readonly` profile**: `IntegrationSpec.default_tool_profile = "readonly"` and environment server defaults to `execute=False` (motors never enabled).
- **Fail-closed `--execute` gate**: Connecting `hybrid` to an `execute=False` environment fails session startup.
- **Pre-motion delta validation**: Every `CoordinatedDeviceStep` is checked against `joint_position_limit_rad`, `gripper_limit`, `max_joint_delta_rad`, and `max_gripper_delta` before any `ServoJ` or SMS/STS packet is sent.
- **Fail-closed `DisableRobot()`**: Both `finish()` and `close()` disable all enabled arms and report `stop.status` (`confirmed_idle`, `not_required`, or `unknown`).
- **Disclaimer**: Loopback/fake-protocol checks validate protocol wiring and safety gates only; they do not establish real-hardware readiness or physical Pi0.5 task performance.

## Verification Results

All checks below ran on macOS ARM64 (Python 3.12.16) without real robot hardware or heavy ML packages:

| Check / Test | Command | Result | Key Observed Evidence |
|---|---|---|---|
| Doctor | `.venv/bin/uni-robot-agent doctor --integration dobot_xtrainer` | PASS | `19 ok, 2 warnings, 0 failures, 2 skipped`; `dobot_xtrainer` importable |
| Unit & Protocol Suite | `.venv/bin/python -m unittest discover -s tests -p "test_dobot_xtrainer.py" -v` | PASS | `Ran 4 tests in 2.293s (OK)`: offline registry, MessagePack/JPEG/top-crop round-trip, `readonly` + `--execute` gate (`EnableRobot()` never sent), real loopback Dobot TCP + SMS/STS + RFC 6455 WebSocket Pi0.5 loop, delta-limit rejection before `ServoJ`, `DisableRobot()`, Dashboard HTTP 200 |
| Live E2E (Claude SDK + Hybrid Pi0.5 + Dashboard) | `.venv/bin/python tests/verify_dobot_xtrainer_e2e.py` | PASS | `5` turns, `19.7s`, sequence `capture_scene -> actor_act -> capture_scene -> finish`; `4` `ServoJ` commands/arm (`left_j1=0.10`, `right_j1=-0.10`), `EnableRobot()` & `DisableRobot()` confirmed (`confirmed_idle`), `21` Dashboard frames |
