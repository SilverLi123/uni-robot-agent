# Dobot X-Trainer Direct Mode Runbook

Operator guide for running **Dobot X-Trainer** with `uni-robot-agent` in **Direct** mode (`--mode direct`), using pure RGB vision (`--no-depth`), FK/IK, and MuJoCo collision preflight.

---

## 1. Architecture at a Glance

The system separates the **robot hardware service** (`environment.server`, port `18760`) from the **LLM agent + Web Dashboard** (`uni-robot-agent run`, port `18770`). They communicate strictly over HTTP (`--env-url`), so the agent works identically across split laptops, single workstations, physical hardware, and MuJoCo simulation.

```text
Mode 1 (Split: Workstation + Remote Laptop/Mac)
  [Dobot Workstation]                         [SSH Tunnel]         [Laptop / Mac]
  environment.server (:18760)  <===========>  127.0.0.1:18760  <==  uni-robot-agent run
    - Dobot arms + Feetech grippers                                   - LLM planner (agy/codex/claude)
    - 3x RealSense D405 RGB                                           - Web Dashboard (:18770)
    - MuJoCo IK + collision preflight

Mode 2 (All-in-One: Everything on the Dobot Workstation)
  [Dobot Workstation]
  Terminal 1: environment.server (127.0.0.1:18760)
  Terminal 2: uni-robot-agent run --env-url http://127.0.0.1:18760 --monitor (:18770)
```

> **One server launch = one episode.** After the agent calls `finish` (or errors out), that episode is closed and will reject further requests. Always `Ctrl-C` and restart Terminal 1 with a new `--output-dir` before starting the next task.

---

## 2. Pre-Flight Safety & Environment Checklist

Before running `--execute` on physical hardware:

1. **Physical workspace**: Clear the tabletop, keep dual-arm sweep volume unobstructed, and place the hardware **E-stop within arm's reach**.
2. **Exclusive device access**: Ensure no other controller, teach-pendant program, or script is sending arm commands or holding `/dev/ttyUSB*` / RealSense USB devices.
3. **Offline doctor check** (run inside `<REPO_ROOT>` on whichever machine runs `uni-robot-agent`):
   ```bash
   .venv/bin/uni-robot-agent doctor --integration dobot_xtrainer
   ```
4. **Read-only verification first**: After any hardware, camera, USB port, or calibration change, start `environment.server` with `--read-only` (no `--execute`) to confirm camera feeds, joint angles, and 3D reprojection before enabling motors.

---

## 3. Mode 1: Split Setup (Hardware on Dobot Workstation, Agent on Laptop/Mac)

Use this mode when the Dobot workstation runs only the real-time hardware server and you operate the LLM agent + Web Dashboard from your laptop/Mac.

### Terminal 1 (Dobot Workstation): Start the Hardware Server

SSH into the Dobot workstation and enter its checkout (`cd <DOBOT_REPO_ROOT>`):

1. **Option A — Read-only diagnostic check (motors stay disabled)**:
   ```bash
   .venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
     --mode direct \
     --read-only \
     --host 127.0.0.1 \
     --port 18760 \
     --output-dir /tmp/xtrainer_readonly_check \
     --instruction "Read-only camera and joint check."
   ```

2. **Option B — Conservative first-motion smoke test (`--execute`)**:
   ```bash
   .venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
     --mode direct \
     --execute \
     --reset-on-start \
     --ramp-step 0.005 \
     --ramp-max-steps 200 \
     --max-joint-delta 0.08 \
     --max-step-pos-m 0.025 \
     --host 127.0.0.1 \
     --port 18760 \
     --output-dir /tmp/xtrainer_real_smoke_01 \
     --instruction "Move left arm 3cm up, close and reopen left gripper, then return to reset pose."
   ```

3. **Option C — Steady-state tabletop manipulation (`--execute`)**:
   ```bash
   .venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
     --mode direct \
     --execute \
     --reset-on-start \
     --ramp-step 0.01 \
     --ramp-max-steps 150 \
     --max-joint-delta 0.15 \
     --max-step-pos-m 0.05 \
     --host 127.0.0.1 \
     --port 18760 \
     --output-dir /tmp/xtrainer_real_run_01 \
     --instruction "Pick up the blue cuboid and place it inside the light blue bin without collisions."
   ```

> **Server defaults**: `--mode direct` automatically loads the bundled station calibration manifest (`uni_robot_agent/integrations/dobot_xtrainer/sim/assets/xtrainer_handeye_calibration.json`), disables depth (`--no-depth` / RGB-only), uses `left_robot_ip=192.168.5.1`, `right_robot_ip=192.168.5.2`, `left_gripper_port=/dev/ttyUSB1`, `right_gripper_port=/dev/ttyUSB0`, and sets `--max-gripper-delta 1.0` with smooth `0.1/tick` gripper ramping.

### Terminal 2 (Laptop/Mac): Open SSH Port Forward

Keep this tunnel running in the background while operating:

```bash
ssh -N -L 18760:127.0.0.1:18760 <USER>@<DOBOT_HOST>
```

### Terminal 3 (Laptop/Mac): Start the Agent & Web Dashboard

Run from `<REPO_ROOT>` on your laptop/Mac (using native `agy` CLI authentication):

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  ENV_URL=http://127.0.0.1:18760 \
  ROBOT_ID=dobot-xtrainer-01 \
  TOOL_PROFILE=direct \
  MONITOR_PORT=18770 \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent agy_cli \
  --model gemini-4-neon-medium \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

The wrapper above expands to the direct CLI invocation:

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  .venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --env-url http://127.0.0.1:18760 \
  --robot-id dobot-xtrainer-01 \
  --tool-profile direct \
  --no-sam3 \
  --output-dir outputs/xtrainer_agent_runs \
  --monitor --monitor-host 127.0.0.1 --monitor-port 18770 \
  --agent agy_cli \
  --model gemini-4-neon-medium \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

- Pass `--instruction "Your new task"` to override the task set on the server.
- Open **`http://127.0.0.1:18770`** in your browser to watch the live Web Dashboard (camera frames, tool calls, 3D locate results, and arm state).

---

## 4. Mode 2: All-in-One Setup (Everything on the Dobot Workstation)

Use this mode when running both the hardware server and the LLM agent directly on the Dobot workstation (no laptop middleman required).

### Prerequisites on the Dobot Workstation
- `.venv` has `uni-robot-agent` and hardware dependencies installed (`mujoco`, `pyserial`, `pyrealsense2`).
- Planner backend ready on the workstation:
  - **For `--agent agy_cli`**: `agy` CLI installed and logged in on the workstation.
  - **For `--agent codex` or `--agent claude_code`**: `UNI_ROBOT_AGENT_API_KEY` set alongside `--provider-url` and `--provider-profile`.

### Terminal 1 (Dobot Workstation): Start the Hardware Server

Run inside `<DOBOT_REPO_ROOT>` on `127.0.0.1:18760` (use Option A/B/C from Section 3):

```bash
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --mode direct \
  --execute \
  --reset-on-start \
  --ramp-step 0.01 \
  --ramp-max-steps 150 \
  --max-joint-delta 0.15 \
  --max-step-pos-m 0.05 \
  --host 127.0.0.1 \
  --port 18760 \
  --output-dir /tmp/xtrainer_real_run_01 \
  --instruction "Pick up the blue cuboid and place it inside the light blue bin without collisions."
```

### Terminal 2 (Dobot Workstation): Start the Agent & Web Dashboard Locally

No port `18760` SSH tunnel is needed because both processes run on `127.0.0.1`:

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  ENV_URL=http://127.0.0.1:18760 \
  ROBOT_ID=dobot-xtrainer-01 \
  TOOL_PROFILE=direct \
  MONITOR_PORT=18770 \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent agy_cli \
  --model gemini-4-neon-medium \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

*(If running with `codex` or `claude_code` instead of `agy_cli`, follow Section 5B.)*

### Viewing the Web Dashboard in Mode 2
- **On the Dobot workstation monitor**: open `http://127.0.0.1:18770`.
- **From another laptop over SSH (optional)**: forward the dashboard port `18770` and open `http://127.0.0.1:18770` in the laptop's browser:
  ```bash
  ssh -N -L 18770:127.0.0.1:18770 <USER>@<DOBOT_HOST>
  ```

---

## 5. Switching Models & Planner Backends

Planner backends fall into two authentication families:

### A. Native Login CLI (`--agent agy_cli`)
- Uses `agy`'s own authenticated session (`agy models` lists available model IDs).
- **Important**: `agy_cli` rejects `UNI_ROBOT_AGENT_PROVIDER_URL` / `--provider-url` / `--provider-profile`. Prefix commands with `env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE` (or `unset` them in your shell).
- **Effort flag rule**: Models whose ID already embeds an effort level (e.g., `gemini-4-neon-medium`) conflict with `--agy-effort`. Only pass `--agy-effort low|medium|high` with base model names that do not carry a suffix.

### B. API Key + Endpoint (`--agent codex` or `--agent claude_code`)

When routing through OpenAI-compatible, DeepSeek, Aliyun, Moonshot, or OmniRouter endpoints, set `UNI_ROBOT_AGENT_API_KEY` and pair `--provider-url` with a matching `--provider-profile` (see [docs/providers.md](docs/providers.md)):

```bash
# Example 1: Codex backend + Chat Completions provider (e.g., deepseek / aliyun / omnirouter)
export UNI_ROBOT_AGENT_API_KEY="<API_KEY>"

ENV_URL=http://127.0.0.1:18760 \
ROBOT_ID=dobot-xtrainer-01 \
TOOL_PROFILE=direct \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent codex \
  --model "<MODEL_NAME>" \
  --provider-url "<PROVIDER_URL>" \
  --provider-profile deepseek.chat_completions \
  --codex-web-search disabled \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

```bash
# Example 2: Claude Code backend + Messages provider (passthrough.messages / aliyun.messages / omnirouter.messages)
export UNI_ROBOT_AGENT_API_KEY="<API_KEY>"

ENV_URL=http://127.0.0.1:18760 \
ROBOT_ID=dobot-xtrainer-01 \
TOOL_PROFILE=direct \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent claude_code \
  --model "<MODEL_NAME>" \
  --provider-url "<PROVIDER_URL>" \
  --provider-profile passthrough.messages \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

### Offline Config Validation (`--validate-config`)

Before launching an episode after editing flags or switching models, append `--validate-config` (or `--print-config`) to verify everything offline in <1 s without connecting to the robot or spending tokens:

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  .venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --env-url http://127.0.0.1:18760 \
  --tool-profile direct \
  --no-sam3 \
  --monitor --monitor-port 18770 \
  --agent agy_cli \
  --model gemini-4-neon-medium \
  --tool-return-mode immediate \
  --episode-timeout-s 600 \
  --validate-config
```

---

## 6. Switching Hardware Backend (Real vs MuJoCo Sim vs Fake Hardware)

The agent command stays identical across backends; only Terminal 1 (`environment.server`) changes:

| Backend | Server Flags | Notes |
|---|---|---|
| **Physical Robot** (default) | *(omit `--mujoco` and `--fake-hardware`)* | Talks to `192.168.5.1/2`, `/dev/ttyUSB0/1`, 3x RealSense D405 |
| **MuJoCo Physics Sim** | `--mujoco --task-preset pick_place_red_cube` | Headless/GUI MuJoCo dual-arm physics with same 33 Hz Direct contract |
| **Offline Dry-Run** | `--fake-hardware` | In-memory synthetic arms/cameras for protocol/UI smoke tests |

---

## 7. Replay & Troubleshooting

### Replaying a Finished Run

Every episode saves a full trace under `outputs/xtrainer_agent_runs/<run_dir>` (`result.json`, `trajectory.jsonl`, `images/`, `agy_cli/stream.jsonl`). Replay it offline in the Web Dashboard anytime:

```bash
.venv/bin/uni-robot-agent monitor --run-dir outputs/xtrainer_agent_runs/<run_dir>
```

### Common Errors & Fixes

| Symptom / Error | Cause | Fix |
|---|---|---|
| `The episode no longer accepts requests` | Previous episode already finished | `Ctrl-C` Terminal 1 and restart `server.py` with a fresh `--output-dir` |
| `agy_cli ... does not accept --provider-url` | Shell still exports `UNI_ROBOT_AGENT_PROVIDER_URL` | Run `unset UNI_ROBOT_AGENT_PROVIDER_URL UNI_ROBOT_AGENT_PROVIDER_PROFILE` or prefix with `env -u ...` |
| `--model ... conflicts with --effort` | Model name already encodes effort (e.g., `-medium`) | Remove `--agy-effort` or select a non-suffixed model from `agy models` |
| `Connection refused` on `127.0.0.1:18760` | Server not running or Mode 1 SSH tunnel closed | Check Terminal 1 logs; restart `ssh -N -L 18760:127.0.0.1:18760 <USER>@<DOBOT_HOST>` |
| Serial / RealSense open error on startup | Another process holds `/dev/ttyUSB*` or cameras | Stop any other X-Trainer/LeRobot script and re-run `--read-only` first |
| Unsafe motion / E-stop needed | Unexpected trajectory or obstacle | Hit the physical **E-stop** immediately; `Ctrl-C` on `server.py` cleanly disables arms with brakes locked |
