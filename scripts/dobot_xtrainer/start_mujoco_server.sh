#!/usr/bin/env bash
set -euo pipefail

# Start the MuJoCo dual-arm Dobot X-Trainer EnvironmentService.
# On Linux GPUs use MUJOCO_GL=egl; on Windows WSL2 / headless CPUs use MUJOCO_GL=osmesa (if OSMesa is installed) or xvfb/egl.
# On macOS ARM64 leave MUJOCO_GL unset (native CGL).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18761}"
ROBOT_ID="${ROBOT_ID:-xtrainer-mujoco-01}"
RUN_ID="${RUN_ID:-xtrainer-mujoco-1}"
TASK_PRESET="${TASK_PRESET:-pick_place_red_cube}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/xtrainer_mujoco_server}"

exec "$PYTHON_BIN" -m uni_robot_agent.integrations.dobot_xtrainer.environment.mujoco_server \
  --output-dir "$OUTPUT_DIR" \
  --run-id "$RUN_ID" \
  --robot-id "$ROBOT_ID" \
  --task-preset "$TASK_PRESET" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
