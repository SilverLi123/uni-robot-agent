#!/usr/bin/env bash
set -euo pipefail

# Run the Uni-Robot Agent (e.g., on macOS) against a local or remote (WSL2/Linux)
# Dobot X-Trainer EnvironmentService and launch the live Web Dashboard monitor.
#
# Required env:
#   UNI_ROBOT_AGENT_MODEL, UNI_ROBOT_AGENT_PROVIDER_URL, UNI_ROBOT_AGENT_API_KEY
# Optional env:
#   ENV_URL (default http://127.0.0.1:18761)
#   ROBOT_ID (default xtrainer-mujoco-01)
#   TOOL_PROFILE (default direct; options: readonly, direct, clean, hybrid, hybrid_direct)
#   SAM3_URL (if set, passes --sam3-url; otherwise passes --no-sam3)
#   ACTION_MODEL_URL (optional, for hybrid / hybrid_direct)
#   MONITOR_PORT (default 18770)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CLI_BIN="${CLI_BIN:-$REPO_ROOT/.venv/bin/uni-robot-agent}"
if [[ ! -x "$CLI_BIN" ]]; then
  CLI_BIN="uni-robot-agent"
fi

ENV_URL="${ENV_URL:-http://127.0.0.1:18761}"
ROBOT_ID="${ROBOT_ID:-xtrainer-mujoco-01}"
TOOL_PROFILE="${TOOL_PROFILE:-direct}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/xtrainer_agent_runs}"
MONITOR_HOST="${MONITOR_HOST:-127.0.0.1}"
MONITOR_PORT="${MONITOR_PORT:-18770}"

EXTRA_ARGS=()
if [[ -n "${SAM3_URL:-}" ]]; then
  EXTRA_ARGS+=(--sam3-url "$SAM3_URL")
else
  EXTRA_ARGS+=(--no-sam3)
fi

if [[ -n "${ACTION_MODEL_URL:-}" ]]; then
  EXTRA_ARGS+=(--action-model-url "$ACTION_MODEL_URL")
fi

exec "$CLI_BIN" run \
  --integration dobot_xtrainer \
  --env-url "$ENV_URL" \
  --robot-id "$ROBOT_ID" \
  --tool-profile "$TOOL_PROFILE" \
  --output-dir "$OUTPUT_DIR" \
  --monitor \
  --monitor-host "$MONITOR_HOST" \
  --monitor-port "$MONITOR_PORT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
