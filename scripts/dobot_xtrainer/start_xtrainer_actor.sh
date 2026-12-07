#!/usr/bin/env bash
set -euo pipefail

# Start the Dobot X-Trainer Hybrid ActorService bridging to an upstream WebSocket policy server.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8601}"
UPSTREAM_URL="${UPSTREAM_URL:-ws://127.0.0.1:8000}"
CHECKPOINT_SHA256="${CHECKPOINT_SHA256:-0000000000000000000000000000000000000000000000000000000000000000}"
CONTROL_HZ="${CONTROL_HZ:-25.0}"
ACTION_HORIZON="${ACTION_HORIZON:-50}"

if [[ -n "${CONFIG_FILE:-}" ]]; then
  CFG="$CONFIG_FILE"
else
  CFG="$(mktemp -t xtrainer_actor.XXXXXX.toml)"
  trap 'rm -f "$CFG"' EXIT
  cat >"$CFG" <<EOF
upstream_url = "${UPSTREAM_URL}"
checkpoint_sha256 = "${CHECKPOINT_SHA256}"
control_frequency_hz = ${CONTROL_HZ}
action_horizon = ${ACTION_HORIZON}
EOF
fi

exec "$PYTHON_BIN" -m uni_robot_agent.services.actor.server \
  --backend xtrainer \
  --config "$CFG" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
