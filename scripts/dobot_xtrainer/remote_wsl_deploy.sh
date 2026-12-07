#!/usr/bin/env bash
set -euo pipefail

# Mac -> SSH -> Windows WSL2 / Docker remote development & MuJoCo simulation helper.
# Reuses an existing WSL2 Python/Conda/venv MuJoCo environment when present, or runs
# inside a Docker container when DOCKER_CONTAINER is provided.
#
# Usage:
#   REMOTE_HOST=user@host REMOTE_PORT=22 ./scripts/dobot_xtrainer/remote_wsl_deploy.sh <command>
#
# Commands:
#   probe        Inspect remote WSL2/Linux OS, GPU, EGL/OSMesa libs, MuJoCo Python envs, Docker containers
#   sync         Sync repo to REMOTE_DIR via rsync (excluding .git, .venv, tests, outputs)
#   start-sim    Start MuJoCo EnvironmentService on remote host (or inside DOCKER_CONTAINER)
#   stop-sim     Stop remote MuJoCo EnvironmentService process cleanly
#   test-remote  Run remote headless MuJoCo + GL + Direct integration smoke test over SSH
#   tunnel       Forward local Mac port to remote MuJoCo port for Agent + Dashboard use

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

REMOTE_HOST="${REMOTE_HOST:-}"
REMOTE_PORT="${REMOTE_PORT:-22}"
REMOTE_DIR="${REMOTE_DIR:-~/uni-robot-agent}"
REMOTE_PYTHON="${REMOTE_PYTHON:-}"
DOCKER_CONTAINER="${DOCKER_CONTAINER:-}"
SIM_HOST="${SIM_HOST:-127.0.0.1}"
SIM_PORT="${SIM_PORT:-18761}"
LOCAL_PORT="${LOCAL_PORT:-18761}"
ROBOT_ID="${ROBOT_ID:-xtrainer-mujoco-01}"
TASK_PRESET="${TASK_PRESET:-pick_place_red_cube}"
MUJOCO_GL="${MUJOCO_GL:-}"

usage() {
  sed -n '3,19p' "${BASH_SOURCE[0]}"
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage
fi

CMD="$1"
shift || true

if [[ "$CMD" == "--help" || "$CMD" == "-h" ]]; then
  usage
fi

if [[ -z "$REMOTE_HOST" ]]; then
  echo "Error: REMOTE_HOST must be set (e.g. REMOTE_HOST=ubuntu@10.14.3.245 REMOTE_PORT=6102)." >&2
  exit 2
fi

SSH_OPTS=(-p "$REMOTE_PORT" -o BatchMode=yes -o ConnectTimeout=10)

run_ssh() {
  ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "$@"
}

case "$CMD" in
  probe)
    run_ssh 'bash -s' <<'EOF'
set -euo pipefail
echo "=== Host ==="
uname -a
grep -qi microsoft /proc/version && echo "Environment: WSL2" || echo "Environment: Native Linux"
echo "=== GPU / GL ==="
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || echo "nvidia-smi: not found"
ldconfig -p 2>/dev/null | grep -E 'libEGL|libOSMesa|libGL\.so' | head -n 10 || true
echo "=== Existing Python / MuJoCo ==="
for py in $(which -a python3 2>/dev/null) \
          ~/miniconda3/envs/*/bin/python \
          ~/anaconda3/envs/*/bin/python \
          ~/mambaforge/envs/*/bin/python \
          ~/.venv/bin/python \
          ~/uni-robot-agent/.venv/bin/python; do
  if [[ -x "$py" ]]; then
    ver=$("$py" -c 'import mujoco; print(mujoco.__version__)' 2>/dev/null || true)
    if [[ -n "$ver" ]]; then
      echo "FOUND MuJoCo $ver -> $py"
    fi
  fi
done
echo "=== Docker ==="
if command -v docker >/dev/null 2>&1; then
  docker ps --format 'table {{.ID}}\t{{.Names}}\t{{.Image}}\t{{.Status}}' 2>/dev/null || echo "docker daemon unreachable or requires permission"
else
  echo "docker: not installed"
fi
EOF
    ;;

  sync)
    rsync -az --delete \
      --exclude '.git/' \
      --exclude '.venv/' \
      --exclude '__pycache__/' \
      --exclude '*.pyc' \
      --exclude 'outputs/' \
      --exclude 'tests/' \
      --exclude 'MUJOCO_LOG.TXT' \
      -e "ssh -p $REMOTE_PORT" \
      "$REPO_ROOT/" "$REMOTE_HOST:$REMOTE_DIR/"
    echo "Synced $REPO_ROOT -> $REMOTE_HOST:$REMOTE_DIR"
    ;;

  start-sim)
    run_ssh \
      "REMOTE_DIR='$REMOTE_DIR' REMOTE_PYTHON='$REMOTE_PYTHON' DOCKER_CONTAINER='$DOCKER_CONTAINER' SIM_HOST='$SIM_HOST' SIM_PORT='$SIM_PORT' ROBOT_ID='$ROBOT_ID' TASK_PRESET='$TASK_PRESET' MUJOCO_GL='$MUJOCO_GL' bash -s" <<'EOF'
set -euo pipefail
eval "cd $REMOTE_DIR"

pick_python() {
  if [[ -n "${REMOTE_PYTHON:-}" ]]; then
    echo "$REMOTE_PYTHON"
    return
  fi
  for py in .venv/bin/python ~/miniconda3/envs/*/bin/python ~/anaconda3/envs/*/bin/python "$(command -v python3)"; do
    if [[ -x "$py" ]] && "$py" -c 'import mujoco, fastapi, uvicorn' 2>/dev/null; then
      echo "$py"
      return
    fi
  done
  echo "Error: No Python with mujoco+fastapi+uvicorn found. Set REMOTE_PYTHON or DOCKER_CONTAINER." >&2
  exit 1
}

gl_backend="${MUJOCO_GL:-}"
if [[ -z "$gl_backend" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 || ldconfig -p 2>/dev/null | grep -q 'libEGL\.so'; then
    gl_backend="egl"
  else
    gl_backend="osmesa"
  fi
fi

mkdir -p outputs/xtrainer_remote_sim
log_file="outputs/xtrainer_remote_sim/server_${SIM_PORT}.log"
pid_file="outputs/xtrainer_remote_sim/server_${SIM_PORT}.pid"

if [[ -n "${DOCKER_CONTAINER:-}" ]]; then
  nohup docker exec -e "MUJOCO_GL=$gl_backend" -e "PYTHONPATH=$REMOTE_DIR" -w "$REMOTE_DIR" "$DOCKER_CONTAINER" \
    python3 -m uni_robot_agent.integrations.dobot_xtrainer.environment.mujoco_server \
      --output-dir outputs/xtrainer_remote_sim \
      --robot-id "$ROBOT_ID" \
      --task-preset "$TASK_PRESET" \
      --host "$SIM_HOST" \
      --port "$SIM_PORT" >"$log_file" 2>&1 </dev/null &
else
  py=$(pick_python)
  echo "Starting MuJoCo server with python=$py MUJOCO_GL=$gl_backend port=$SIM_PORT"
  MUJOCO_GL="$gl_backend" PYTHONPATH="$REMOTE_DIR" nohup "$py" \
    -m uni_robot_agent.integrations.dobot_xtrainer.environment.mujoco_server \
      --output-dir outputs/xtrainer_remote_sim \
      --robot-id "$ROBOT_ID" \
      --task-preset "$TASK_PRESET" \
      --host "$SIM_HOST" \
      --port "$SIM_PORT" >"$log_file" 2>&1 </dev/null &
fi
echo $! >"$pid_file"

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${SIM_PORT}/healthz" >/dev/null 2>&1; then
    echo "MuJoCo EnvironmentService ready at 127.0.0.1:${SIM_PORT} (PID $(cat "$pid_file"))"
    exit 0
  fi
  sleep 0.5
done
echo "MuJoCo EnvironmentService failed to become healthy; log:" >&2
tail -n 40 "$log_file" >&2 || true
exit 1
EOF
    ;;

  stop-sim)
    run_ssh "REMOTE_DIR='$REMOTE_DIR' SIM_PORT='$SIM_PORT' bash -s" <<'EOF'
set -euo pipefail
eval "cd $REMOTE_DIR"
pid_file="outputs/xtrainer_remote_sim/server_${SIM_PORT}.pid"
if [[ -f "$pid_file" ]]; then
  pid=$(cat "$pid_file")
  kill "$pid" 2>/dev/null || true
  rm -f "$pid_file"
  echo "Stopped remote MuJoCo server PID $pid"
else
  echo "No PID file found at $pid_file"
fi
EOF
    ;;

  test-remote)
    run_ssh "REMOTE_DIR='$REMOTE_DIR' REMOTE_PYTHON='$REMOTE_PYTHON' DOCKER_CONTAINER='$DOCKER_CONTAINER' MUJOCO_GL='$MUJOCO_GL' bash -s" <<'EOF'
set -euo pipefail
eval "cd $REMOTE_DIR"
gl_backend="${MUJOCO_GL:-}"
if [[ -z "$gl_backend" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 || ldconfig -p 2>/dev/null | grep -q 'libEGL\.so'; then
    gl_backend="egl"
  else
    gl_backend="osmesa"
  fi
fi

run_cmd='python3 -c "from uni_robot_agent.integrations.dobot_xtrainer.sim import DobotXTrainerMuJoCoSimulator; s=DobotXTrainerMuJoCoSimulator(); f=s.render_cameras([\"top\"]); print(\"Remote render OK:\", f[\"top\"][\"rgb\"].shape); s.close()"'
if [[ -n "${DOCKER_CONTAINER:-}" ]]; then
  docker exec -e "MUJOCO_GL=$gl_backend" -e "PYTHONPATH=$REMOTE_DIR" -w "$REMOTE_DIR" "$DOCKER_CONTAINER" bash -c "$run_cmd"
else
  py="${REMOTE_PYTHON:-.venv/bin/python}"
  [[ -x "$py" ]] || py="$(command -v python3)"
  MUJOCO_GL="$gl_backend" PYTHONPATH="$REMOTE_DIR" "$py" -c '
from uni_robot_agent.integrations.dobot_xtrainer.sim import DobotXTrainerMuJoCoSimulator
s = DobotXTrainerMuJoCoSimulator()
try:
    f = s.render_cameras(["top"], include_depth=True)
    print("Remote MuJoCo render OK:", f["top"]["rgb"].shape, "depth range:", float(f["top"]["depth_m"].min()), float(f["top"]["depth_m"].max()))
finally:
    s.close()
'
fi
EOF
    ;;

  tunnel)
    echo "Forwarding local http://127.0.0.1:${LOCAL_PORT} -> remote ${SIM_HOST}:${SIM_PORT} (Ctrl+C to stop)"
    exec ssh -p "$REMOTE_PORT" -N -L "${LOCAL_PORT}:${SIM_HOST}:${SIM_PORT}" "$REMOTE_HOST"
    ;;

  *)
    echo "Unknown command: $CMD" >&2
    usage
    ;;
esac
