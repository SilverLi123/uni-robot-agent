#!/usr/bin/env python3
"""Hybrid interactive + CLI quick launcher for Dobot X-Trainer Direct mode.

Orchestrates fake-hardware, MuJoCo simulation, local workstation hardware, and
remote workstation hardware (over SSH + port forward) behind one terminal entry
point, plus `.env.<profile>` selection, health checks, safety gates, and
Dashboard `--replay`. Uses Python stdlib only so `--help` and `--validate` run
without importing MuJoCo or hardware drivers.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from datetime import datetime
import http.client
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "xtrainer_agent_runs"
SERVER_MODULE = "uni_robot_agent.integrations.dobot_xtrainer.environment.server"
PROFILE_IGNORED_SUFFIXES = {"example", "sample", "template"}

ENV_CHOICES = ("fake", "sim", "real-remote", "real-local")
SAFETY_CHOICES = ("readonly", "smoke", "steady", "smooth", "agile")
EFFORT_CHOICES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
MODEL_EFFORT_SUFFIXES = tuple(f"-{choice}" for choice in EFFORT_CHOICES)
PROXY_ENV_KEYS = ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy")

MUJOCO_PRESETS = (
    "pick_place_red_cube",
    "dual_arm_sort",
    "dual_arm_bimanual_sort",
    "dual_arm_handover",
    "stack_red_on_blue",
    "obstacle_pick_place",
    "unscrew_bottle_cap",
    "draw_with_pen",
    "fit_gears",
    "solve_rubiks_cube",
    "bin_drop_cuboid",
    "pour_cup_to_bowl",
    "drawer_store_cube",
    "peg_in_hole_insert",
    "cluttered_table_tidy",
)

SAFETY_FLAGS: dict[str, tuple[str, ...]] = {
    "readonly": ("--read-only",),
    "smoke": (
        "--execute",
        "--reset-on-start",
        "--ramp-step",
        "0.005",
        "--ramp-max-steps",
        "200",
        "--max-joint-delta",
        "0.08",
        "--max-step-pos-m",
        "0.025",
    ),
    "steady": (
        "--execute",
        "--reset-on-start",
        "--ramp-step",
        "0.01",
        "--ramp-max-steps",
        "150",
        "--max-joint-delta",
        "0.15",
        "--max-step-pos-m",
        "0.05",
    ),
    "smooth": (
        "--execute",
        "--reset-on-start",
        "--motion-execution",
        "wholepath",
        "--ramp-step",
        "0.007",
        "--ramp-max-steps",
        "250",
        "--max-joint-delta",
        "0.35",
        "--max-step-pos-m",
        "0.06",
        "--max-step-rot-rad",
        "0.50",
    ),
    "agile": (
        "--execute",
        "--reset-on-start",
        "--motion-execution",
        "wholepath",
        "--ramp-step",
        "0.015",
        "--ramp-max-steps",
        "200",
        "--max-joint-delta",
        "0.45",
        "--max-step-pos-m",
        "0.08",
        "--max-step-rot-rad",
        "0.60",
    ),
}

DEFAULT_TASKS: dict[str, str] = {
    "readonly": "Capture camera views, inspect joint states, and report workspace readiness without moving.",
    "fake": "Call capture_scene once, describe what you see briefly, move left arm 2cm up, then call finish.",
    "sim": "Pick up the red cube and place it inside the green target square, then withdraw the arm.",
    "smoke": "Move left arm 3cm up, close and reopen left gripper, then return to reset pose.",
    "steady": "Pick up the blue cuboid and place it inside the light blue bin without collisions.",
    "smooth": "Pick up the blue cuboid and place it inside the light blue bin without collisions.",
    "agile": "Pick up the blue cuboid and place it inside the light blue bin without collisions.",
}


@dataclass(frozen=True)
class LaunchConfig:
    env: str
    safety: str
    profile_name: str | None
    profile_vars: dict[str, str]
    task: str
    preset: str
    port: int
    monitor_port: int
    model: str
    backend: str
    effort: str | None
    provider_profile: str | None
    provider_url: str | None
    api_key: str | None
    codex_web_search: str
    context_policy: str
    context_observation_horizon: int | None
    ssh_host: str | None
    remote_repo_dir: str | None
    robot_id: str
    max_turns: int
    timeout_s: int
    attach_existing: bool
    output_root: Path
    execution_mode: str | None = None
    motion_execution: str | None = None
    tool_return_mode: str = "background"
    ramp_step: float | None = None
    max_joint_delta: float | None = None
    max_step_pos_m: float | None = None
    max_step_rot_rad: float | None = None
    pace: bool | None = None
    gelsight_left: str | None = None
    gelsight_right: str | None = None


def mask_secret(value: str | None) -> str:
    """Redact API keys for safe terminal display."""
    if not value:
        return "<unset>"
    s = value.strip()
    if len(s) <= 8:
        return "***"
    return f"{s[:4]}...{s[-4:]}"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a `.env.*` file (supports `export ` and quotes)."""
    result: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        else:
            # Strip inline comments outside quotes (`FOO=bar # note`).
            for idx, ch in enumerate(val):
                if ch == "#" and idx > 0 and val[idx - 1].isspace():
                    val = val[:idx].strip()
                    break
        if key:
            result[key] = val
    return result


def discover_profiles(repo_root: Path = REPO_ROOT) -> dict[str, Path]:
    """Discover `.env.<name>` profile files in `repo_root`, excluding templates."""
    profiles: dict[str, Path] = {}
    for candidate in sorted(repo_root.glob(".env.*")):
        if not candidate.is_file():
            continue
        suffix = candidate.name[len(".env.") :]
        if not suffix or suffix in PROFILE_IGNORED_SUFFIXES or suffix.endswith(".example"):
            continue
        profiles[suffix] = candidate
    return profiles


def resolve_local_python(repo_root: Path = REPO_ROOT) -> str:
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def resolve_cli_bin(repo_root: Path = REPO_ROOT) -> str:
    venv_cli = repo_root / ".venv" / "bin" / "uni-robot-agent"
    if venv_cli.is_file():
        return str(venv_cli)
    found = shutil.which("uni-robot-agent")
    return found or "uni-robot-agent"


def _clean_setting(val: str | None) -> str | None:
    if val is None:
        return None
    stripped = val.strip()
    if not stripped or (stripped.startswith("<") and stripped.endswith(">")):
        return None
    return stripped


def load_mujoco_preset_instructions(
    scene_path: Path = REPO_ROOT / "uni_robot_agent" / "integrations" / "dobot_xtrainer" / "sim" / "scene.py",
) -> dict[str, str]:
    """Read `TASK_PRESETS[*].default_instruction` from `scene.py` via AST without importing MuJoCo."""
    if not scene_path.is_file():
        return {}
    try:
        tree = ast.parse(scene_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}

    instructions: dict[str, str] = {}
    for node in tree.body:
        target_name: str | None = None
        dict_node: ast.expr | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            dict_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            dict_node = node.value
        if target_name != "TASK_PRESETS" or not isinstance(dict_node, ast.Dict):
            continue
        for key_node, val_node in zip(dict_node.keys, dict_node.values):
            if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
                continue
            if not isinstance(val_node, ast.Call):
                continue
            for kw in val_node.keywords:
                if kw.arg == "default_instruction":
                    try:
                        text = ast.literal_eval(kw.value)
                    except (ValueError, TypeError):
                        break
                    if isinstance(text, str) and text.strip():
                        instructions[key_node.value] = text.strip()
                    break
        break
    return instructions


def default_task_for(env: str, safety: str, preset: str | None = None) -> str:
    if safety == "readonly":
        return DEFAULT_TASKS["readonly"]
    if env == "sim":
        if preset:
            preset_task = load_mujoco_preset_instructions().get(preset)
            if preset_task:
                return preset_task
        return DEFAULT_TASKS["sim"]
    if env == "fake":
        return DEFAULT_TASKS["fake"]
    return DEFAULT_TASKS.get(safety, DEFAULT_TASKS["steady"])


def _set_flag_value(flags: list[str], flag: str, value: str) -> None:
    if flag in flags:
        idx = flags.index(flag)
        if idx + 1 < len(flags):
            flags[idx + 1] = value
            return
    flags.extend([flag, value])


def build_server_cmd(
    *,
    env: str,
    safety: str,
    port: int,
    output_dir: str,
    instruction: str,
    robot_id: str | None = None,
    preset: str = "pick_place_red_cube",
    python_bin: str = ".venv/bin/python",
    motion_execution: str | None = None,
    ramp_step: float | None = None,
    max_joint_delta: float | None = None,
    max_step_pos_m: float | None = None,
    max_step_rot_rad: float | None = None,
    pace: bool | None = None,
    gelsight_left: str | None = None,
    gelsight_right: str | None = None,
) -> list[str]:
    """Build the `environment.server` argv list for local or remote execution."""
    cmd = [python_bin, "-m", SERVER_MODULE, "--mode", "direct"]
    if env == "fake":
        cmd.append("--fake-hardware")
    elif env == "sim":
        cmd.extend(["--mujoco", "--task-preset", preset])

    if env in ("fake", "sim") and safety != "readonly":
        # Non-physical sim/fake modes don't need slow physical ServoJ ramp bounds unless smooth/paced.
        flags = ["--execute"]
        if safety == "smooth":
            flags.extend(
                [
                    "--motion-execution",
                    "wholepath",
                    "--ramp-step",
                    "0.007",
                    "--ramp-max-steps",
                    "250",
                    "--max-joint-delta",
                    "0.35",
                    "--max-step-pos-m",
                    "0.06",
                    "--max-step-rot-rad",
                    "0.50",
                ]
            )
        elif safety == "agile":
            flags.extend(
                [
                    "--motion-execution",
                    "wholepath",
                    "--max-joint-delta",
                    "0.45",
                    "--max-step-pos-m",
                    "0.08",
                    "--max-step-rot-rad",
                    "0.60",
                ]
            )
    else:
        flags = list(SAFETY_FLAGS[safety])

    if pace is True:
        flags = [f for f in flags if f not in ("--pace", "--no-pace")]
        flags.append("--pace")
    elif pace is False:
        flags = [f for f in flags if f not in ("--pace", "--no-pace")]
        flags.append("--no-pace")

    if motion_execution is not None:
        _set_flag_value(flags, "--motion-execution", motion_execution)
    if ramp_step is not None:
        _set_flag_value(flags, "--ramp-step", str(ramp_step))
    if max_joint_delta is not None:
        _set_flag_value(flags, "--max-joint-delta", str(max_joint_delta))
    if max_step_pos_m is not None:
        _set_flag_value(flags, "--max-step-pos-m", str(max_step_pos_m))
    if max_step_rot_rad is not None:
        _set_flag_value(flags, "--max-step-rot-rad", str(max_step_rot_rad))
    if env != "sim":
        if gelsight_left:
            _set_flag_value(flags, "--gelsight-left", gelsight_left)
        if gelsight_right:
            _set_flag_value(flags, "--gelsight-right", gelsight_right)

    cmd.extend(flags)
    if robot_id:
        cmd.extend(["--robot-id", robot_id])
    cmd.extend(
        [
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--output-dir",
            output_dir,
            "--instruction",
            instruction,
        ]
    )
    return cmd


def _has_effort_suffix(model: str) -> bool:
    lowered = model.strip().lower()
    return any(lowered.endswith(suffix) for suffix in MODEL_EFFORT_SUFFIXES)


def sanitize_proxy_env(
    env: dict[str, str],
    *,
    has_socksio: bool | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Normalize GNOME/desktop `socks://` proxy variables that break httpx."""
    cleaned = dict(env)
    changes: list[str] = []
    socksio_available = (
        importlib.util.find_spec("socksio") is not None if has_socksio is None else bool(has_socksio)
    )
    has_http_proxy = any(
        cleaned.get(k, "").strip().lower().startswith(("http://", "https://"))
        for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy")
    )

    for key in PROXY_ENV_KEYS:
        raw = cleaned.get(key)
        if not raw:
            continue
        val = raw.strip()
        lower = val.lower()
        if lower.startswith("socks://"):
            if key in ("ALL_PROXY", "all_proxy") and has_http_proxy:
                cleaned.pop(key, None)
                changes.append(f"unset {key} (socks:// ignored; HTTP(S) proxy active)")
            elif socksio_available:
                cleaned[key] = "socks5://" + val[len("socks://") :]
                changes.append(f"rewrote {key} (socks:// -> socks5://)")
            else:
                cleaned.pop(key, None)
                changes.append(f"unset {key} (socks:// unsupported without socksio)")
        elif lower.startswith(("socks5://", "socks5h://")) and not socksio_available:
            cleaned.pop(key, None)
            changes.append(f"unset {key} (socks5 unsupported without socksio)")

    return cleaned, changes


def build_agent_cmd_and_env(
    cfg: LaunchConfig,
    *,
    cli_bin: str | None = None,
    base_env: dict[str, str] | None = None,
    validate_only: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Build the `uni-robot-agent run` command and isolated child environment."""
    tool_profile = "readonly" if cfg.safety == "readonly" else "direct"
    env_url = f"http://127.0.0.1:{cfg.port}"
    child_env, _ = sanitize_proxy_env(dict(base_env if base_env is not None else os.environ))
    child_env["UNI_ROBOT_AGENT_ENV_URL"] = env_url

    cmd = [
        cli_bin or resolve_cli_bin(),
        "run",
        "--integration",
        "dobot_xtrainer",
        "--env-url",
        env_url,
        "--robot-id",
        cfg.robot_id,
        "--tool-profile",
        tool_profile,
        "--no-sam3",
        "--output-dir",
        str(cfg.output_root),
        "--monitor",
        "--monitor-host",
        "127.0.0.1",
        "--monitor-port",
        str(cfg.monitor_port),
        "--agent",
        cfg.backend,
        "--model",
        cfg.model,
        "--tool-return-mode",
        cfg.tool_return_mode,
        "--episode-timeout-s",
        str(cfg.timeout_s),
    ]

    if cfg.max_turns > 0:
        cmd.extend(["--max-turns", str(cfg.max_turns)])
    if cfg.execution_mode:
        cmd.extend(["--execution-mode", cfg.execution_mode])
    if cfg.task:
        cmd.extend(["--instruction", cfg.task])

    if cfg.backend == "agy_cli":
        child_env.pop("UNI_ROBOT_AGENT_PROVIDER_URL", None)
        child_env.pop("UNI_ROBOT_AGENT_PROVIDER_PROFILE", None)
        if cfg.effort and cfg.effort in {"low", "medium", "high", "xhigh", "max"}:
            if not _has_effort_suffix(cfg.model):
                cmd.extend(["--agy-effort", cfg.effort])
    else:
        if cfg.api_key:
            child_env["UNI_ROBOT_AGENT_API_KEY"] = cfg.api_key
        if cfg.provider_url:
            child_env["UNI_ROBOT_AGENT_PROVIDER_URL"] = cfg.provider_url
        if cfg.provider_profile:
            cmd.extend(["--provider-profile", cfg.provider_profile])

        if cfg.backend == "codex":
            if cfg.effort:
                cmd.extend(["--reasoning-effort", cfg.effort])
            if cfg.codex_web_search:
                cmd.extend(["--codex-web-search", cfg.codex_web_search])
        elif cfg.backend == "claude_code":
            if cfg.effort and cfg.effort in {"low", "medium", "high", "max"}:
                cmd.extend(["--claude-effort", cfg.effort])

        if cfg.context_policy and cfg.context_policy != "identity":
            cmd.extend(["--context-policy", cfg.context_policy])
            if cfg.context_policy == "observation_window" and cfg.context_observation_horizon:
                cmd.extend(["--context-observation-horizon", str(cfg.context_observation_horizon)])

    if validate_only:
        cmd.append("--validate-config")

    return cmd, child_env


def _run_dir_mtime(path: Path) -> float:
    return path.stat().st_mtime


def list_recent_runs(output_root: Path = DEFAULT_OUTPUT_ROOT, limit: int = 10) -> list[Path]:
    """Return recent run directories ordered newest first."""
    if not output_root.is_dir():
        return []
    dirs = [p for p in output_root.iterdir() if p.is_dir() and (p / "result.json").is_file()]
    dirs.sort(key=_run_dir_mtime, reverse=True)
    return dirs[:limit]


def resolve_replay_dirs(targets: list[str], output_root: Path = DEFAULT_OUTPUT_ROOT) -> list[Path]:
    """Resolve `--replay` arguments into existing run directories."""
    if not targets:
        recent = list_recent_runs(output_root, limit=1)
        if not recent:
            raise FileNotFoundError(f"No recorded runs found under {output_root}")
        return recent

    if len(targets) == 1 and targets[0].isdigit():
        count = int(targets[0])
        if count <= 0:
            raise ValueError("--replay count must be a positive integer")
        recent = list_recent_runs(output_root, limit=count)
        if not recent:
            raise FileNotFoundError(f"No recorded runs found under {output_root}")
        return recent

    resolved: list[Path] = []
    for raw in targets:
        p = Path(raw).expanduser()
        if p.is_dir():
            resolved.append(p.resolve())
            continue
        under_root = output_root / raw
        if under_root.is_dir():
            resolved.append(under_root.resolve())
            continue
        raise FileNotFoundError(f"Replay directory not found: {raw}")
    return resolved


def summarize_run(run_dir: Path) -> str:
    """Format one concise single-line summary for a recorded run directory."""
    res_path = run_dir / "result.json"
    try:
        res = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception:
        return run_dir.name
    model = res.get("model") or "?"
    stop = res.get("stop_reason") or res.get("failure_category") or "unknown"
    elapsed = res.get("elapsed_s")
    elapsed_str = f"{elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "?"
    inst = (res.get("instruction") or "").replace("\n", " ").strip()
    if len(inst) > 42:
        inst = inst[:39] + "..."
    return f"{run_dir.name} | {model} | {stop} ({elapsed_str}) | {inst}"


def run_replay(run_dirs: list[Path], *, monitor_port: int, host: str = "127.0.0.1") -> int:
    """Launch the Web Dashboard in replay mode for one or more recorded runs."""
    cli_bin = resolve_cli_bin()
    cmd = [
        cli_bin,
        "monitor",
        "--host",
        host,
        "--port",
        str(monitor_port),
        "--run-dir",
        *[str(d) for d in run_dirs],
    ]
    print(f"Replay Dashboard: http://{host}:{monitor_port}")
    print("Command:", shlex.join(cmd))
    return subprocess.call(cmd)


def is_port_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    """Return True if a TCP listener is accepting connections on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        return sock.connect_ex((host, port)) == 0


def _tail_log(path: Path | None, lines: int = 30) -> str:
    if path is None or not path.is_file():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def wait_for_server_info(
    url: str,
    *,
    timeout_s: float,
    watched_procs: list[tuple[str, subprocess.Popen[bytes] | subprocess.Popen[str], Path | None]],
) -> dict:
    """Poll `<url>/info` until the server reports ready or a managed process dies."""
    info_url = f"{url.rstrip('/')}/info"
    # Bypass HTTP(S)_PROXY / macOS system proxy for localhost health polling.
    direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_s
    last_error = "connection refused"

    while time.monotonic() < deadline:
        for name, proc, log_path in watched_procs:
            rc = proc.poll()
            if rc is not None:
                tail = _tail_log(log_path)
                detail = f"\n--- {name} log tail ---\n{tail}" if tail else ""
                raise RuntimeError(f"{name} exited prematurely with code {rc}{detail}")

        try:
            with direct_opener.open(info_url, timeout=2.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    lifecycle = payload.get("lifecycle", "active")
                    if lifecycle != "active":
                        raise RuntimeError(
                            f"Connected environment episode is already {lifecycle!r}; restart server or pick another port"
                        )
                    return payload
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = str(exc)

        time.sleep(0.5)

    tails = []
    for name, _, log_path in watched_procs:
        tail = _tail_log(log_path, lines=20)
        if tail:
            tails.append(f"--- {name} log tail ---\n{tail}")
    joined = ("\n" + "\n".join(tails)) if tails else ""
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for {info_url} ({last_error}){joined}")


def terminate_process_gracefully(
    name: str,
    proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    *,
    timeout_s: float = 8.0,
) -> None:
    """Send SIGINT first so server.py runs clean DisableRobot() teardown."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.send_signal(signal.SIGINT)
        except OSError:
            return
    try:
        proc.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        pass

    print(f"[cleanup] {name} did not exit on SIGINT within {timeout_s:.0f}s; sending SIGTERM...", file=sys.stderr)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait(timeout=2.0)


def _prompt_choice(title: str, options: list[tuple[str, str]], default_idx: int = 1) -> str:
    print(f"\n{title}")
    for idx, (_, label) in enumerate(options, start=1):
        print(f"  [{idx}] {label}")
    while True:
        raw = input(f"Select [1-{len(options)}] (default {default_idx}): ").strip()
        if not raw:
            return options[default_idx - 1][0]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        print("Invalid selection; enter a number from the list.")


def _prompt_replay_wizard(monitor_port: int) -> int:
    recent = list_recent_runs(DEFAULT_OUTPUT_ROOT, limit=10)
    if not recent:
        print(f"No recorded runs found in {DEFAULT_OUTPUT_ROOT}", file=sys.stderr)
        return 1
    print("\nRecent runs (newest first):")
    for idx, run_dir in enumerate(recent, start=1):
        print(f"  [{idx}] {summarize_run(run_dir)}")
    raw = input("Enter index or comma-separated indices (default 1): ").strip() or "1"
    chosen: list[Path] = []
    for part in raw.split(","):
        part = part.strip()
        if not part.isdigit() or not (1 <= int(part) <= len(recent)):
            print(f"Invalid selection: {part!r}", file=sys.stderr)
            return 1
        chosen.append(recent[int(part) - 1])
    return run_replay(chosen, monitor_port=monitor_port)


def _load_profile(profile_arg: str | None) -> tuple[str | None, dict[str, str]]:
    if not profile_arg:
        return None, {}
    as_path = Path(profile_arg).expanduser()
    if as_path.is_file():
        return as_path.name, parse_env_file(as_path)
    discovered = discover_profiles(REPO_ROOT)
    if profile_arg in discovered:
        return profile_arg, parse_env_file(discovered[profile_arg])
    available = ", ".join(discovered.keys()) if discovered else "none"
    raise FileNotFoundError(
        f"Profile {profile_arg!r} not found (expected .env.{profile_arg} in {REPO_ROOT}; available: {available})"
    )


def _interactive_choose_profile() -> tuple[str | None, dict[str, str]]:
    discovered = discover_profiles(REPO_ROOT)
    if not discovered:
        print(
            f"\n[note] No `.env.*` profiles found in {REPO_ROOT}.\n"
            f"       Tip: copy `scripts/dobot_xtrainer/profile.env.example` to `.env.<name>`.\n"
            f"       Proceeding with current shell environment variables."
        )
        return None, {}

    options: list[tuple[str, str]] = []
    for name, path in discovered.items():
        vars_ = parse_env_file(path)
        backend = vars_.get("AGENT_BACKEND", "codex")
        model = vars_.get("AGENT_MODEL", "<unset>")
        effort = vars_.get("AGENT_EFFORT", "")
        prov = vars_.get("PROVIDER_PROFILE", "")
        summary = f"{name:12s} ({backend} / {model}"
        if prov:
            summary += f" / {prov}"
        if effort:
            summary += f" / effort={effort}"
        summary += ")"
        options.append((name, summary))
    options.append(("__shell__", "Use current shell UNI_ROBOT_AGENT_* variables"))

    chosen = _prompt_choice("3) Select model profile (`.env.*` in repo root):", options, default_idx=1)
    if chosen == "__shell__":
        return None, {}
    return _load_profile(chosen)


def _assemble_config(args: argparse.Namespace, *, interactive: bool) -> LaunchConfig:
    env = args.env
    safety = args.safety
    preset = args.preset
    attach_existing = bool(args.attach_existing)
    profile_name, profile_vars = _load_profile(args.profile)

    if interactive:
        print("=== Dobot X-Trainer Quick Launcher ===")
        env_choice = _prompt_choice(
            "1) Select run environment:",
            [
                ("fake", "fake         Local in-memory mock arms/cameras (fast API check)"),
                ("sim", "sim          Local MuJoCo 3D physics simulation"),
                ("real-remote", "real-remote  Workstation hardware over SSH + local Agent/Dashboard"),
                ("real-local", "real-local   Everything runs locally on the Dobot workstation"),
                ("replay", "replay       Open Web Dashboard for recent recorded runs"),
            ],
            default_idx=2,
        )
        if env_choice == "replay":
            raise SystemExit(_prompt_replay_wizard(args.monitor_port))
        env = env_choice

        if env == "sim":
            preset = _prompt_choice(
                "2) Select MuJoCo task preset:",
                [(p, p) for p in MUJOCO_PRESETS],
                default_idx=1,
            )
            safety = _prompt_choice(
                "   Select simulation motion/safety tier:",
                [
                    ("smooth", "smooth    Gentle fluid wholepath S-curve (ramp=0.007, pass --pace for 1:1 real-time)"),
                    ("steady", "steady    Standard stepwise control (fast headless)"),
                    ("agile", "agile     Fast wholepath + parallel mode (max_joint_delta=0.45, max_pos=8cm)"),
                    ("readonly", "readonly  Cameras + joint telemetry only (motors disabled)"),
                ],
                default_idx=1,
            )
        elif env in ("real-remote", "real-local"):
            safety = _prompt_choice(
                "2) Select hardware safety tier:",
                [
                    ("readonly", "readonly  Cameras + joint telemetry only (motors disabled)"),
                    ("smoke", "smoke     Conservative low speed (ramp=0.005, max_pos=2.5cm)"),
                    ("steady", "steady    Standard stepwise tabletop speed (ramp=0.01, max_pos=5cm)"),
                    ("smooth", "smooth    Gentle fluid wholepath S-curve (ramp=0.007, max_pos=6cm, recommended)"),
                    ("agile", "agile     Faster wholepath + parallel mode (ramp=0.015, max_joint_delta=0.45)"),
                ],
                default_idx=1,
            )
            if env == "real-remote" and not attach_existing:
                mode_choice = _prompt_choice(
                    "   Workstation server lifecycle:",
                    [
                        ("auto", "Auto-start workstation server.py over SSH (recommended)"),
                        ("attach", "Attach to an already running server (--attach-existing)"),
                    ],
                    default_idx=1,
                )
                attach_existing = mode_choice == "attach"
        else:
            safety = "steady"

        if not profile_name:
            profile_name, profile_vars = _interactive_choose_profile()
    else:
        if not env:
            env = "fake"
        if not safety:
            safety = "readonly" if env in ("real-remote", "real-local") else "steady"

    def _pick(key: str, cli_val: str | None = None, default: str | None = None) -> str | None:
        return _clean_setting(cli_val) or _clean_setting(profile_vars.get(key)) or _clean_setting(os.environ.get(key)) or default

    backend = _pick("AGENT_BACKEND", args.backend, "codex") or "codex"
    model = _pick("AGENT_MODEL", args.model)
    if not model and interactive:
        model = input("\nEnter model name (e.g. gpt-6.2-astra / gemini-4-neon-medium): ").strip()
    if not model:
        raise ValueError("Model name is required (set AGENT_MODEL in `.env.<profile>` or pass `--model`).")

    effort = _pick("AGENT_EFFORT", args.effort)
    provider_profile = _pick("PROVIDER_PROFILE", args.provider_profile)
    provider_url = _pick("UNI_ROBOT_AGENT_PROVIDER_URL")
    api_key = _pick("UNI_ROBOT_AGENT_API_KEY")
    codex_web_search = _pick("CODEX_WEB_SEARCH", default="disabled") or "disabled"
    default_ctx_policy = "observation_window" if (backend != "agy_cli" and provider_url) else "identity"
    context_policy = _pick("CONTEXT_POLICY", args.context_policy, default_ctx_policy) or default_ctx_policy
    horizon_raw = _pick("CONTEXT_OBSERVATION_HORIZON")
    if args.context_horizon is not None:
        horizon = int(args.context_horizon)
    elif horizon_raw and horizon_raw.isdigit():
        horizon = int(horizon_raw)
    elif context_policy == "observation_window":
        horizon = 3
    else:
        horizon = None
    ssh_host = _pick("DOBOT_SSH_HOST", args.ssh_host)
    remote_repo_dir = _pick("DOBOT_REPO_DIR", args.remote_repo_dir)
    robot_id = _pick("ROBOT_ID", default="dobot-xtrainer-01") or "dobot-xtrainer-01"

    def _pick_float(key: str, cli_val: float | None) -> float | None:
        if cli_val is not None:
            return float(cli_val)
        raw = _pick(key)
        return float(raw) if raw is not None else None

    execution_mode = _pick("EXECUTION_MODE", args.execution_mode, "parallel" if safety in ("smooth", "agile") else None)
    motion_execution = _pick("MOTION_EXECUTION", args.motion_execution)
    tool_return_mode = _pick("TOOL_RETURN_MODE", args.tool_return_mode, "background") or "background"
    ramp_step = _pick_float("RAMP_STEP", args.ramp_step)
    max_joint_delta = _pick_float("MAX_JOINT_DELTA", args.max_joint_delta)
    max_step_pos_m = _pick_float("MAX_STEP_POS_M", args.max_step_pos_m)
    max_step_rot_rad = _pick_float("MAX_STEP_ROT_RAD", args.max_step_rot_rad)
    gelsight_left = _pick("GELSIGHT_LEFT", args.gelsight_left)
    gelsight_right = _pick("GELSIGHT_RIGHT", args.gelsight_right)

    default_task = default_task_for(env, safety, preset=preset)
    task = _clean_setting(args.task)
    if interactive and not task:
        entered = input(f"\n4) Task instruction (Enter for default):\n   [{default_task}]\n> ").strip()
        task = entered or default_task
    task = task or default_task

    return LaunchConfig(
        env=env,
        safety=safety,
        profile_name=profile_name,
        profile_vars=profile_vars,
        task=task,
        preset=preset,
        port=int(args.port),
        monitor_port=int(args.monitor_port),
        model=model,
        backend=backend,
        effort=effort,
        provider_profile=provider_profile,
        provider_url=provider_url,
        api_key=api_key,
        codex_web_search=codex_web_search,
        context_policy=context_policy,
        context_observation_horizon=horizon,
        ssh_host=ssh_host,
        remote_repo_dir=remote_repo_dir,
        robot_id=robot_id,
        max_turns=int(args.max_turns),
        timeout_s=int(args.timeout),
        attach_existing=attach_existing,
        output_root=DEFAULT_OUTPUT_ROOT,
        execution_mode=execution_mode,
        motion_execution=motion_execution,
        tool_return_mode=tool_return_mode,
        ramp_step=ramp_step,
        max_joint_delta=max_joint_delta,
        max_step_pos_m=max_step_pos_m,
        max_step_rot_rad=max_step_rot_rad,
        pace=args.pace,
        gelsight_left=gelsight_left,
        gelsight_right=gelsight_right,
    )


def _print_plan(
    cfg: LaunchConfig,
    *,
    server_preview: str | None,
    tunnel_cmd: list[str] | None,
    agent_cmd: list[str],
) -> None:
    print("\n--- Launch Plan ---")
    print(f"  env:       {cfg.env}" + (f" (preset={cfg.preset})" if cfg.env == "sim" else ""))
    extras = []
    if cfg.execution_mode:
        extras.append(f"exec={cfg.execution_mode}")
    effective_motion = cfg.motion_execution or ("wholepath" if cfg.safety in ("smooth", "agile") else None)
    if effective_motion:
        extras.append(f"motion={effective_motion}")
    print(f"  safety:    {cfg.safety}" + (f" ({', '.join(extras)})" if extras else ""))
    if cfg.gelsight_left or cfg.gelsight_right:
        tactile_parts = []
        if cfg.gelsight_left:
            tactile_parts.append(f"left={cfg.gelsight_left}")
        if cfg.gelsight_right:
            tactile_parts.append(f"right={cfg.gelsight_right}")
        print(f"  tactile:   {', '.join(tactile_parts)}")
    print(f"  profile:   {cfg.profile_name or '<shell env>'}")
    print(f"  backend:   {cfg.backend} | model={cfg.model} | effort={cfg.effort or '<default>'} | timeout={'unlimited' if cfg.timeout_s <= 0 else f'{cfg.timeout_s}s'}")
    if cfg.backend != "agy_cli":
        print(
            f"  provider:  url={cfg.provider_url or '<unset>'} | "
            f"profile={cfg.provider_profile or '<default>'} | key={mask_secret(cfg.api_key)}"
        )
    print(f"  task:      {cfg.task}")
    if server_preview:
        print(f"  server:    {server_preview}")
    elif cfg.attach_existing:
        print(f"  server:    <attach existing at 127.0.0.1:{cfg.port}>")
    if tunnel_cmd:
        print(f"  tunnel:    {shlex.join(tunnel_cmd)}")
    print(f"  agent:     {shlex.join(agent_cmd)}")
    print(f"  dashboard: http://127.0.0.1:{cfg.monitor_port}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/dobot_xtrainer/launch.py                                 # Interactive wizard\n"
            "  python scripts/dobot_xtrainer/launch.py --env fake --profile sztu       # Local mock API test\n"
            "  python scripts/dobot_xtrainer/launch.py --env sim --profile sztu        # Local MuJoCo sim\n"
            "  python scripts/dobot_xtrainer/launch.py --env real-remote --safety steady --profile sztu\n"
            "  python scripts/dobot_xtrainer/launch.py --replay                        # Replay latest run\n"
        ),
    )
    parser.add_argument("--env", choices=ENV_CHOICES, default=None, help="Execution environment mode")
    parser.add_argument("--safety", choices=SAFETY_CHOICES, default=None, help="Hardware safety & speed tier")
    parser.add_argument("--profile", default=None, help="Profile name matching `.env.<name>` or explicit path")
    parser.add_argument("--task", default=None, help="Task instruction for the episode")
    parser.add_argument("--preset", choices=MUJOCO_PRESETS, default="pick_place_red_cube", help="MuJoCo preset (--env sim)")
    parser.add_argument("--port", type=int, default=18760, help="Environment server localhost port (default: 18760)")
    parser.add_argument("--monitor-port", type=int, default=18770, help="Web Dashboard port (default: 18770)")
    parser.add_argument("--backend", choices=("codex", "claude_code", "agy_cli"), default=None, help="Override AGENT_BACKEND")
    parser.add_argument("--model", default=None, help="Override AGENT_MODEL")
    parser.add_argument("--effort", choices=EFFORT_CHOICES, default=None, help="Override AGENT_EFFORT")
    parser.add_argument("--provider-profile", default=None, help="Override PROVIDER_PROFILE")
    parser.add_argument("--ssh-host", default=None, help="Override DOBOT_SSH_HOST for `--env real-remote`")
    parser.add_argument("--remote-repo-dir", default=None, help="Override DOBOT_REPO_DIR for `--env real-remote`")
    parser.add_argument("--max-turns", type=int, default=0, help="Max agent turns (0 = unlimited)")
    parser.add_argument("--timeout", type=int, default=0, help="Episode timeout seconds (0 = unlimited, default: 0)")
    parser.add_argument("--execution-mode", choices=("parallel", "replanning"), default=None, help="Override tool executor mode")
    parser.add_argument(
        "--context-policy",
        choices=("identity", "observation_window", "sliding_window"),
        default=None,
        help="Context history policy (default: observation_window when provider URL is set, else identity)",
    )
    parser.add_argument("--context-horizon", type=int, default=None, help="Observation window image horizon (default: 3)")
    parser.add_argument(
        "--tool-return-mode",
        choices=("immediate", "background"),
        default=None,
        help="override tool return mode (default: TOOL_RETURN_MODE, else the CLI default 'background')",
    )
    parser.add_argument("--motion-execution", choices=("stepwise", "wholepath"), default=None, help="Override Direct trajectory mode")
    parser.add_argument("--ramp-step", type=float, default=None, help="Override ServoJ ramp step (rad/tick)")
    parser.add_argument("--max-joint-delta", type=float, default=None, help="Override max IK joint step (rad)")
    parser.add_argument("--max-step-pos-m", type=float, default=None, help="Override max pose step displacement (m)")
    parser.add_argument("--max-step-rot-rad", type=float, default=None, help="Override max pose step rotation (rad)")
    parser.add_argument(
        "--pace",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force 1:1 real-time 33Hz pacing on/off in server.py (off by default for fast headless sim/fake)",
    )
    parser.add_argument("--gelsight-left", default=None, help="Enable left GelSight Mini tactile camera ('auto', serial, or /dev/videoN)")
    parser.add_argument("--gelsight-right", default=None, help="Enable right GelSight Mini tactile camera ('auto', serial, or /dev/videoN)")
    parser.add_argument("--attach-existing", action="store_true", help="Attach to an already running server.py")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved commands and exit without running")
    parser.add_argument("--validate", action="store_true", help="Run `uni-robot-agent --validate-config` offline")
    parser.add_argument(
        "--replay",
        nargs="*",
        default=None,
        metavar="RUN_OR_COUNT",
        help="Replay recorded runs in Web Dashboard (no arg = latest, N = latest N, or run dirs)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.replay is not None:
        try:
            dirs = resolve_replay_dirs(args.replay, DEFAULT_OUTPUT_ROOT)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        return run_replay(dirs, monitor_port=args.monitor_port)

    interactive = len(raw_argv) == 0
    try:
        cfg = _assemble_config(args, interactive=interactive)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if cfg.env == "real-remote":
        if not cfg.attach_existing and (not cfg.ssh_host or not cfg.remote_repo_dir):
            print(
                "Error: `--env real-remote` requires DOBOT_SSH_HOST and DOBOT_REPO_DIR "
                "(in `.env.<profile>` or via `--ssh-host`/`--remote-repo-dir`), or pass `--attach-existing`.",
                file=sys.stderr,
            )
            return 2
        if cfg.attach_existing and not is_port_open("127.0.0.1", cfg.port) and not cfg.ssh_host:
            print(
                f"Error: 127.0.0.1:{cfg.port} is not listening and DOBOT_SSH_HOST is unset to open an SSH tunnel.",
                file=sys.stderr,
            )
            return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    server_out_dir = f"/tmp/xtrainer_server_{stamp}"
    local_log_dir = Path(f"/tmp/xtrainer_launch_{stamp}")

    if cfg.attach_existing:
        server_preview = None
        remote_ssh_cmd = None
        local_server_cmd = None
    elif cfg.env == "real-remote":
        assert cfg.ssh_host and cfg.remote_repo_dir
        remote_server_cmd = build_server_cmd(
            env=cfg.env,
            safety=cfg.safety,
            port=cfg.port,
            output_dir=server_out_dir,
            instruction=cfg.task,
            robot_id=cfg.robot_id,
            preset=cfg.preset,
            python_bin=".venv/bin/python",
            motion_execution=cfg.motion_execution,
            ramp_step=cfg.ramp_step,
            max_joint_delta=cfg.max_joint_delta,
            max_step_pos_m=cfg.max_step_pos_m,
            max_step_rot_rad=cfg.max_step_rot_rad,
            pace=cfg.pace,
            gelsight_left=cfg.gelsight_left,
            gelsight_right=cfg.gelsight_right,
        )
        remote_shell = f"cd {shlex.quote(cfg.remote_repo_dir)} && {shlex.join(remote_server_cmd)}"
        remote_ssh_cmd = ["ssh", "-tt", "-o", "ServerAliveInterval=15", cfg.ssh_host, remote_shell]
        server_preview = shlex.join(remote_ssh_cmd)
        local_server_cmd = None
    else:
        local_server_cmd = build_server_cmd(
            env=cfg.env,
            safety=cfg.safety,
            port=cfg.port,
            output_dir=server_out_dir,
            instruction=cfg.task,
            robot_id=cfg.robot_id,
            preset=cfg.preset,
            python_bin=resolve_local_python(),
            motion_execution=cfg.motion_execution,
            ramp_step=cfg.ramp_step,
            max_joint_delta=cfg.max_joint_delta,
            max_step_pos_m=cfg.max_step_pos_m,
            max_step_rot_rad=cfg.max_step_rot_rad,
            pace=cfg.pace,
            gelsight_left=cfg.gelsight_left,
            gelsight_right=cfg.gelsight_right,
        )
        server_preview = shlex.join(local_server_cmd)
        remote_ssh_cmd = None

    tunnel_cmd: list[str] | None = None
    if cfg.env == "real-remote" and cfg.ssh_host and not (cfg.attach_existing and is_port_open("127.0.0.1", cfg.port)):
        tunnel_cmd = [
            "ssh",
            "-N",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"{cfg.port}:127.0.0.1:{cfg.port}",
            cfg.ssh_host,
        ]

    agent_cmd, agent_env = build_agent_cmd_and_env(cfg, validate_only=args.validate)
    _, proxy_notes = sanitize_proxy_env(dict(os.environ))
    _print_plan(cfg, server_preview=server_preview, tunnel_cmd=tunnel_cmd, agent_cmd=agent_cmd)
    if proxy_notes:
        print(f"  proxy_fix: {'; '.join(proxy_notes)}")

    if args.dry_run:
        return 0
    if args.validate:
        return subprocess.call(agent_cmd, cwd=str(REPO_ROOT), env=agent_env)

    # Pre-flight port collision checks.
    if not cfg.attach_existing and is_port_open("127.0.0.1", cfg.port):
        print(
            f"Error: localhost:{cfg.port} is already in use. Stop the existing server, use `--attach-existing`, "
            "or select another `--port`.",
            file=sys.stderr,
        )
        return 1
    if is_port_open("127.0.0.1", cfg.monitor_port):
        print(
            f"Error: Dashboard port localhost:{cfg.monitor_port} is already in use. Pick another `--monitor-port`.",
            file=sys.stderr,
        )
        return 1

    # Physical hardware motor-enable safety confirmation (cannot be skipped).
    if cfg.env in ("real-remote", "real-local") and cfg.safety != "readonly":
        print(
            "\n[PHYSICAL HARDWARE CONFIRMATION]\n"
            f"  This will enable physical motors (`{cfg.safety}` tier, --execute) on Dobot X-Trainer.\n"
            "  Verify: tabletop is clear, hardware E-stop is within reach, and no other process holds the arms."
        )
        try:
            answer = input("Type `yes` to proceed (anything else aborts): ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "yes":
            print("Aborted before starting physical hardware.")
            return 1

    before_runs = {p.name for p in list_recent_runs(cfg.output_root, limit=20)}
    local_log_dir.mkdir(parents=True, exist_ok=True)
    watched: list[tuple[str, subprocess.Popen[str], Path | None]] = []
    server_proc: subprocess.Popen[str] | None = None
    tunnel_proc: subprocess.Popen[str] | None = None
    log_handles: list = []
    exit_code = 1

    try:
        if remote_ssh_cmd is not None:
            log_path = local_log_dir / "remote_server.log"
            fh = log_path.open("w", encoding="utf-8")
            log_handles.append(fh)
            print(f"\n[1/3] Starting remote workstation server (log: {log_path})...")
            server_proc = subprocess.Popen(
                remote_ssh_cmd,
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            watched.append(("remote_server", server_proc, log_path))
        elif local_server_cmd is not None:
            log_path = local_log_dir / "server.log"
            fh = log_path.open("w", encoding="utf-8")
            log_handles.append(fh)
            print(f"\n[1/2] Starting local environment server (log: {log_path})...")
            server_proc = subprocess.Popen(
                local_server_cmd,
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            watched.append(("local_server", server_proc, log_path))

        if tunnel_cmd is not None:
            tlog = local_log_dir / "ssh_tunnel.log"
            tfh = tlog.open("w", encoding="utf-8")
            log_handles.append(tfh)
            print(f"[2/3] Opening SSH port forward 127.0.0.1:{cfg.port} -> remote:{cfg.port}...")
            tunnel_proc = subprocess.Popen(
                tunnel_cmd,
                stdin=subprocess.DEVNULL,
                stdout=tfh,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            watched.append(("ssh_tunnel", tunnel_proc, tlog))

        print(f"Waiting for environment health at http://127.0.0.1:{cfg.port}/info ...")
        info = wait_for_server_info(f"http://127.0.0.1:{cfg.port}", timeout_s=45.0, watched_procs=watched)
        env_meta = info.get("environment", {}).get("metadata", {})
        print(
            "Server ready: "
            f"physical={env_meta.get('physical_hardware')}, "
            f"execute={env_meta.get('execute')}, "
            f"cal_verified={env_meta.get('calibration_physically_verified')}, "
            f"lifecycle={info.get('lifecycle')}"
        )
        print(f"Dashboard URL: http://127.0.0.1:{cfg.monitor_port}\n")

        exit_code = subprocess.call(agent_cmd, cwd=str(REPO_ROOT), env=agent_env)
    except KeyboardInterrupt:
        print("\nInterrupted by user; shutting down cleanly...")
        exit_code = 130
    except Exception as exc:
        print(f"\nLauncher error: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if tunnel_proc is not None:
            terminate_process_gracefully("ssh_tunnel", tunnel_proc, timeout_s=4.0)
        if server_proc is not None:
            terminate_process_gracefully("environment.server", server_proc, timeout_s=8.0)
        for fh in log_handles:
            try:
                fh.close()
            except Exception:
                pass

    after_runs = list_recent_runs(cfg.output_root, limit=5)
    new_runs = [p for p in after_runs if p.name not in before_runs]
    if new_runs:
        print(f"\nRun recorded: {new_runs[0]}")
        print(f"Replay anytime: .venv/bin/python scripts/dobot_xtrainer/launch.py --replay {new_runs[0].name}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
