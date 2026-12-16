"""HTTP EnvironmentService host for Dobot X-Trainer (fake or real hardware)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from uni_robot_agent.artifacts.run import write_json_atomic
from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.services.environment.contracts import EpisodeInfo
from uni_robot_agent.services.environment.device_contracts import DeviceEpisodeInfo
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.environment.snapshots import SnapshotStore
from uni_robot_agent.services.hosting import HttpServer, create_app, serve

from .adapter import DobotXTrainerAdapter, XTrainerSafetyConfig
from .calibration import (
    XTrainerCalibrationManifest,
    load_calibration_manifest,
    load_default_calibration_manifest,
)
from .direct_adapter import DobotXTrainerDirectAdapter, XTrainerDirectSafetyConfig
from .hardware import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_GELSIGHT_GRIPPER_MIN_POS,
    DEFAULT_GELSIGHT_GRIPPER_TORQUE_LIMIT,
    LEFT_WRIST_CAMERA_SERIAL,
    RIGHT_WRIST_CAMERA_SERIAL,
    TOP_CAMERA_SERIAL,
    XTRAINER_RESET_POSE,
    DobotArmConfig,
    DobotTcpArm,
    FakeDobotArm,
    FakeFeetechGripper,
    FeetechGripper,
    FeetechGripperConfig,
    GelSightCameraConfig,
    GelSightMiniCamera,
    SyntheticGelSightCamera,
    SyntheticXTrainerCamera,
    build_realsense_cameras,
)

# Mirror-symmetric top-down home joints matching sim/scene.py (kept literal to avoid eager MuJoCo import).
_DIRECT_FAKE_LEFT_HOME = [-1.21559, 0.19024, -1.55216, -0.20887, 1.57088, 1.92593]
_DIRECT_FAKE_RIGHT_HOME = [1.21559, -0.19024, 1.55216, 0.20887, -1.57088, -1.92593]


def build_fake_devices(*, direct_home: bool = False, gelsight_left: bool = False, gelsight_right: bool = False):
    """Build in-memory arms, grippers, and synthetic cameras for offline/dry-run validation."""
    holder: dict[str, Any] = {}
    left_arm = FakeDobotArm(_DIRECT_FAKE_LEFT_HOME if direct_home else None)
    right_arm = FakeDobotArm(_DIRECT_FAKE_RIGHT_HOME if direct_home else None)
    left_gripper = FakeFeetechGripper(1.0)
    right_gripper = FakeFeetechGripper(1.0)

    def _state_fn():
        adapter = holder.get("adapter")
        if adapter is not None and hasattr(adapter, "synthetic_state_summary"):
            return adapter.synthetic_state_summary()
        return {
            "step": getattr(adapter, "_steps", 0),
            "left_joints": left_arm.read_joints().tolist(),
            "right_joints": right_arm.read_joints().tolist(),
            "left_gripper": left_gripper.read(),
            "right_gripper": right_gripper.read(),
        }

    cameras: dict[str, Any] = {
        name: SyntheticXTrainerCamera(name, _state_fn)
        for name in ("top", "left_wrist", "right_wrist")
    }
    if gelsight_left:
        cameras["left_tactile"] = SyntheticGelSightCamera("left_tactile", _state_fn, arm="left")
    if gelsight_right:
        cameras["right_tactile"] = SyntheticGelSightCamera("right_tactile", _state_fn, arm="right")

    return {
        "left_arm": left_arm,
        "right_arm": right_arm,
        "left_gripper": left_gripper,
        "right_gripper": right_gripper,
        "cameras": cameras,
        "_holder": holder,
    }


def build_service(
    output_dir: Path | str,
    *,
    episode_id: str,
    instruction: str,
    robot_id: str = "dobot-xtrainer-01",
    execute: bool = False,
    physical_hardware: bool = True,
    control_frequency_hz: float = DEFAULT_CONTROL_HZ,
    max_episode_steps: int = 0,
    safety: XTrainerSafetyConfig | None = None,
    pace: bool = True,
    devices: dict | None = None,
) -> EnvironmentService:
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    devs = devices if devices is not None else build_fake_devices()
    holder = devs.get("_holder")
    adapter = DobotXTrainerAdapter(
        left_arm=devs["left_arm"],
        right_arm=devs["right_arm"],
        left_gripper=devs["left_gripper"],
        right_gripper=devs["right_gripper"],
        cameras=devs["cameras"],
        episode_id=episode_id,
        robot_id=robot_id,
        execute=execute,
        physical_hardware=physical_hardware,
        control_frequency_hz=control_frequency_hz,
        max_episode_steps=max_episode_steps,
        safety=safety,
        pace=pace,
    )
    if isinstance(holder, dict):
        holder["adapter"] = adapter
    try:
        info = DeviceEpisodeInfo(
            episode_id=episode_id,
            task=instruction,
            integration="dobot_xtrainer",
            environment=adapter.description,
            metadata={"instruction": instruction, "skill_namespace": "dobot_xtrainer"},
            capabilities=["device_steps", "published_observations"],
        )
        artifacts = ArtifactStore(root)
        service = EnvironmentService(adapter, info, artifacts, SnapshotStore(artifacts))
        service.initialize()
        return service
    except BaseException:
        adapter.close()
        raise


@contextmanager
def running_xtrainer_server(
    output_dir: Path | str,
    *,
    episode_id: str = "xtrainer-episode",
    instruction: str = "Dobot X-Trainer task",
    robot_id: str = "xtrainer-sim-01",
    execute: bool = False,
    physical_hardware: bool = False,
    control_frequency_hz: float = DEFAULT_CONTROL_HZ,
    max_episode_steps: int = 0,
    safety: XTrainerSafetyConfig | None = None,
    pace: bool = False,
    devices: dict | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
):
    root = Path(output_dir).resolve()
    service = build_service(
        root,
        episode_id=episode_id,
        instruction=instruction,
        robot_id=robot_id,
        execute=execute,
        physical_hardware=physical_hardware,
        control_frequency_hz=control_frequency_hz,
        max_episode_steps=max_episode_steps,
        safety=safety,
        pace=pace,
        devices=devices,
    )
    app = create_app(build_router(service), on_close=service.close)
    server = HttpServer(app, host=host, port=port)
    server.start_background()
    try:
        yield server.url, service
    finally:
        try:
            outcome = service.backend.finish("server_shutdown")
            write_json_atomic(root / "environment-outcome.json", outcome, allow_nan=False)
        finally:
            server.stop()


def build_direct_service(
    output_dir: Path | str,
    *,
    episode_id: str,
    instruction: str,
    robot_id: str = "dobot-xtrainer-01",
    calibration: XTrainerCalibrationManifest | None = None,
    execute: bool = False,
    physical_hardware: bool = True,
    allow_unverified_calibration: bool = False,
    depth_enabled: bool = True,
    calibration_enabled: bool = True,
    camera_calibration_source: str = "manifest",
    control_frequency_hz: float = DEFAULT_CONTROL_HZ,
    max_episode_steps: int = 0,
    safety: XTrainerDirectSafetyConfig | None = None,
    pace: bool = True,
    motion_execution: str = "stepwise",
    reset_on_start: bool = False,
    devices: dict | None = None,
) -> EnvironmentService:
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    devs = devices if devices is not None else build_fake_devices(direct_home=True)
    holder = devs.get("_holder")
    adapter = DobotXTrainerDirectAdapter(
        left_arm=devs["left_arm"],
        right_arm=devs["right_arm"],
        left_gripper=devs["left_gripper"],
        right_gripper=devs["right_gripper"],
        cameras=devs["cameras"],
        episode_id=episode_id,
        robot_id=robot_id,
        calibration=calibration,
        execute=execute,
        physical_hardware=physical_hardware,
        allow_unverified_calibration=allow_unverified_calibration,
        depth_enabled=depth_enabled,
        calibration_enabled=calibration_enabled,
        camera_calibration_source=camera_calibration_source,  # type: ignore[arg-type]
        control_frequency_hz=control_frequency_hz,
        max_episode_steps=max_episode_steps,
        safety=safety,
        pace=pace,
        motion_execution=motion_execution,  # type: ignore[arg-type]
    )
    if isinstance(holder, dict):
        holder["adapter"] = adapter
    try:
        if reset_on_start and execute:
            adapter.smooth_reset(XTRAINER_RESET_POSE)
        info = EpisodeInfo(
            episode_id=episode_id,
            task=instruction,
            integration="dobot_xtrainer",
            environment=adapter.description,
            metadata={"instruction": instruction, "skill_namespace": "dobot_xtrainer"},
            capabilities=["steps", "goal_region_search", "published_observations"],
        )
        artifacts = ArtifactStore(root)
        service = EnvironmentService(adapter, info, artifacts, SnapshotStore(artifacts))
        service.initialize()
        return service
    except BaseException:
        adapter.close()
        raise


@contextmanager
def running_xtrainer_direct_server(
    output_dir: Path | str,
    *,
    episode_id: str = "xtrainer-direct-episode",
    instruction: str = "Dobot X-Trainer Direct task",
    robot_id: str = "xtrainer-direct-01",
    calibration: XTrainerCalibrationManifest | None = None,
    execute: bool = False,
    physical_hardware: bool = False,
    allow_unverified_calibration: bool = False,
    depth_enabled: bool = True,
    calibration_enabled: bool = True,
    camera_calibration_source: str = "manifest",
    control_frequency_hz: float = DEFAULT_CONTROL_HZ,
    max_episode_steps: int = 0,
    safety: XTrainerDirectSafetyConfig | None = None,
    pace: bool = False,
    motion_execution: str = "stepwise",
    reset_on_start: bool = False,
    devices: dict | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
):
    root = Path(output_dir).resolve()
    service = build_direct_service(
        root,
        episode_id=episode_id,
        instruction=instruction,
        robot_id=robot_id,
        calibration=calibration,
        execute=execute,
        physical_hardware=physical_hardware,
        allow_unverified_calibration=allow_unverified_calibration,
        depth_enabled=depth_enabled,
        calibration_enabled=calibration_enabled,
        camera_calibration_source=camera_calibration_source,
        control_frequency_hz=control_frequency_hz,
        max_episode_steps=max_episode_steps,
        safety=safety,
        pace=pace,
        motion_execution=motion_execution,
        reset_on_start=reset_on_start,
        devices=devices,
    )
    app = create_app(build_router(service), on_close=service.close)
    server = HttpServer(app, host=host, port=port)
    server.start_background()
    try:
        yield server.url, service
    finally:
        try:
            outcome = service.backend.finish("server_shutdown")
            write_json_atomic(root / "environment-outcome.json", outcome, allow_nan=False)
        finally:
            server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="xtrainer-run-1")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--robot-id", default="dobot-xtrainer-01")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument(
        "--mode",
        choices=("device", "direct"),
        default="device",
        help="'device' serves DeviceEpisodeInfo (readonly/hybrid); 'direct' serves EpisodeInfo with FK/IK & collision preflight",
    )
    parser.add_argument("--execute", action="store_true", help="Explicitly allow enabling motors")
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Keep motors disabled (the default); accepted so the documented launch flags resolve",
    )
    parser.add_argument("--fake-hardware", action="store_true", help="Use in-memory fake arms/grippers and synthetic cameras")
    parser.add_argument("--mujoco", action="store_true", help="Back the server with MuJoCo X-Trainer bottom-layer devices")
    parser.add_argument("--task-preset", default="pick_place_red_cube", help="MuJoCo task preset when --mujoco is set")
    parser.add_argument(
        "--init-pose",
        choices=("home", "reset"),
        default="reset",
        help="MuJoCo initial arm posture when --mujoco is set (default: 'reset' matching XTRAINER_RESET_POSE)",
    )
    parser.add_argument(
        "--calibration",
        "--calibration-file",
        type=Path,
        default=None,
        help=(
            "Path to JSON calibration manifest (direct mode). When omitted, the bundled station "
            "hand-eye manifest is used if present, otherwise the unverified CAD-nominal manifest."
        ),
    )
    parser.add_argument(
        "--allow-unverified-calibration",
        action="store_true",
        help="Allow enabling physical hardware Direct control with physically_verified=False calibration",
    )
    parser.add_argument(
        "--depth",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable depth frames in direct mode when supported by cameras (disabled by default to match real RGB-only cameras)",
    )
    parser.add_argument("--no-calibration", action="store_true", help="Disable camera intrinsics/extrinsics in direct mode")
    parser.add_argument("--left-robot-ip", default="192.168.5.1")
    parser.add_argument("--right-robot-ip", default="192.168.5.2")
    parser.add_argument("--left-gripper-port", default="/dev/ttyUSB1")
    parser.add_argument("--right-gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--left-gripper-id", type=int, default=21)
    parser.add_argument("--right-gripper-id", type=int, default=22)
    parser.add_argument("--camera-top-serial", default=TOP_CAMERA_SERIAL)
    parser.add_argument("--camera-left-wrist-serial", default=LEFT_WRIST_CAMERA_SERIAL)
    parser.add_argument("--camera-right-wrist-serial", default=RIGHT_WRIST_CAMERA_SERIAL)
    parser.add_argument("--gelsight-left", default=None, help="Enable left tactile GelSight Mini camera ('auto', serial, or /dev/videoN)")
    parser.add_argument("--gelsight-right", default=None, help="Enable right tactile GelSight Mini camera ('auto', serial, or /dev/videoN)")
    parser.add_argument("--left-gripper-min-pos", type=int, default=None)
    parser.add_argument("--left-gripper-max-pos", type=int, default=3052)
    parser.add_argument("--left-gripper-torque-limit", type=int, default=None)
    parser.add_argument("--right-gripper-min-pos", type=int, default=None)
    parser.add_argument("--right-gripper-max-pos", type=int, default=3052)
    parser.add_argument("--right-gripper-torque-limit", type=int, default=None)
    parser.add_argument("--control-hz", type=float, default=DEFAULT_CONTROL_HZ)
    parser.add_argument("--max-joint-delta", type=float, default=0.15)
    parser.add_argument("--max-step-pos-m", type=float, default=0.05)
    parser.add_argument("--max-step-rot-rad", type=float, default=0.35)
    parser.add_argument(
        "--max-gripper-delta",
        type=float,
        default=None,
        help="Max normalized gripper delta per step (default: 1.0 in direct mode with smooth ramping, 0.5 in device mode)",
    )
    parser.add_argument(
        "--ramp-step",
        type=float,
        default=0.01,
        help="Per-tick joint interpolation step in rad for physical hardware ServoJ streaming (matches X-Trainer-Pi05-Lerobot; 0 disables)",
    )
    parser.add_argument(
        "--ramp-max-steps",
        type=int,
        default=100,
        help="Maximum interpolation substeps per ServoJ ramp or smooth_reset (matches X-Trainer-Pi05-Lerobot)",
    )
    parser.add_argument(
        "--motion-execution",
        choices=("stepwise", "wholepath"),
        default="stepwise",
        help="Direct trajectory mode: stepwise (per-segment HTTP) or wholepath (continuous smooth ServoJ streaming)",
    )
    parser.add_argument(
        "--reset-on-start",
        action="store_true",
        help="Smoothly interpolate to XTRAINER_RESET_POSE on startup in direct --execute mode (matches X-Trainer-Pi05-Lerobot)",
    )
    parser.add_argument(
        "--pace",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pace ServoJ substeps to real-time --control-hz (default: on for physical hardware, off for fast sim/fake; pass --pace in --mujoco for 1:1 real-time smooth motion)",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=0,
        help="Max episode steps (0 = unlimited, default: 0)",
    )
    args = parser.parse_args()

    if args.read_only and args.execute:
        parser.error("--read-only conflicts with --execute")
    if args.read_only:
        args.execute = False

    if args.fake_hardware and args.mujoco:
        parser.error("Choose at most one of --fake-hardware and --mujoco")
    if (args.gelsight_left or args.gelsight_right) and args.mode != "direct":
        parser.error("--gelsight-left/--gelsight-right are only supported with --mode direct")

    if args.fake_hardware:
        devices = build_fake_devices(
            direct_home=(args.mode == "direct"),
            gelsight_left=bool(args.gelsight_left),
            gelsight_right=bool(args.gelsight_right),
        )
        physical = False
        pace = False
    elif args.mujoco:
        from ..sim.devices import build_mujoco_xtrainer_devices

        devices = build_mujoco_xtrainer_devices(
            task_preset=args.task_preset,
            control_frequency_hz=min(float(args.control_hz), 33.0),
            init_pose=args.init_pose,
            rgb_only=not bool(args.depth),
        )
        physical = False
        pace = False
    else:
        left_min_pos = (
            int(args.left_gripper_min_pos)
            if args.left_gripper_min_pos is not None
            else (DEFAULT_GELSIGHT_GRIPPER_MIN_POS if args.gelsight_left else 2048)
        )
        left_torque = (
            int(args.left_gripper_torque_limit)
            if args.left_gripper_torque_limit is not None
            else (DEFAULT_GELSIGHT_GRIPPER_TORQUE_LIMIT if args.gelsight_left else None)
        )
        right_min_pos = (
            int(args.right_gripper_min_pos)
            if args.right_gripper_min_pos is not None
            else (DEFAULT_GELSIGHT_GRIPPER_MIN_POS if args.gelsight_right else 2048)
        )
        right_torque = (
            int(args.right_gripper_torque_limit)
            if args.right_gripper_torque_limit is not None
            else (DEFAULT_GELSIGHT_GRIPPER_TORQUE_LIMIT if args.gelsight_right else None)
        )
        cameras: dict[str, Any] = dict(
            build_realsense_cameras(
                top_serial=args.camera_top_serial,
                left_wrist_serial=args.camera_left_wrist_serial,
                right_wrist_serial=args.camera_right_wrist_serial,
            )
        )
        if args.gelsight_left:
            cameras["left_tactile"] = GelSightMiniCamera(
                GelSightCameraConfig(name="left_tactile", device=args.gelsight_left)
            )
        if args.gelsight_right:
            cameras["right_tactile"] = GelSightMiniCamera(
                GelSightCameraConfig(name="right_tactile", device=args.gelsight_right)
            )
        devices = {
            "left_arm": DobotTcpArm(DobotArmConfig(ip=args.left_robot_ip, control_hz=args.control_hz)),
            "right_arm": DobotTcpArm(DobotArmConfig(ip=args.right_robot_ip, control_hz=args.control_hz)),
            "left_gripper": FeetechGripper(
                FeetechGripperConfig(
                    port=args.left_gripper_port,
                    motor_id=args.left_gripper_id,
                    min_position=left_min_pos,
                    max_position=int(args.left_gripper_max_pos),
                    torque_limit=left_torque,
                )
            ),
            "right_gripper": FeetechGripper(
                FeetechGripperConfig(
                    port=args.right_gripper_port,
                    motor_id=args.right_gripper_id,
                    min_position=right_min_pos,
                    max_position=int(args.right_gripper_max_pos),
                    torque_limit=right_torque,
                )
            ),
            "cameras": cameras,
        }
        physical = True
        pace = True

    if args.pace is not None:
        pace = bool(args.pace)

    if args.mode == "direct":
        cal_manifest = (
            load_calibration_manifest(args.calibration)
            if args.calibration is not None
            else load_default_calibration_manifest(station_id=args.robot_id)
        )
        max_gripper_delta = 1.0 if args.max_gripper_delta is None else args.max_gripper_delta
        direct_safety = XTrainerDirectSafetyConfig(
            max_joint_delta_rad=args.max_joint_delta,
            max_step_pos_m=args.max_step_pos_m,
            max_step_rot_rad=args.max_step_rot_rad,
            max_gripper_delta=max_gripper_delta,
            ramp_step_rad=args.ramp_step,
            ramp_max_steps=args.ramp_max_steps,
        )
        service = build_direct_service(
            args.output_dir,
            episode_id=args.run_id,
            instruction=args.instruction,
            robot_id=args.robot_id,
            calibration=cal_manifest,
            execute=args.execute,
            physical_hardware=physical,
            allow_unverified_calibration=args.allow_unverified_calibration,
            depth_enabled=bool(args.depth),
            calibration_enabled=not args.no_calibration,
            control_frequency_hz=args.control_hz,
            max_episode_steps=args.max_episode_steps,
            safety=direct_safety,
            pace=pace,
            motion_execution=args.motion_execution,
            reset_on_start=args.reset_on_start,
            devices=devices,
        )
    else:
        max_gripper_delta = 0.5 if args.max_gripper_delta is None else args.max_gripper_delta
        safety = XTrainerSafetyConfig(
            max_joint_delta_rad=args.max_joint_delta,
            max_gripper_delta=max_gripper_delta,
        )
        service = build_service(
            args.output_dir,
            episode_id=args.run_id,
            instruction=args.instruction,
            robot_id=args.robot_id,
            execute=args.execute,
            physical_hardware=physical,
            control_frequency_hz=args.control_hz,
            max_episode_steps=args.max_episode_steps,
            safety=safety,
            pace=pace,
            devices=devices,
        )
    app = create_app(build_router(service), on_close=service.close)
    try:
        serve(app, host=args.host, port=args.port)
    finally:
        try:
            outcome = service.backend.finish("server_shutdown")
            write_json_atomic(Path(args.output_dir).resolve() / "environment-outcome.json", outcome, allow_nan=False)
        finally:
            service.close()


if __name__ == "__main__":
    main()
