"""HTTP EnvironmentService host for Dobot X-Trainer (fake or real hardware)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

from uni_robot_agent.artifacts.run import write_json_atomic
from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.services.environment.device_contracts import DeviceEpisodeInfo
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.environment.snapshots import SnapshotStore
from uni_robot_agent.services.hosting import HttpServer, create_app, serve

from .adapter import DobotXTrainerAdapter, XTrainerSafetyConfig
from .hardware import (
    DEFAULT_CONTROL_HZ,
    LEFT_WRIST_CAMERA_SERIAL,
    RIGHT_WRIST_CAMERA_SERIAL,
    TOP_CAMERA_SERIAL,
    DobotArmConfig,
    DobotTcpArm,
    FakeDobotArm,
    FakeFeetechGripper,
    FeetechGripper,
    FeetechGripperConfig,
    SyntheticXTrainerCamera,
    build_realsense_cameras,
)


def build_fake_devices():
    """Build in-memory arms, grippers, and synthetic cameras for offline/dry-run validation."""
    holder: dict[str, DobotXTrainerAdapter] = {}
    state_fn = lambda: holder["adapter"].synthetic_state_summary() if "adapter" in holder else {
        "step": 0, "left_joints": [0.0] * 6, "right_joints": [0.0] * 6, "left_gripper": 1.0, "right_gripper": 1.0,
    }
    return {
        "left_arm": FakeDobotArm(),
        "right_arm": FakeDobotArm(),
        "left_gripper": FakeFeetechGripper(1.0),
        "right_gripper": FakeFeetechGripper(1.0),
        "cameras": {
            name: SyntheticXTrainerCamera(name, state_fn)
            for name in ("top", "left_wrist", "right_wrist")
        },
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
    max_episode_steps: int = 1000,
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
    max_episode_steps: int = 1000,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="xtrainer-run-1")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--robot-id", default="dobot-xtrainer-01")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument("--execute", action="store_true", help="Explicitly allow enabling motors")
    parser.add_argument("--fake-hardware", action="store_true", help="Use in-memory fake arms/grippers and synthetic cameras")
    parser.add_argument("--mujoco", action="store_true", help="Back the DeviceEpisodeInfo service with MuJoCo X-Trainer devices")
    parser.add_argument("--task-preset", default="pick_place_red_cube", help="MuJoCo task preset when --mujoco is set")
    parser.add_argument("--left-robot-ip", default="192.168.5.1")
    parser.add_argument("--right-robot-ip", default="192.168.5.2")
    parser.add_argument("--left-gripper-port", default="/dev/ttyUSB1")
    parser.add_argument("--right-gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--left-gripper-id", type=int, default=21)
    parser.add_argument("--right-gripper-id", type=int, default=22)
    parser.add_argument("--camera-top-serial", default=TOP_CAMERA_SERIAL)
    parser.add_argument("--camera-left-wrist-serial", default=LEFT_WRIST_CAMERA_SERIAL)
    parser.add_argument("--camera-right-wrist-serial", default=RIGHT_WRIST_CAMERA_SERIAL)
    parser.add_argument("--control-hz", type=float, default=DEFAULT_CONTROL_HZ)
    parser.add_argument("--max-joint-delta", type=float, default=0.15)
    parser.add_argument("--max-gripper-delta", type=float, default=0.5)
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    args = parser.parse_args()

    if args.fake_hardware and args.mujoco:
        parser.error("Choose at most one of --fake-hardware and --mujoco")

    if args.fake_hardware:
        devices = build_fake_devices()
        physical = False
        pace = False
    elif args.mujoco:
        from ..sim.devices import build_mujoco_xtrainer_devices

        devices = build_mujoco_xtrainer_devices(
            task_preset=args.task_preset,
            control_frequency_hz=min(float(args.control_hz), 25.0),
        )
        physical = False
        pace = False
    else:
        devices = {
            "left_arm": DobotTcpArm(DobotArmConfig(ip=args.left_robot_ip, control_hz=args.control_hz)),
            "right_arm": DobotTcpArm(DobotArmConfig(ip=args.right_robot_ip, control_hz=args.control_hz)),
            "left_gripper": FeetechGripper(FeetechGripperConfig(port=args.left_gripper_port, motor_id=args.left_gripper_id)),
            "right_gripper": FeetechGripper(FeetechGripperConfig(port=args.right_gripper_port, motor_id=args.right_gripper_id)),
            "cameras": build_realsense_cameras(
                top_serial=args.camera_top_serial,
                left_wrist_serial=args.camera_left_wrist_serial,
                right_wrist_serial=args.camera_right_wrist_serial,
            ),
        }
        physical = True
        pace = True

    safety = XTrainerSafetyConfig(
        max_joint_delta_rad=args.max_joint_delta,
        max_gripper_delta=args.max_gripper_delta,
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
        outcome = service.backend.finish("server_shutdown")
        write_json_atomic(Path(args.output_dir).resolve() / "environment-outcome.json", outcome, allow_nan=False)


if __name__ == "__main__":
    main()
