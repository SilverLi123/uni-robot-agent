"""HTTP EnvironmentService host for the MuJoCo dual-arm Dobot X-Trainer simulator."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from uni_robot_agent.artifacts.run import write_json_atomic
from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.services.environment.contracts import EpisodeInfo
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.environment.snapshots import SnapshotStore
from uni_robot_agent.services.hosting import HttpServer, create_app, serve

from ..sim.scene import TASK_PRESETS
from ..sim.simulator import CameraPerturbationConfig
from .calibration import XTrainerCalibrationManifest
from .mujoco_adapter import DobotXTrainerMuJoCoAdapter


def build_mujoco_service(
    output_dir: Path | str,
    *,
    episode_id: str = "xtrainer-mujoco-1",
    instruction: str | None = None,
    robot_id: str = "xtrainer-mujoco-01",
    task_preset: str = "pick_place_red_cube",
    execute: bool = True,
    depth_enabled: bool = True,
    calibration_enabled: bool = True,
    control_frequency_hz: float = 25.0,
    max_episode_steps: int = 400,
    max_joint_delta_rad: float = 0.55,
    fault_on_step: int | None = None,
    scene_seed: int | None = None,
    randomize_xy_m: float = 0.0,
    camera_perturbation: CameraPerturbationConfig | None = None,
    calibration: XTrainerCalibrationManifest | Path | str | None = None,
    use_default_handeye_calibration: bool = True,
    init_pose: Literal["home", "reset"] = "home",
) -> EnvironmentService:
    if task_preset not in TASK_PRESETS:
        raise ValueError(f"Unknown task_preset {task_preset!r}; choose from {list(TASK_PRESETS)}")
    resolved_instruction = instruction or TASK_PRESETS[task_preset].default_instruction
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    adapter = DobotXTrainerMuJoCoAdapter(
        episode_id=episode_id,
        robot_id=robot_id,
        task_preset=task_preset,
        execute=execute,
        depth_enabled=depth_enabled,
        calibration_enabled=calibration_enabled,
        control_frequency_hz=control_frequency_hz,
        max_episode_steps=max_episode_steps,
        max_joint_delta_rad=max_joint_delta_rad,
        fault_on_step=fault_on_step,
        scene_seed=scene_seed,
        randomize_xy_m=randomize_xy_m,
        camera_perturbation=camera_perturbation,
        calibration=calibration,
        use_default_handeye_calibration=use_default_handeye_calibration,
        init_pose=init_pose,
    )
    try:
        info = EpisodeInfo(
            episode_id=episode_id,
            task=resolved_instruction,
            integration="dobot_xtrainer",
            environment=adapter.description,
            metadata={
                "instruction": resolved_instruction,
                "task_id": task_preset,
                "skill_namespace": "dobot_xtrainer",
            },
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
def running_mujoco_xtrainer_server(
    output_dir: Path | str,
    *,
    episode_id: str = "xtrainer-mujoco-1",
    instruction: str | None = None,
    robot_id: str = "xtrainer-mujoco-01",
    task_preset: str = "pick_place_red_cube",
    execute: bool = True,
    depth_enabled: bool = True,
    calibration_enabled: bool = True,
    control_frequency_hz: float = 25.0,
    max_episode_steps: int = 400,
    max_joint_delta_rad: float = 0.55,
    fault_on_step: int | None = None,
    scene_seed: int | None = None,
    randomize_xy_m: float = 0.0,
    camera_perturbation: CameraPerturbationConfig | None = None,
    calibration: XTrainerCalibrationManifest | Path | str | None = None,
    use_default_handeye_calibration: bool = True,
    init_pose: Literal["home", "reset"] = "home",
    host: str = "127.0.0.1",
    port: int = 0,
):
    root = Path(output_dir).resolve()
    service = build_mujoco_service(
        root,
        episode_id=episode_id,
        instruction=instruction,
        robot_id=robot_id,
        task_preset=task_preset,
        execute=execute,
        depth_enabled=depth_enabled,
        calibration_enabled=calibration_enabled,
        control_frequency_hz=control_frequency_hz,
        max_episode_steps=max_episode_steps,
        max_joint_delta_rad=max_joint_delta_rad,
        fault_on_step=fault_on_step,
        scene_seed=scene_seed,
        randomize_xy_m=randomize_xy_m,
        camera_perturbation=camera_perturbation,
        calibration=calibration,
        use_default_handeye_calibration=use_default_handeye_calibration,
        init_pose=init_pose,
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
    parser.add_argument("--run-id", default="xtrainer-mujoco-1")
    parser.add_argument("--robot-id", default="xtrainer-mujoco-01")
    parser.add_argument("--task-preset", choices=sorted(TASK_PRESETS), default="pick_place_red_cube")
    parser.add_argument("--instruction", default=None)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for Linux/WSL2 remote server)")
    parser.add_argument("--port", type=int, default=18761)
    parser.add_argument("--readonly", action="store_true", help="Expose observations only and refuse physical motion")
    parser.add_argument("--no-depth", action="store_true", help="Disable metric depth frames")
    parser.add_argument("--no-calibration", action="store_true", help="Disable camera intrinsics/extrinsics")
    parser.add_argument("--control-hz", type=float, default=25.0)
    parser.add_argument("--max-episode-steps", type=int, default=400)
    parser.add_argument("--max-joint-delta", type=float, default=0.55)
    parser.add_argument("--fault-on-step", type=int, default=None, help="Inject one recoverable partial fault on step N")
    parser.add_argument("--scene-seed", type=int, default=None, help="Deterministic seed for tabletop object randomization")
    parser.add_argument(
        "--randomize-xy-m",
        type=float,
        default=0.0,
        help="Optional +/- XY jitter radius in metres for manipulable tabletop objects",
    )
    parser.add_argument(
        "--cal-pos-noise-m",
        type=float,
        default=0.0,
        help="Per-episode camera extrinsic position bias std in metres (calibration robustness test)",
    )
    parser.add_argument(
        "--cal-rot-noise-deg",
        type=float,
        default=0.0,
        help="Per-episode camera extrinsic rotation bias std in degrees (calibration robustness test)",
    )
    parser.add_argument(
        "--depth-noise-m",
        type=float,
        default=0.0,
        help="Per-frame Gaussian metric depth noise std in metres",
    )
    parser.add_argument(
        "--depth-bias-m",
        type=float,
        default=0.0,
        help="Constant metric depth bias in metres",
    )
    parser.add_argument("--noise-seed", type=int, default=None, help="Deterministic seed for camera/depth perturbations")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Optional XTrainerCalibrationManifest JSON (defaults to local xtrainer_handeye_calibration.json if present)",
    )
    parser.add_argument(
        "--cad-nominal-cameras",
        action="store_true",
        help="Ignore local xtrainer_handeye_calibration.json and use CAD-nominal camera poses",
    )
    parser.add_argument(
        "--init-pose",
        choices=("home", "reset"),
        default="home",
        help="Initial arm posture: 'home' (hovering over EVA mat) or 'reset' (XTRAINER_RESET_POSE)",
    )
    parser.add_argument(
        "--real-driver-parity",
        action="store_true",
        help=(
            "Match X-Trainer-Pi05-Lerobot real driver constraints: calibrated RGB-only (--no-depth), "
            "33.0 Hz control frequency, and XTRAINER_RESET_POSE initial posture"
        ),
    )
    args = parser.parse_args()

    depth_enabled = False if args.real_driver_parity else (not args.no_depth)
    control_hz = 33.0 if args.real_driver_parity else args.control_hz
    init_pose = "reset" if args.real_driver_parity else args.init_pose

    perturbation = CameraPerturbationConfig(
        extrinsic_pos_std_m=args.cal_pos_noise_m,
        extrinsic_rot_std_deg=args.cal_rot_noise_deg,
        depth_noise_std_m=args.depth_noise_m,
        depth_bias_m=args.depth_bias_m,
        seed=args.noise_seed,
    )
    service = build_mujoco_service(
        args.output_dir,
        episode_id=args.run_id,
        instruction=args.instruction,
        robot_id=args.robot_id,
        task_preset=args.task_preset,
        execute=not args.readonly,
        depth_enabled=depth_enabled,
        calibration_enabled=not args.no_calibration,
        control_frequency_hz=control_hz,
        max_episode_steps=args.max_episode_steps,
        max_joint_delta_rad=args.max_joint_delta,
        fault_on_step=args.fault_on_step,
        scene_seed=args.scene_seed,
        randomize_xy_m=args.randomize_xy_m,
        camera_perturbation=perturbation,
        calibration=args.calibration,
        use_default_handeye_calibration=not args.cad_nominal_cameras,
        init_pose=init_pose,
    )
    app = create_app(build_router(service), on_close=service.close)
    try:
        serve(app, host=args.host, port=args.port)
    finally:
        outcome = service.backend.finish("server_shutdown")
        write_json_atomic(Path(args.output_dir).resolve() / "environment-outcome.json", outcome, allow_nan=False)


if __name__ == "__main__":
    main()
