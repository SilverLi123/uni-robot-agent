"""MuJoCo EnvironmentBackend adapter for dual-arm Dobot X-Trainer simulation."""
from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from uni_robot_agent.services.environment.contracts import (
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    GoalRegionReply,
    GoalRegionRequest,
    JointCommand,
    JointTarget,
    NativeCommand,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation

from .calibration import XTrainerCalibrationManifest
from ..sim.kinematics import ARMS, JOINTS_PER_ARM, orientation_distance_rad
from ..sim.scene import GRIPPER_MAX_OPENING_M, NOMINAL_TCP_OFFSET_M, XTRAINER_ARM_JOINT_LIMITS
from ..sim.simulator import CAMERA_NAMES, CameraPerturbationConfig, DobotXTrainerMuJoCoSimulator

_LOGGER = logging.getLogger(__name__)
_ARM_LIMITS = {arm: np.asarray(XTRAINER_ARM_JOINT_LIMITS[arm], dtype=np.float64) for arm in ARMS}
_UNLIMITED_PROTOCOL_STEPS = 1_000_000


def _grasp_site_description(arm: str) -> str:
    home_quat = "[0, 1, 0, 0]" if arm == "left" else "[0, 0, 1, 0]"
    return (
        f"Registered center between inner finger pads of the {arm} parallel-jaw gripper "
        f"(nominal {NOMINAL_TCP_OFFSET_M:.3f} m along Link6 +Z). "
        f"Local +Z points forward toward fingertips (world [0, 0, -1] / quat_wxyz={home_quat} is home top-down "
        "with the wrist camera facing inward), "
        "fingers close along +/-X, +Y completes right-handed frame. Positions in metres, quaternions wxyz, "
        "metric openings in [0.0, 0.095] m (normalized [0, 1])."
    )


def _opening_model() -> dict[str, Any]:
    return {
        "kind": "affine_pad_gap_v1",
        "min_opening_m": 0.0,
        "max_opening_m": GRIPPER_MAX_OPENING_M,
        "closed_command": 0.0,
        "command_offset_m": 0.0,
        "command_scale_m": GRIPPER_MAX_OPENING_M,
    }


class DobotXTrainerMuJoCoAdapter:
    """Standard EpisodeInfo (protocol 4) EnvironmentBackend backed by MuJoCo physics."""

    def __init__(
        self,
        *,
        episode_id: str = "xtrainer-mujoco-1",
        robot_id: str = "xtrainer-mujoco-01",
        task_preset: str = "pick_place_red_cube",
        execute: bool = True,
        depth_enabled: bool = False,
        calibration_enabled: bool = True,
        control_frequency_hz: float = 33.0,
        max_episode_steps: int = 0,
        max_joint_delta_rad: float = 0.55,
        fault_on_step: int | None = None,
        scene_seed: int | None = None,
        randomize_xy_m: float = 0.0,
        camera_perturbation: CameraPerturbationConfig | None = None,
        calibration: XTrainerCalibrationManifest | Path | str | None = None,
        use_default_handeye_calibration: bool = True,
        init_pose: Literal["home", "reset"] = "reset",
    ) -> None:
        if depth_enabled and not calibration_enabled:
            raise ValueError("Disabling camera calibration requires depth_enabled=False")
        self.episode_id = episode_id
        self.robot_id = robot_id
        self.task_preset = task_preset
        self.execute = bool(execute)
        self.depth_enabled = bool(depth_enabled)
        self.calibration_enabled = bool(calibration_enabled)
        self.control_frequency_hz = float(control_frequency_hz)
        self.max_episode_steps = int(max_episode_steps)
        self.max_joint_delta_rad = float(max_joint_delta_rad)
        self.fault_on_step = fault_on_step
        self.scene_seed = scene_seed
        self.randomize_xy_m = float(randomize_xy_m)
        self.camera_perturbation = camera_perturbation or CameraPerturbationConfig()
        self.init_pose = init_pose
        self._fault_triggered = False

        self._lock = threading.RLock()
        self._steps = 0
        self._finished = False
        self._closed = False
        self._outcome: dict[str, Any] | None = None
        self._stop_reason: str | None = None
        self._finish_request: dict[str, Any] | None = None
        self._last_capture_at = 0.0

        self.sim = DobotXTrainerMuJoCoSimulator(
            task_preset=task_preset,
            control_frequency_hz=self.control_frequency_hz,
            scene_seed=self.scene_seed,
            randomize_xy_m=self.randomize_xy_m,
            camera_perturbation=self.camera_perturbation,
            calibration=calibration,
            use_default_handeye_calibration=use_default_handeye_calibration,
            init_pose=self.init_pose,
        )
        self.description = self._build_description()

    def _build_description(self) -> EnvironmentDescription:
        return EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=arm,
                    control_frame=f"{arm}_grasp_site",
                    grasp_site_description=_grasp_site_description(arm),
                    rotation_radius_m=NOMINAL_TCP_OFFSET_M,
                    joint_names=list(JOINTS_PER_ARM),
                    joint_tracking_tolerance_rad=0.35,
                    control=ArmControlCapabilities(
                        commands=["joints", "pose"],
                        pose_solver="dls",
                        rotation="full",
                        rotation_reference="measured",
                        gripper="continuous",
                        joint_preview=True,
                    ),
                )
                for arm in ARMS
            ],
            cameras=[
                CameraDescription(
                    name=name,
                    role="scene" if name == "top" else "wrist",
                    has_depth=self.depth_enabled,
                    has_calibration=self.calibration_enabled,
                )
                for name in CAMERA_NAMES
            ],
            control_frequency_hz=self.control_frequency_hz,
            max_episode_steps=self.max_episode_steps if self._has_step_limit else _UNLIMITED_PROTOCOL_STEPS,
            action_binding="dobot_xtrainer_joint",
            metadata={
                "robot_id": self.robot_id,
                "execute": self.execute,
                "physical_hardware": False,
                "simulator": "mujoco",
                "task_preset": self.task_preset,
                "init_pose": self.init_pose,
                "calibration_station_id": (
                    self.sim.calibration_manifest.station_id
                    if self.sim.calibration_manifest is not None
                    else "xtrainer-cad-nominal"
                ),
                "calibration_source": (
                    self.sim.calibration_manifest.source
                    if self.sim.calibration_manifest is not None
                    else "cad_nominal"
                ),
                "calibration_physically_verified": bool(
                    self.sim.calibration_manifest is not None
                    and self.sim.calibration_manifest.physically_verified
                ),
                "goal_region_search": True,
                "scene_geometry": True,
                "workspace_bounds": [[-0.35, -0.45, -0.02], [0.35, 0.45, 0.65]],
                "wrist_j6_cable_limits_rad": {
                    arm: [float(XTRAINER_ARM_JOINT_LIMITS[arm][5][0]), float(XTRAINER_ARM_JOINT_LIMITS[arm][5][1])]
                    for arm in ARMS
                },
                "gripper_opening_models": {arm: _opening_model() for arm in ARMS},
            },
        )

    @property
    def _has_step_limit(self) -> bool:
        return self.max_episode_steps > 0

    @property
    def ended(self) -> bool:
        return self._finished or (self._has_step_limit and self._steps >= self.max_episode_steps)

    def _require_active(self) -> None:
        if self._closed or self.ended:
            raise RequestRejected("MuJoCo X-Trainer episode is not active")
        if not self.execute:
            raise RequestRejected("MuJoCo X-Trainer environment is observation-only (--readonly); motion refused")

    def read_state(self) -> EnvironmentState:
        with self._lock:
            snap = self.sim.read_state_snapshot()
            arms = {
                arm: ArmState(
                    control_pose=Pose(
                        position=snap["arms"][arm]["control_pose"]["position"],
                        quaternion=snap["arms"][arm]["control_pose"]["quaternion"],
                    ),
                    joints=snap["arms"][arm]["joints"],
                    gripper=snap["arms"][arm]["gripper"],
                    gripper_command=snap["arms"][arm]["gripper_command"],
                    metadata=dict(snap["arms"][arm]["metadata"]),
                )
                for arm in ARMS
            }
            return EnvironmentState(
                arms=arms,
                state_version=self._steps,
                native_steps=self._steps,
                ended=self.ended,
                metadata={
                    "execute": self.execute,
                    "physical_hardware": False,
                    "remaining_steps": (
                        max(0, self.max_episode_steps - self._steps) if self._has_step_limit else None
                    ),
                },
            )

    def _check_joint_vector(self, arm: str, joints: list[float], cur_joints: np.ndarray, *, check_delta: bool = True) -> np.ndarray:
        vals = np.asarray(joints, dtype=np.float64)
        if vals.shape != (6,) or not np.isfinite(vals).all():
            raise RequestRejected(f"Expected 6 finite joints for {arm}")
        limits = _ARM_LIMITS[arm]
        if vals[5] < limits[5, 0] - 1e-5 or vals[5] > limits[5, 1] + 1e-5:
            raise RequestRejected(
                f"{arm} wrist j6 target {vals[5]:.3f} rad exceeds cable-safe limit "
                f"[{limits[5, 0]:.2f}, {limits[5, 1]:.2f}] rad (+/-110 deg around reset)"
            )
        if np.any(vals < limits[:, 0] - 1e-5) or np.any(vals > limits[:, 1] + 1e-5):
            raise RequestRejected(f"{arm} joint target exceeds Nova 2 joint limits")
        if check_delta and np.max(np.abs(vals - cur_joints)) > self.max_joint_delta_rad + 1e-9:
            raise RequestRejected(f"{arm} joint jump exceeds {self.max_joint_delta_rad:.2f} rad per step")
        return vals

    def validate_commands(self, commands: list[Any], mode: str) -> None:
        with self._lock:
            self._require_active()
            state = self.read_state()
            prev = {arm: np.asarray(state.arms[arm].joints, dtype=np.float64) for arm in ARMS}
            for cmd in commands:
                if isinstance(cmd, NativeCommand):
                    raise RequestRejected("MuJoCo X-Trainer does not accept opaque native commands")
                if set(cmd.arms) != set(ARMS):
                    raise RequestRejected("Control step must specify both 'left' and 'right' arms")
                for arm, target in cmd.arms.items():
                    if isinstance(target, JointTarget):
                        vals = self._check_joint_vector(arm, target.joints, prev[arm], check_delta=True)
                        prev[arm] = vals
                    elif isinstance(target, ArmCommand) and mode == "eef":
                        cur_p = state.arms[arm].control_pose
                        disp = float(np.linalg.norm(np.asarray(target.pose.position) - np.asarray(cur_p.position)))
                        rot = orientation_distance_rad(np.asarray(target.pose.quaternion), np.asarray(cur_p.quaternion))
                        if disp > 0.08 + 1e-9 or rot > 0.55 + 1e-9:
                            raise RequestRejected("EEF step target exceeds per-step displacement/rotation cap")

    def solve_goal_region(self, request: GoalRegionRequest) -> GoalRegionReply:
        with self._lock:
            self._require_active()
            if request.expected_state_version != self._steps:
                raise RequestRejected("Goal-region observation is stale")
            if request.arm not in ARMS:
                raise RequestRejected(f"Unknown arm {request.arm!r}")
            res = self.sim.solve_goal_region(
                request.arm,
                list(request.goal.position),
                list(request.goal.quaternion),
                float(request.position_tolerance_m),
                float(request.orientation_tolerance_rad),
            )
            pose = Pose(**res["pose"]) if res["found"] else None
            return GoalRegionReply(
                found=bool(res["found"]),
                state_version=self._steps,
                pose=pose,
                diagnostics=res.get("diagnostics", {}),
            )

    def _maybe_inject_fault(self, cur_state: EnvironmentState, candidate_targets: dict[str, dict[str, Any]]) -> StepReceipt | None:
        if self.fault_on_step is None or self._fault_triggered:
            return None
        next_step = self._steps + 1
        if next_step != self.fault_on_step:
            return None
        self._fault_triggered = True
        # Perform a real small partial motion perturbation so state changes honestly before rejecting.
        disturbed = {}
        for arm in ARMS:
            cur_q = np.asarray(cur_state.arms[arm].joints, dtype=np.float64)
            tgt_q = np.asarray(candidate_targets[arm]["joints"], dtype=np.float64)
            partial_q = (cur_q + 0.35 * (tgt_q - cur_q)).tolist()
            disturbed[arm] = {"joints": partial_q, "gripper": float(cur_state.arms[arm].gripper_command)}
        self.sim.step_targets(disturbed)
        self._steps += 1
        return StepReceipt(
            accepted=False,
            state=self.read_state(),
            diagnostics={
                "reason": "trajectory_disturbed",
                "step": next_step,
                "message": "Simulated joint disturbance halted step partially; re-observe scene with capture_scene before replanning.",
            },
            execution_outcome="partial",
            stop_confirmed=True,
            requires_operator_recovery=False,
        )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        with self._lock:
            self._require_active()
            if set(command.arms) != set(ARMS):
                raise RequestRejected("PoseCommand must cover both 'left' and 'right' arms")

            cur_state = self.read_state()
            targets: dict[str, dict[str, Any]] = {}
            arm_diags: dict[str, Any] = {}

            for arm in ARMS:
                target = command.arms[arm]
                cur_q = np.asarray(cur_state.arms[arm].joints, dtype=np.float64)
                if isinstance(target, JointTarget):
                    try:
                        q_val = self._check_joint_vector(arm, target.joints, cur_q, check_delta=True)
                    except RequestRejected as exc:
                        return StepReceipt(
                            accepted=False,
                            state=cur_state,
                            diagnostics={"reason": "joint_limit_rejected", "arm": arm, "message": str(exc)},
                            execution_outcome="none",
                            stop_confirmed=True,
                        )
                    targets[arm] = {"joints": q_val.tolist(), "gripper": float(target.gripper)}
                    arm_diags[arm] = {"mode": "hold_joints"}
                else:
                    assert isinstance(target, ArmCommand)
                    ik = self.sim.solve_ik_pose(
                        arm,
                        list(target.pose.position),
                        list(target.pose.quaternion),
                        mode=command.solver,
                        max_joint_delta_rad=self.max_joint_delta_rad,
                    )
                    if not ik["accepted"]:
                        return StepReceipt(
                            accepted=False,
                            state=cur_state,
                            diagnostics={
                                "reason": ik["reason"],
                                "arm": arm,
                                "position_error_m": ik["position_error_m"],
                                "rotation_error_rad": ik["rotation_error_rad"],
                                "message": ik["message"],
                            },
                            execution_outcome="none",
                            stop_confirmed=True,
                        )
                    targets[arm] = {"joints": ik["joints"].tolist(), "gripper": float(target.gripper)}
                    arm_diags[arm] = {
                        "mode": ik["method"],
                        "ik_position_error_m": round(float(ik["position_error_m"]), 5),
                        "ik_rotation_error_rad": round(float(ik["rotation_error_rad"]), 5),
                    }

            ok_col, violations = self.sim.check_collision(targets["left"]["joints"], targets["right"]["joints"])
            if not ok_col:
                return StepReceipt(
                    accepted=False,
                    state=cur_state,
                    diagnostics={
                        "reason": "collision_rejected",
                        "violations": violations,
                        "message": f"Motion preflight collision detected: {', '.join(violations)}",
                    },
                    execution_outcome="none",
                    stop_confirmed=True,
                )

            fault_receipt = self._maybe_inject_fault(cur_state, targets)
            if fault_receipt is not None:
                return fault_receipt

            self.sim.step_targets(targets)
            self._steps += 1
            return StepReceipt(
                accepted=True,
                state=self.read_state(),
                diagnostics={"solver": command.solver, "arms": arm_diags},
            )

    def step_joints(self, command: JointCommand) -> StepReceipt:
        with self._lock:
            self._require_active()
            if set(command.arms) != set(ARMS):
                raise RequestRejected("JointCommand must cover both 'left' and 'right' arms")

            cur_state = self.read_state()
            targets: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                cur_q = np.asarray(cur_state.arms[arm].joints, dtype=np.float64)
                try:
                    q_val = self._check_joint_vector(arm, command.arms[arm].joints, cur_q, check_delta=True)
                except RequestRejected as exc:
                    return StepReceipt(
                        accepted=False,
                        state=cur_state,
                        diagnostics={"reason": "joint_limit_rejected", "arm": arm, "message": str(exc)},
                        execution_outcome="none",
                        stop_confirmed=True,
                    )
                targets[arm] = {"joints": q_val.tolist(), "gripper": float(command.arms[arm].gripper)}

            ok_col, violations = self.sim.check_collision(targets["left"]["joints"], targets["right"]["joints"])
            if not ok_col:
                return StepReceipt(
                    accepted=False,
                    state=cur_state,
                    diagnostics={
                        "reason": "collision_rejected",
                        "violations": violations,
                        "message": f"Joint target preflight collision: {', '.join(violations)}",
                    },
                    execution_outcome="none",
                    stop_confirmed=True,
                )

            fault_receipt = self._maybe_inject_fault(cur_state, targets)
            if fault_receipt is not None:
                return fault_receipt

            self.sim.step_targets(targets)
            self._steps += 1
            return StepReceipt(
                accepted=True,
                state=self.read_state(),
                diagnostics={"commanded_joints": {arm: targets[arm]["joints"] for arm in ARMS}},
            )

    def step_native(self, command: NativeCommand) -> StepReceipt:
        del command
        raise RequestRejected("MuJoCo Dobot X-Trainer does not accept opaque native actions")

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        with self._lock:
            rows = []
            for cmd in commands:
                if set(cmd.arms) != set(ARMS):
                    raise RequestRejected("Preview command must cover both arms")
                row = {}
                for arm in ARMS:
                    vals = np.asarray(cmd.arms[arm].joints, dtype=np.float64)
                    if vals.shape != (6,) or not np.isfinite(vals).all():
                        raise RequestRejected(f"Expected 6 finite joints for {arm}")
                    row[arm] = {"joints": vals.tolist(), "gripper": float(cmd.arms[arm].gripper)}
                rows.append(row)
            return self.sim.preview_joints(rows)

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        del high_resolution
        with self._lock:
            names = list(CAMERA_NAMES) if cameras is None else list(cameras)
            if not names or len(names) != len(set(names)) or not set(names) <= set(CAMERA_NAMES):
                raise RequestRejected(f"Select distinct cameras from {list(CAMERA_NAMES)}")
            rendered = self.sim.render_cameras(
                names,
                include_depth=self.depth_enabled,
                include_calibration=self.calibration_enabled,
            )
            frames = {
                name: CameraFrame(
                    rgb=item["rgb"],
                    depth_m=item["depth_m"],
                    intrinsic_K=item["intrinsic_K"],
                    T_world_from_optical=item["T_world_from_optical"],
                    calibration=item["calibration"],
                )
                for name, item in rendered.items()
            }
            now = max(time.time(), self._last_capture_at + 1e-6)
            self._last_capture_at = now
            state = self.read_state()
            truncated = self._has_step_limit and self._steps >= self.max_episode_steps and not self._finished
            return CapturedObservation(
                episode_id=self.episode_id,
                state_version=state.state_version,
                captured_at=now,
                state=state.model_dump(mode="json"),
                cameras=frames,
                terminated=bool(self._finished and not truncated),
                truncated=bool(truncated),
            ).freeze()

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._outcome is None:
                self._finished = True
                self._stop_reason = reason
                self._finish_request = {"reason": reason, "status": status}
                eval_result = self.sim.evaluate_task()
                self._outcome = {
                    **eval_result,
                    "complete": True,
                    "completion_claim": status,
                    "reason": reason,
                    "finish_request": self._finish_request,
                    "steps": self._steps,
                    "step_limit": self.max_episode_steps if self._has_step_limit else None,
                    "stop_reason": reason,
                    "simulator": "mujoco",
                }
            return dict(self._outcome)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.sim.close()
