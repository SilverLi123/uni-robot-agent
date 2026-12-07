"""Dual-arm mock EnvironmentBackend reusing ARX ONE's FakeArmDriver and BodyServer."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from uni_robot_agent.integrations.arx_one.body.core.client import ControlSession, InProcessClient
from uni_robot_agent.integrations.arx_one.body.core.server import BodyServer
from uni_robot_agent.integrations.arx_one.body.drivers.fake.driver import FakeArmDriver
from uni_robot_agent.services.environment.contracts import (
    ActionCommand,
    ArmCommand,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    JointCommand,
    JointTarget,
    NativeCommand,
    PathCommand,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from uni_robot_agent.services.environment.snapshots import CapturedObservation
from uni_robot_agent.tools.gripper.pose import (
    orientation_waypoint,
    quaternion_distance,
    quaternion_to_rpy,
    rpy_to_quaternion,
)

from .renderer import render_camera_frame

ARM_NAMES = ("left", "right")
CAMERA_NAMES = ("top", "left_wrist", "right_wrist")
BODY_DEVICES = {"left": "left_arm", "right": "right_arm"}


@dataclass(frozen=True)
class MockRobotConfig:
    """Configuration for the simulated dual-arm mock environment."""

    robot_id: str = "mock-dual-arm"
    control_frequency_hz: float = 20.0
    max_episode_steps: int = 100
    motion_execution: Literal["wholepath", "stepwise"] = "wholepath"
    workspace_min: tuple[float, float, float] = (0.05, -0.60, 0.02)
    workspace_max: tuple[float, float, float] = (0.65, 0.60, 0.65)
    min_arm_separation_m: float = 0.06
    left_base_xyz: tuple[float, float, float] = (0.0, 0.25, 0.0)
    right_base_xyz: tuple[float, float, float] = (0.0, -0.25, 0.0)
    # 1-based move call indices that inject a recoverable tracking_interrupted failure.
    fault_on_move_calls: tuple[int, ...] = ()
    fault_partial_fraction: float = 0.45
    # 1-based move call indices that inject an unrecoverable operator-required failure.
    fault_operator_on_move_calls: tuple[int, ...] = ()


def _pseudo_joints(local_pos: np.ndarray, rpy: np.ndarray) -> list[float]:
    """Generate deterministic bounded 6-DOF joint angles from local pose."""
    raw = [
        math.atan2(float(local_pos[1]), max(0.05, float(local_pos[0]))),
        float(local_pos[0]) * 1.2,
        float(local_pos[2]) * 1.5,
        float(rpy[0]),
        float(rpy[1]),
        float(rpy[2]),
    ]
    return [float(np.clip(round(v, 5), -2.8, 2.8)) for v in raw]


class MockRobotAdapter:
    """Simulated dual-arm EnvironmentBackend + PathBackend backed by FakeArmDriver."""

    def __init__(self, *, episode_id: str, config: MockRobotConfig | None = None) -> None:
        self.episode_id = episode_id
        self.config = config or MockRobotConfig()
        self._lock = threading.RLock()
        self._base_offsets = {
            "left": np.asarray(self.config.left_base_xyz, dtype=np.float64),
            "right": np.asarray(self.config.right_base_xyz, dtype=np.float64),
        }

        self._driver = FakeArmDriver(body_id=self.config.robot_id, device_ids=tuple(BODY_DEVICES.values()))
        self._body_server = BodyServer(self._driver, lease_ttl_s=30.0)
        self._body_client = InProcessClient(self._body_server)
        self._control = ControlSession(self._body_client)
        self._control.start()
        self._control_id = self._control.acquire(list(BODY_DEVICES.values()))

        self._steps = 0
        self._move_calls = 0
        self._faults_triggered = 0
        self._rejections_count = 0
        self._ended = False
        self._closed = False
        self._operator_blocked = False
        self._last_fault_banner: str | None = None
        self._outcome: dict[str, Any] | None = None
        self._last_captured_at = 0.0
        self._gripper_commands = {"left": 1.0, "right": 1.0}

        try:
            self._initialize_driver_pose()
            self.description = self._build_description()
        except BaseException:
            self.close()
            raise

    def _initialize_driver_pose(self) -> None:
        """Set initial deterministic world grasp poses for left and right arms."""
        initial_world = {
            "left": np.array([0.30, 0.25, 0.20], dtype=np.float64),
            "right": np.array([0.30, -0.25, 0.20], dtype=np.float64),
        }
        targets = {}
        for arm_name, world_xyz in initial_world.items():
            device_id = BODY_DEVICES[arm_name]
            local_xyz = world_xyz - self._base_offsets[arm_name]
            rpy = np.zeros(3, dtype=np.float64)
            targets[device_id] = {
                "target_position_m": local_xyz.tolist(),
                "target_rpy_rad": rpy.tolist(),
                "target_frame": f"{device_id}/base",
                "values": _pseudo_joints(local_xyz, rpy),
                "kind": "absolute",
                "gripper_opening": 1.0,
            }
        op = self._body_client.invoke(
            list(BODY_DEVICES.values()),
            "move_eef_group",
            {"targets": targets},
            control_id=self._control_id,
        )
        res = self._body_client.wait_operation(op["operation_id"], timeout_s=5.0)
        if res.get("state") != "succeeded":
            raise RuntimeError(f"Failed to initialize FakeArmDriver: {res}")

    def _build_description(self) -> EnvironmentDescription:
        arms = [
            ArmDescription(
                name=arm_name,
                control_frame=f"{arm_name}_grasp_site",
                grasp_site_description=(
                    f"Simulated {arm_name} arm grasp site in world metres / wxyz; "
                    f"base mounted at {self._base_offsets[arm_name].tolist()}."
                ),
                rotation_radius_m=0.08,
                joint_names=[f"{arm_name}_j{idx}" for idx in range(1, 7)],
                joint_tracking_tolerance_rad=0.02,
            )
            for arm_name in ARM_NAMES
        ]
        cameras = [
            CameraDescription(name="top", role="scene", has_depth=False, has_calibration=True),
            CameraDescription(name="left_wrist", role="wrist", has_depth=False, has_calibration=True),
            CameraDescription(name="right_wrist", role="wrist", has_depth=False, has_calibration=True),
        ]
        metadata = {
            "robot_id": self.config.robot_id,
            "data_origin": "fake",
            "physical_hardware": False,
            "motion_execution": self.config.motion_execution,
            "finish_statuses": ["success", "failure", "give_up"],
            "normalized_opening_tolerance": 0.05,
            "workspace_limits_m": {
                "min": list(self.config.workspace_min),
                "max": list(self.config.workspace_max),
                "min_arm_separation_m": self.config.min_arm_separation_m,
            },
        }
        return EnvironmentDescription(
            arms=arms,
            cameras=cameras,
            control_frequency_hz=self.config.control_frequency_hz,
            max_episode_steps=self.config.max_episode_steps,
            observation_interval_steps=self.config.max_episode_steps + 1,
            metadata=metadata,
        )

    def read_state(self) -> EnvironmentState:
        with self._lock:
            readings = self._body_client.read_state(list(BODY_DEVICES.values()))["devices"]
            arms: dict[str, ArmState] = {}
            for arm_name in ARM_NAMES:
                device_id = BODY_DEVICES[arm_name]
                reading = readings[device_id]
                signals = reading["signals"]
                local_pos = np.asarray(signals["eef_position_m"], dtype=np.float64)
                world_pos = local_pos + self._base_offsets[arm_name]
                rpy = [float(v) for v in signals["eef_rpy_rad"]]
                quat = tuple(float(v) for v in rpy_to_quaternion(rpy))
                gripper = float(signals["gripper_opening"][0])
                arms[arm_name] = ArmState(
                    control_pose=Pose(
                        position=(float(world_pos[0]), float(world_pos[1]), float(world_pos[2])),
                        quaternion=quat,
                    ),
                    joints=[float(v) for v in signals["joint_position_rad"]],
                    gripper=gripper,
                    gripper_command=self._gripper_commands[arm_name],
                    metadata={
                        "control_pose_rpy": [round(float(v), 5) for v in (*world_pos.tolist(), *rpy)],
                        "gripper_opening_measured": True,
                        "moving": bool(reading.get("moving", False)),
                        "data_origin": "fake",
                    },
                )
            return EnvironmentState(
                arms=arms,
                state_version=self._steps,
                native_steps=self._steps,
                ended=self._ended,
                metadata={
                    "physical_hardware": False,
                    "data_origin": "fake",
                    "robot_id": self.config.robot_id,
                },
            )

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        if not commands:
            raise RequestRejected("Empty command sequence")
        state = self.read_state()
        for command in commands:
            if not isinstance(command, (PoseCommand, PathCommand)):
                raise RequestRejected(f"mock_robot accepts pose or path commands, got {type(command).__name__}")
            self._preflight_arms(command.arms, state)

    def _preflight_arms(
        self,
        arms: dict[str, ArmCommand | JointTarget],
        state: EnvironmentState,
    ) -> dict[str, np.ndarray]:
        if set(arms) != set(ARM_NAMES):
            self._rejections_count += 1
            raise RequestRejected(f"Commands must name every arm: {list(ARM_NAMES)}")

        lo = np.asarray(self.config.workspace_min, dtype=np.float64)
        hi = np.asarray(self.config.workspace_max, dtype=np.float64)
        resolved_positions: dict[str, np.ndarray] = {}
        for name, target in arms.items():
            if isinstance(target, JointTarget):
                if len(target.joints) != 6 or any(not math.isfinite(q) or abs(q) > math.pi for q in target.joints):
                    self._rejections_count += 1
                    raise RequestRejected(f"Joint target for arm '{name}' is outside [-pi, pi]")
                resolved_positions[name] = np.asarray(state.arms[name].control_pose.position, dtype=np.float64)
                continue

            pos = np.asarray(target.pose.position, dtype=np.float64)
            if not np.isfinite(pos).all() or np.any(pos < lo - 1e-9) or np.any(pos > hi + 1e-9):
                self._rejections_count += 1
                raise RequestRejected(
                    f"Target pose for arm '{name}' {pos.round(4).tolist()} is outside workspace bounds "
                    f"min={lo.tolist()}, max={hi.tolist()}"
                )
            resolved_positions[name] = pos

        sep = float(np.linalg.norm(resolved_positions["left"] - resolved_positions["right"]))
        if sep < self.config.min_arm_separation_m - 1e-9:
            self._rejections_count += 1
            raise RequestRejected(
                f"Target poses violate minimum inter-arm separation ({sep:.3f}m < {self.config.min_arm_separation_m:.3f}m)"
            )
        return resolved_positions

    def _apply_to_body(self, arm_targets: dict[str, ArmCommand | JointTarget]) -> None:
        body_targets: dict[str, dict[str, Any]] = {}
        for name, target in arm_targets.items():
            device_id = BODY_DEVICES[name]
            if isinstance(target, JointTarget):
                body_targets[device_id] = {
                    "hold_joints": [float(q) for q in target.joints],
                    "gripper_opening": float(target.gripper),
                    "duration_s": 0.005,
                }
            else:
                world_pos = np.asarray(target.pose.position, dtype=np.float64)
                local_pos = world_pos - self._base_offsets[name]
                rpy = quaternion_to_rpy(target.pose.quaternion)
                body_targets[device_id] = {
                    "target_position_m": local_pos.tolist(),
                    "target_rpy_rad": rpy.tolist(),
                    "target_frame": f"{device_id}/base",
                    "values": _pseudo_joints(local_pos, rpy),
                    "kind": "absolute",
                    "gripper_opening": float(target.gripper),
                    "duration_s": 0.005,
                }

        op = self._body_client.invoke(
            list(BODY_DEVICES.values()),
            "move_eef_group",
            {"targets": body_targets},
            control_id=self._control_id,
        )
        res = self._body_client.wait_operation(op["operation_id"], timeout_s=5.0)
        if res.get("state") != "succeeded":
            raise RuntimeError(f"FakeArmDriver execution failed: {res}")

    @staticmethod
    def _interpolated_targets(
        before: EnvironmentState,
        arms: dict[str, ArmCommand | JointTarget],
        fraction: float,
    ) -> dict[str, ArmCommand | JointTarget]:
        interpolated: dict[str, ArmCommand | JointTarget] = {}
        for name, target in arms.items():
            if isinstance(target, JointTarget):
                interpolated[name] = target
                continue
            cur = before.arms[name]
            p0 = np.asarray(cur.control_pose.position, dtype=np.float64)
            p1 = np.asarray(target.pose.position, dtype=np.float64)
            pos = p0 + fraction * (p1 - p0)
            q0 = np.asarray(cur.control_pose.quaternion, dtype=np.float64)
            q1 = np.asarray(target.pose.quaternion, dtype=np.float64)
            angle = quaternion_distance(q0, q1)
            q_mid = orientation_waypoint(q0, q1, max_angle=fraction * angle) if angle > 1e-8 else q1
            g_mid = float(cur.gripper + fraction * (target.gripper - cur.gripper))
            interpolated[name] = ArmCommand(
                pose=Pose(
                    position=(float(pos[0]), float(pos[1]), float(pos[2])),
                    quaternion=(float(q_mid[0]), float(q_mid[1]), float(q_mid[2]), float(q_mid[3])),
                ),
                gripper=min(1.0, max(0.0, g_mid)),
            )
        return interpolated

    def _moving_arms(self, before: EnvironmentState, arms: dict[str, ArmCommand | JointTarget]) -> list[str]:
        moving: list[str] = []
        for name, target in arms.items():
            if isinstance(target, JointTarget):
                continue
            cur = before.arms[name].control_pose
            dp = math.dist(cur.position, target.pose.position)
            dq = quaternion_distance(cur.quaternion, target.pose.quaternion)
            if dp > 1e-6 or dq > 1e-6:
                moving.append(name)
        return moving

    def _operator_refusal(self, state: EnvironmentState) -> StepReceipt:
        return StepReceipt(
            accepted=False,
            state=state,
            execution_outcome="none",
            stop_confirmed=False,
            requires_operator_recovery=True,
            diagnostics={
                "reason": "operator_recovery_required",
                "message": "Movement stays blocked until an operator resets the mock controller.",
            },
        )

    def _execute_motion(
        self,
        arms: dict[str, ArmCommand | JointTarget],
        *,
        execution_mode: Literal["wholepath", "stepwise"],
        max_travel_m: float | None = None,
    ) -> StepReceipt:
        with self._lock:
            if self._ended or self._steps >= self.config.max_episode_steps:
                raise RequestRejected("The episode has ended or reached its step limit")
            before = self.read_state()
            if self._operator_blocked:
                return self._operator_refusal(before)

            self._preflight_arms(arms, before)
            moving = self._moving_arms(before, arms)
            if moving:
                self._move_calls += 1

            # Fault injection: unrecoverable operator recovery required.
            if moving and self._move_calls in self.config.fault_operator_on_move_calls:
                partial = self._interpolated_targets(before, arms, self.config.fault_partial_fraction)
                self._apply_to_body(partial)
                self._steps += 1
                self._faults_triggered += 1
                self._operator_blocked = True
                self._last_fault_banner = "OPERATOR RECOVERY REQUIRED"
                after = self.read_state()
                for name, arm_state in after.arms.items():
                    self._gripper_commands[name] = arm_state.gripper
                    arm_state.gripper_command = arm_state.gripper
                return StepReceipt(
                    accepted=False,
                    state=after,
                    execution_outcome="partial",
                    stop_confirmed=False,
                    requires_operator_recovery=True,
                    diagnostics={
                        "reason": "operator_recovery_required",
                        "arm": moving[0],
                        "message": "Simulated controller fault; operator recovery required.",
                    },
                )

            # Fault injection: recoverable tracking interruption after partial motion.
            if moving and self._move_calls in self.config.fault_on_move_calls:
                partial = self._interpolated_targets(before, arms, self.config.fault_partial_fraction)
                self._apply_to_body(partial)
                self._steps += 1
                self._faults_triggered += 1
                self._last_fault_banner = "TRACKING INTERRUPTED - REPLAN REQUIRED"
                after = self.read_state()
                for name, arm_state in after.arms.items():
                    self._gripper_commands[name] = arm_state.gripper
                    arm_state.gripper_command = arm_state.gripper
                return StepReceipt(
                    accepted=False,
                    state=after,
                    execution_outcome="partial",
                    stop_confirmed=True,
                    requires_operator_recovery=False,
                    diagnostics={
                        "reason": "tracking_interrupted",
                        "arm": moving[0],
                        "partial_fraction": self.config.fault_partial_fraction,
                        "message": (
                            f"Simulated tracking interruption on arm '{moving[0]}' after partial motion; "
                            "actuators confirmed stationary. Capture a fresh scene and replan."
                        ),
                    },
                )

            # Path budget clamping for wholepath execution.
            if max_travel_m is not None and moving:
                distances = [
                    math.dist(before.arms[name].control_pose.position, arms[name].pose.position)
                    for name in moving
                    if isinstance(arms[name], ArmCommand)
                ]
                longest = max(distances, default=0.0)
                if longest > max_travel_m + 1e-9:
                    fraction = max_travel_m / longest
                    prefix_targets = self._interpolated_targets(before, arms, fraction)
                    self._apply_to_body(prefix_targets)
                    for name, target in prefix_targets.items():
                        self._gripper_commands[name] = float(target.gripper)
                    self._steps += 1
                    self._last_fault_banner = None
                    return StepReceipt(
                        accepted=True,
                        state=self.read_state(),
                        execution_outcome="partial",
                        stop_confirmed=True,
                        diagnostics={
                            "reason": "reachable_prefix",
                            "execution": "wholepath",
                            "hold_reports": {},
                            "message": "Executed verified reachable prefix within max_segments * segment_m.",
                        },
                    )

            self._apply_to_body(arms)
            for name, target in arms.items():
                self._gripper_commands[name] = float(target.gripper)
            self._steps += 1
            self._last_fault_banner = None
            return StepReceipt(
                accepted=True,
                state=self.read_state(),
                stop_confirmed=True,
                diagnostics={
                    "reason": "completed",
                    "execution": execution_mode,
                    "hold_reports": {},
                },
            )

    def step_path(self, command: PathCommand) -> StepReceipt:
        if self.description.metadata["motion_execution"] != "wholepath":
            raise RequestRejected("This environment is configured for stepwise motion")
        return self._execute_motion(
            command.arms,
            execution_mode="wholepath",
            max_travel_m=float(command.max_segments) * float(command.segment_m),
        )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if command.solver != "native":
            raise RequestRejected("mock_robot uses the native pose backend")
        return self._execute_motion(command.arms, execution_mode="stepwise")

    def step_joints(self, command: JointCommand) -> StepReceipt:
        raise RequestRejected("Direct control uses pose or path commands")

    def step_native(self, command: NativeCommand) -> StepReceipt:
        raise RequestRejected("mock_robot does not expose native vector stepping")

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        raise RequestRejected("Direct control has no joint preview")

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        del high_resolution
        with self._lock:
            names = list(CAMERA_NAMES) if cameras is None else list(cameras)
            if not names or not set(names) <= set(CAMERA_NAMES):
                raise RequestRejected(f"Unknown camera; available: {list(CAMERA_NAMES)}")
            state = self.read_state()
            frames = {
                name: render_camera_frame(
                    name,
                    state,
                    workspace_min=self.config.workspace_min,
                    workspace_max=self.config.workspace_max,
                    left_base_xyz=self.config.left_base_xyz,
                    right_base_xyz=self.config.right_base_xyz,
                    fault_banner=self._last_fault_banner,
                )
                for name in names
            }
            # Guarantee unique snapshot timestamps even on fast consecutive captures.
            captured_at = max(time.time(), self._last_captured_at + 1e-6)
            self._last_captured_at = captured_at
            return CapturedObservation(
                episode_id=self.episode_id,
                state_version=self._steps,
                captured_at=captured_at,
                state=state.model_dump(mode="json"),
                cameras=frames,
                terminated=self._ended,
            )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._outcome is None:
                self._ended = True
                final_state = self.read_state().model_dump(mode="json")
                quiesce_result = None
                if not self._closed:
                    try:
                        quiesce_result = self._body_client.call(
                            "quiesce_control", {"control_id": self._control_id}
                        )
                    except Exception:
                        quiesce_result = {"status": "quiesce_skipped"}
                self._outcome = {
                    "task_success": None,
                    "completion_claim": status,
                    "reason": reason,
                    "physical_hardware": False,
                    "data_origin": "fake",
                    "robot_id": self.config.robot_id,
                    "native_steps": self._steps,
                    "move_calls": self._move_calls,
                    "faults_triggered": self._faults_triggered,
                    "rejections_count": self._rejections_count,
                    "stop": {
                        "status": "confirmed_idle",
                        "physical_stop_guaranteed": False,
                        "data_origin": "fake",
                        "quiesce": quiesce_result,
                    },
                    "final_state": final_state,
                }
            return dict(self._outcome)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for resource in (self._control, self._body_server, self._driver):
                try:
                    resource.close()
                except Exception:
                    pass
