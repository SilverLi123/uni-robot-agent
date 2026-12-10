"""DeviceBackend adapter for dual-arm Dobot X-Trainer hardware or fake hardware."""
from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

import numpy as np

from uni_robot_agent.services.environment.contracts import CameraDescription, RequestRejected
from uni_robot_agent.services.environment.device_contracts import (
    CoordinatedDeviceStep,
    DeviceDescription,
    DeviceEnvironmentDescription,
    DeviceState,
)
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation

from .hardware import DEFAULT_CONTROL_HZ

_LOGGER = logging.getLogger(__name__)
ARM_JOINTS = [f"j{i}" for i in range(1, 7)]
CAMERA_NAMES = ("top", "left_wrist", "right_wrist")


@dataclass(frozen=True)
class XTrainerSafetyConfig:
    """Conservative joint and gripper safety bounds enforced before any command is sent."""

    max_joint_delta_rad: float = 0.15
    max_gripper_delta: float = 0.5
    joint_position_limit_rad: tuple[float, float] = (-2.0 * math.pi, 2.0 * math.pi)
    gripper_limit: tuple[float, float] = (0.0, 1.0)
    gripper_update_threshold: float = 0.0


class DobotXTrainerAdapter:
    """Execute validated 14-DOF CoordinatedDeviceStep commands on Dobot X-Trainer."""

    def __init__(
        self,
        *,
        left_arm: Any,
        right_arm: Any,
        left_gripper: Any,
        right_gripper: Any,
        cameras: dict[str, Any],
        episode_id: str,
        robot_id: str,
        execute: bool = False,
        physical_hardware: bool = True,
        control_frequency_hz: float = DEFAULT_CONTROL_HZ,
        max_episode_steps: int = 0,
        safety: XTrainerSafetyConfig | None = None,
        pace: bool = True,
    ) -> None:
        self.left_arm = left_arm
        self.right_arm = right_arm
        self.left_gripper = left_gripper
        self.right_gripper = right_gripper
        self.cameras = dict(cameras)
        self.episode_id = episode_id
        self.robot_id = robot_id
        self.execute = bool(execute)
        self.physical_hardware = bool(physical_hardware)
        self.control_frequency_hz = float(control_frequency_hz)
        self.max_episode_steps = int(max_episode_steps)
        self.safety = safety or XTrainerSafetyConfig()
        self.pace = bool(pace)

        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="xtrainer-device")
        self._enabled_arms: list[Any] = []
        self._arms_ever_enabled = False
        self._arms_disabled_cleanly = False
        self._steps = 0
        self._finished = False
        self._closed = False
        self._outcome: dict[str, Any] | None = None
        self._last_captured_at = 0.0
        self._measured: dict[str, dict[str, Any]] = {}
        self._frames: dict[str, CameraFrame] = {}
        self._measured_at = 0.0

        try:
            self._connect_all()
            if self.execute:
                self._enable_arms()
            self._refresh_cache()
            self.description = self._build_description()
        except BaseException:
            self.close()
            raise

    def _connect_all(self) -> None:
        for resource in (self.left_arm, self.right_arm, self.left_gripper, self.right_gripper, *self.cameras.values()):
            connect = getattr(resource, "connect", None)
            if callable(connect):
                connect()

    def _enable_arms(self) -> None:
        enabled: list[Any] = []
        try:
            for arm in (self.left_arm, self.right_arm):
                arm.enable()
                enabled.append(arm)
        except BaseException:
            for arm in reversed(enabled):
                self._safe_disable(arm)
            raise
        self._enabled_arms = enabled
        self._arms_ever_enabled = True
        self._arms_disabled_cleanly = False

    def _disable_arms(self) -> bool:
        enabled, self._enabled_arms = self._enabled_arms, []
        if not enabled:
            return True if not self._arms_ever_enabled else self._arms_disabled_cleanly
        all_ok = True
        for arm in reversed(enabled):
            if not self._safe_disable(arm):
                all_ok = False
        self._arms_disabled_cleanly = all_ok
        return all_ok

    @staticmethod
    def _safe_disable(arm: Any) -> bool:
        disable = getattr(arm, "disable", None)
        if not callable(disable):
            return True
        try:
            disable()
            return True
        except Exception:
            _LOGGER.exception("Failed to disable Dobot X-Trainer arm %r", arm)
            return False

    def _build_description(self) -> DeviceEnvironmentDescription:
        j_lo, j_hi = self.safety.joint_position_limit_rad
        g_lo, g_hi = self.safety.gripper_limit
        devices = [
            DeviceDescription(
                name="left_arm",
                kind="arm",
                joint_names=list(ARM_JOINTS),
                joint_units={j: "rad" for j in ARM_JOINTS},
                joint_limits=[(j_lo, j_hi) for _ in ARM_JOINTS],
                capabilities=["coordinated_step"],
            ),
            DeviceDescription(
                name="left_gripper",
                kind="hand",
                joint_names=["opening"],
                joint_limits=[(g_lo, g_hi)],
                capabilities=["coordinated_step"],
                metadata={"unit": "normalized", "range": [g_lo, g_hi]},
            ),
            DeviceDescription(
                name="right_arm",
                kind="arm",
                joint_names=list(ARM_JOINTS),
                joint_units={j: "rad" for j in ARM_JOINTS},
                joint_limits=[(j_lo, j_hi) for _ in ARM_JOINTS],
                capabilities=["coordinated_step"],
            ),
            DeviceDescription(
                name="right_gripper",
                kind="hand",
                joint_names=["opening"],
                joint_limits=[(g_lo, g_hi)],
                capabilities=["coordinated_step"],
                metadata={"unit": "normalized", "range": [g_lo, g_hi]},
            ),
            DeviceDescription(
                name="robot",
                kind="assembly",
                capabilities=["coordinated_step"],
                metadata={"members": ["left_arm", "left_gripper", "right_arm", "right_gripper"]},
            ),
        ]
        cameras = [
            CameraDescription(
                name=name,
                role="scene" if name == "top" else "wrist",
                has_depth=False,
                has_calibration=False,
            )
            for name in CAMERA_NAMES
        ]
        return DeviceEnvironmentDescription(
            devices=devices,
            cameras=cameras,
            world_frame="world",
            metadata={
                "robot_id": self.robot_id,
                "execute": self.execute,
                "physical_hardware": self.physical_hardware,
                "control_frequency_hz": self.control_frequency_hz,
                "max_episode_steps": self.max_episode_steps if self._has_step_limit else None,
                "action_binding": "dobot_xtrainer_joint",
            },
        )

    def _read_telemetry(self) -> dict[str, dict[str, Any]]:
        left_q = np.asarray(self.left_arm.read_joints(), dtype=np.float64)
        right_q = np.asarray(self.right_arm.read_joints(), dtype=np.float64)
        left_g = float(self.left_gripper.read())
        right_g = float(self.right_gripper.read())
        if left_q.shape != (6,) or right_q.shape != (6,):
            raise ValueError("Expected 6-DOF joint feedback from each arm")
        if not (np.all(np.isfinite(left_q)) and np.all(np.isfinite(right_q)) and math.isfinite(left_g) and math.isfinite(right_g)):
            raise ValueError("Non-finite telemetry from Dobot X-Trainer")
        return {
            "left_arm": {"joint_positions": dict(zip(ARM_JOINTS, left_q.tolist(), strict=True))},
            "left_gripper": {"joint_positions": {"opening": left_g}},
            "right_arm": {"joint_positions": dict(zip(ARM_JOINTS, right_q.tolist(), strict=True))},
            "right_gripper": {"joint_positions": {"opening": right_g}},
        }

    def _refresh_cache(self, *, read_cameras: bool = True) -> None:
        self._measured = self._read_telemetry()
        self._measured_at = max(time.time(), self._last_captured_at + 1e-6)
        self._last_captured_at = self._measured_at
        if read_cameras:
            self._frames = {
                name: CameraFrame(rgb=np.asarray(self.cameras[name].read_rgb(), dtype=np.uint8))
                for name in CAMERA_NAMES
            }

    def synthetic_state_summary(self) -> dict[str, Any]:
        """Helper passed to SyntheticXTrainerCamera for informative test frames."""
        with self._lock:
            if not self._measured:
                return {"step": 0, "left_joints": [0.0] * 6, "right_joints": [0.0] * 6, "left_gripper": 1.0, "right_gripper": 1.0}
            return {
                "step": self._steps,
                "left_joints": [self._measured["left_arm"]["joint_positions"][j] for j in ARM_JOINTS],
                "right_joints": [self._measured["right_arm"]["joint_positions"][j] for j in ARM_JOINTS],
                "left_gripper": self._measured["left_gripper"]["joint_positions"]["opening"],
                "right_gripper": self._measured["right_gripper"]["joint_positions"]["opening"],
            }

    @property
    def _has_step_limit(self) -> bool:
        return self.max_episode_steps > 0

    def read_state(self) -> DeviceState:
        with self._lock:
            return DeviceState(
                devices=self._measured,
                state_version=self._steps,
                completed_commands=self._steps,
                measured_at=self._measured_at,
                ended=self._finished or (self._has_step_limit and self._steps >= self.max_episode_steps),
                metadata={"execute": self.execute, "physical_hardware": self.physical_hardware},
            )

    def validate_device(self, command: Any) -> None:
        with self._lock:
            if self._closed or self._finished or (self._has_step_limit and self._steps >= self.max_episode_steps):
                raise RequestRejected("Dobot X-Trainer episode has ended or reached its step limit")
            if not self.execute:
                raise RequestRejected("Dobot X-Trainer is observation-only (--execute not set); motion refused")
            if not isinstance(command, CoordinatedDeviceStep) or command.device != "robot" or command.poses:
                raise RequestRejected("Expected CoordinatedDeviceStep for 'robot' with joint targets only")
            expected = {"left_arm", "left_gripper", "right_arm", "right_gripper"}
            if set(command.joints) != expected:
                raise RequestRejected(f"Expected targets for {sorted(expected)}")

            j_lo, j_hi = self.safety.joint_position_limit_rad
            for arm_name in ("left_arm", "right_arm"):
                targets = command.joints[arm_name]
                if set(targets) != set(ARM_JOINTS):
                    raise RequestRejected(f"Supply all 6 joints for {arm_name}")
                current = self._measured[arm_name]["joint_positions"]
                for joint in ARM_JOINTS:
                    val = float(targets[joint])
                    if not math.isfinite(val) or not j_lo <= val <= j_hi:
                        raise RequestRejected(f"{arm_name}.{joint}={val} outside limits [{j_lo}, {j_hi}]")
                    if abs(val - float(current[joint])) > self.safety.max_joint_delta_rad + 1e-9:
                        raise RequestRejected(
                            f"{arm_name}.{joint} delta {abs(val - current[joint]):.4f} rad exceeds "
                            f"max_joint_delta_rad={self.safety.max_joint_delta_rad:.4f}"
                        )

            g_lo, g_hi = self.safety.gripper_limit
            for grip_name in ("left_gripper", "right_gripper"):
                targets = command.joints[grip_name]
                if set(targets) != {"opening"}:
                    raise RequestRejected(f"Supply 'opening' for {grip_name}")
                val = float(targets["opening"])
                cur = float(self._measured[grip_name]["joint_positions"]["opening"])
                if not math.isfinite(val) or not g_lo <= val <= g_hi:
                    raise RequestRejected(f"{grip_name}.opening={val} outside [{g_lo}, {g_hi}]")
                if abs(val - cur) > self.safety.max_gripper_delta + 1e-9:
                    raise RequestRejected(
                        f"{grip_name} delta {abs(val - cur):.4f} exceeds max_gripper_delta={self.safety.max_gripper_delta:.4f}"
                    )

    def preview_device(self, command: Any) -> dict[str, Any]:
        self.validate_device(command)
        return {"validated": True, "duration_s": 1.0 / self.control_frequency_hz, "command": command.model_dump(mode="json")}

    def execute_device(self, command: CoordinatedDeviceStep, *, cancellation) -> dict[str, Any]:
        with self._lock:
            self.validate_device(command)
            if cancellation.is_set():
                return {"execution_status": "rejected", "steps_executed": 0, "duration_s": 0.0, "stop_reason": "cancelled"}

            left_q = [float(command.joints["left_arm"][j]) for j in ARM_JOINTS]
            right_q = [float(command.joints["right_arm"][j]) for j in ARM_JOINTS]
            left_g = float(command.joints["left_gripper"]["opening"])
            right_g = float(command.joints["right_gripper"]["opening"])
            cur_lg = float(self._measured["left_gripper"]["joint_positions"]["opening"])
            cur_rg = float(self._measured["right_gripper"]["joint_positions"]["opening"])

            started = time.perf_counter()
            ops = [
                self._pool.submit(self.left_arm.move_joints, left_q),
                self._pool.submit(self.right_arm.move_joints, right_q),
            ]
            if abs(left_g - cur_lg) >= self.safety.gripper_update_threshold:
                ops.append(self._pool.submit(self.left_gripper.write, left_g))
            if abs(right_g - cur_rg) >= self.safety.gripper_update_threshold:
                ops.append(self._pool.submit(self.right_gripper.write, right_g))
            wait(ops)
            for fut in ops:
                fut.result()

            elapsed = time.perf_counter() - started
            period = 1.0 / self.control_frequency_hz
            if self.pace and elapsed < period:
                time.sleep(period - elapsed)
            duration_s = time.perf_counter() - started
            self._steps += 1
            self._refresh_cache(read_cameras=False)
            feedback: dict[str, Any] = {
                "execution_status": "completed",
                "steps_executed": 1,
                "duration_s": float(duration_s),
            }
            if cancellation.is_set():
                feedback["stop_reason"] = "cancelled"
            return feedback

    def interrupt_device(self, device: str) -> dict[str, Any]:
        if device != "robot":
            raise RequestRejected("Interrupt the coordinated robot assembly")
        return {"accepted": True, "stops_after_current_step": True}

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        del high_resolution
        with self._lock:
            names = list(CAMERA_NAMES) if cameras is None else list(cameras)
            if not names or len(names) != len(set(names)) or not set(names) <= set(CAMERA_NAMES):
                raise RequestRejected(f"Select unique cameras from {list(CAMERA_NAMES)}")
            self._refresh_cache(read_cameras=True)
            state = self.read_state()
            return CapturedObservation(
                episode_id=self.episode_id,
                state_version=self._steps,
                captured_at=self._measured_at,
                state=state.model_dump(mode="json"),
                cameras={name: self._frames[name] for name in names},
                terminated=state.ended,
            )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._outcome is None:
                self._finished = True
                disabled_ok = self._disable_arms()
                stop_status = "not_required" if not self.execute else ("confirmed_idle" if disabled_ok else "unknown")
                self._outcome = {
                    "task_success": None,
                    "completion_claim": status,
                    "reason": reason,
                    "robot_id": self.robot_id,
                    "execute": self.execute,
                    "physical_hardware": self.physical_hardware,
                    "native_steps": self._steps,
                    "arms_disabled": disabled_ok,
                    "stop": {
                        "status": stop_status,
                        "physical_stop_guaranteed": False,
                    },
                    "final_state": self.read_state().model_dump(mode="json"),
                }
            return dict(self._outcome)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._disable_arms()
            finally:
                self._pool.shutdown(wait=True)
                for resource in (*self.cameras.values(), self.left_gripper, self.right_gripper, self.left_arm, self.right_arm):
                    close = getattr(resource, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            _LOGGER.warning("Failed to close X-Trainer resource %r", resource, exc_info=True)
