"""X-Trainer hardware-compatible arm, gripper, and camera adapters backed by MuJoCo."""
from __future__ import annotations

import threading
from typing import Any, Literal

import numpy as np

from .kinematics import ARMS
from .simulator import CAMERA_NAMES, DobotXTrainerMuJoCoSimulator


class _MuJoCoCoordinator:
    """Thread-safe coordinator sharing one DobotXTrainerMuJoCoSimulator across device handles."""

    def __init__(self, sim: DobotXTrainerMuJoCoSimulator, *, owns_sim: bool) -> None:
        self.sim = sim
        self.owns_sim = owns_sim
        self._lock = threading.RLock()
        snap = sim.read_state_snapshot()
        self.targets: dict[str, dict[str, Any]] = {
            arm: {
                "joints": list(snap["arms"][arm]["joints"]),
                "gripper": float(snap["arms"][arm]["gripper_command"]),
            }
            for arm in ARMS
        }
        self._closed = False
        self._refcount = 0

    def register(self) -> None:
        with self._lock:
            self._refcount += 1

    def read_joints(self, arm: str) -> np.ndarray:
        snap = self.sim.read_state_snapshot()
        return np.asarray(snap["arms"][arm]["joints"], dtype=np.float64)

    def move_joints(self, arm: str, joints: np.ndarray | list[float]) -> None:
        arr = np.asarray(joints, dtype=np.float64)
        if arr.shape != (6,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{arm} joint command must be a finite 6-vector")
        with self._lock:
            self.targets[arm]["joints"] = arr.tolist()
            self.sim.step_targets(self.targets)

    def read_gripper(self, arm: str) -> float:
        snap = self.sim.read_state_snapshot()
        return float(snap["arms"][arm]["gripper"])

    def write_gripper(self, arm: str, opening: float) -> None:
        val = float(np.clip(float(opening), 0.0, 1.0))
        with self._lock:
            self.targets[arm]["gripper"] = val
            self.sim.step_targets(self.targets)

    def read_rgb(self, camera_name: str) -> np.ndarray:
        frames = self.sim.render_cameras([camera_name], include_depth=False, include_calibration=False)
        return np.asarray(frames[camera_name]["rgb"], dtype=np.uint8)

    def read_rgbd_calibrated(self, camera_name: str) -> dict[str, Any]:
        frames = self.sim.render_cameras([camera_name], include_depth=True, include_calibration=True)
        return frames[camera_name]

    def release(self) -> None:
        with self._lock:
            if self._refcount > 0:
                self._refcount -= 1
            if self.owns_sim and self._refcount == 0 and not self._closed:
                self._closed = True
                self.sim.close()


class MuJoCoXTrainerArm:
    """Simulated Dobot arm implementing DobotTcpArm's interface."""

    def __init__(self, coordinator: _MuJoCoCoordinator, side: str) -> None:
        if side not in ARMS:
            raise ValueError(f"Unknown arm side: {side!r}")
        self._coord = coordinator
        self.side = side
        self.connected = False
        self.enabled = False
        self._coord.register()

    def connect(self) -> None:
        self.connected = True

    @property
    def is_connected(self) -> bool:
        return self.connected

    def enable(self) -> None:
        if not self.connected:
            self.connect()
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def clear_error(self) -> None:
        """No-op parity hook matching XTrainerDobotArm.clear_error()."""
        return None

    def read_joints(self) -> np.ndarray:
        return self._coord.read_joints(self.side)

    def move_joints(self, joints: np.ndarray | list[float]) -> None:
        if not self.enabled:
            raise RuntimeError(f"MuJoCoXTrainerArm ({self.side}) is not enabled")
        self._coord.move_joints(self.side, joints)

    def close(self) -> None:
        self.enabled = False
        self.connected = False
        self._coord.release()


class MuJoCoXTrainerGripper:
    """Simulated gripper implementing FeetechGripper's normalized [0, 1] interface."""

    def __init__(self, coordinator: _MuJoCoCoordinator, side: str) -> None:
        if side not in ARMS:
            raise ValueError(f"Unknown gripper side: {side!r}")
        self._coord = coordinator
        self.side = side
        self.connected = False
        self._coord.register()

    def connect(self) -> None:
        self.connected = True

    @property
    def is_connected(self) -> bool:
        return self.connected

    def read(self) -> float:
        return self._coord.read_gripper(self.side)

    def write(self, normalized_position: float) -> None:
        self._coord.write_gripper(self.side, normalized_position)

    def close(self) -> None:
        self.connected = False
        self._coord.release()


class MuJoCoXTrainerRgbCamera:
    """Simulated RealSense RGB-only camera matching X-Trainer-Pi05-Lerobot XTrainerRealSenseCamera."""

    def __init__(self, coordinator: _MuJoCoCoordinator, name: str) -> None:
        if name not in CAMERA_NAMES:
            raise ValueError(f"Unknown camera name: {name!r}")
        self._coord = coordinator
        self.name = name
        self.connected = False
        self._coord.register()

    @property
    def is_connected(self) -> bool:
        return self.connected

    def connect(self) -> None:
        self.connected = True

    def read_rgb(self) -> np.ndarray:
        return self._coord.read_rgb(self.name)

    def close(self) -> None:
        self.connected = False
        self._coord.release()


class MuJoCoXTrainerCamera(MuJoCoXTrainerRgbCamera):
    """Simulated RealSense D405 camera implementing RealSenseCamera's interface plus RGB-D."""

    def read_rgbd_calibrated(self) -> dict[str, Any]:
        return self._coord.read_rgbd_calibrated(self.name)


def build_mujoco_xtrainer_devices(
    sim: DobotXTrainerMuJoCoSimulator | None = None,
    *,
    task_preset: str = "pick_place_red_cube",
    control_frequency_hz: float = 33.0,
    init_pose: Literal["home", "reset"] = "reset",
    rgb_only: bool = True,
) -> dict[str, Any]:
    """Build bottom-layer X-Trainer arm/gripper/camera objects backed by MuJoCo physics.

    Defaults match ``X-Trainer-Pi05-Lerobot/deploy/xtrainer/real/`` directly (RGB-only cameras,
    ``33.0 Hz``, and ``XTRAINER_RESET_POSE``). Pass ``rgb_only=False`` only for simulated RGB-D ablations.
    """
    owns_sim = sim is None
    resolved_sim = sim or DobotXTrainerMuJoCoSimulator(
        task_preset=task_preset,
        control_frequency_hz=control_frequency_hz,
        init_pose=init_pose,
    )
    coord = _MuJoCoCoordinator(resolved_sim, owns_sim=owns_sim)
    cam_cls = MuJoCoXTrainerRgbCamera if rgb_only else MuJoCoXTrainerCamera
    return {
        "left_arm": MuJoCoXTrainerArm(coord, "left"),
        "right_arm": MuJoCoXTrainerArm(coord, "right"),
        "left_gripper": MuJoCoXTrainerGripper(coord, "left"),
        "right_gripper": MuJoCoXTrainerGripper(coord, "right"),
        "cameras": {name: cam_cls(coord, name) for name in CAMERA_NAMES},
        "_sim": resolved_sim,
    }
