"""Direct (EpisodeInfo protocol 4) hardware/device adapter for dual-arm Dobot X-Trainer.

Wraps the bottom-layer Dobot arm, Feetech gripper, and camera handles behind the
standard Direct/Clean/Hybrid-Direct EnvironmentBackend contract using a calibration
manifest and kinematic-only MuJoCo model for FK, DLS IK, and collision preflight.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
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
    PathCommand,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation

from .calibration import XTrainerCalibrationManifest, default_cad_calibration_manifest
from .hardware import DEFAULT_CONTROL_HZ, XTRAINER_RESET_POSE
from .tactile_motion import TactileMotionEstimator

_LOGGER = logging.getLogger(__name__)
ARMS: tuple[str, str] = ("left", "right")
JOINTS_PER_ARM: tuple[str, ...] = tuple(f"j{i}" for i in range(1, 7))
CAMERA_NAMES: tuple[str, ...] = ("top", "left_wrist", "right_wrist")
TACTILE_CAMERA_NAMES: tuple[str, ...] = ("left_tactile", "right_tactile")
_TACTILE_CAMERA_ARM: dict[str, str] = {"left_tactile": "left", "right_tactile": "right"}
MOTION_EXECUTIONS: tuple[str, ...] = ("stepwise", "wholepath")
_UNLIMITED_PROTOCOL_STEPS = 1_000_000
NOVA2_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-6.28, 6.28),
    (-3.14, 3.14),
    (-2.79, 2.79),
    (-6.28, 6.28),
    (-6.28, 6.28),
    (-6.28, 6.28),
)
_LIMITS = np.asarray(NOVA2_JOINT_LIMITS, dtype=np.float64)


@dataclass(frozen=True)
class XTrainerDirectSafetyConfig:
    """Conservative Direct-mode safety limits enforced before any device command is sent."""

    max_joint_delta_rad: float = 0.15
    max_step_pos_m: float = 0.05
    max_step_rot_rad: float = 0.35
    max_gripper_delta: float = 1.0
    joint_tracking_tolerance_rad: float = 0.25
    gripper_update_threshold: float = 1e-4
    # Reused from reference real driver X-Trainer-Pi05-Lerobot/deploy/xtrainer/real/environment.py:
    # linearly interpolate physical ServoJ steps at 0.01 rad (~0.57 deg) per 33 Hz tick.
    ramp_step_rad: float = 0.01
    gripper_ramp_step: float = 0.1
    ramp_max_steps: int = 100
    wrist_j6_max_offset_from_reset_rad: float = 1.92
    workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_joint_delta_rad",
            "max_step_pos_m",
            "max_step_rot_rad",
            "max_gripper_delta",
            "joint_tracking_tolerance_rad",
            "wrist_j6_max_offset_from_reset_rad",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {val!r}")
        if not math.isfinite(float(self.gripper_update_threshold)) or self.gripper_update_threshold < 0.0:
            raise ValueError("gripper_update_threshold must be finite and >= 0")
        if not math.isfinite(float(self.ramp_step_rad)) or self.ramp_step_rad < 0.0:
            raise ValueError("ramp_step_rad must be finite and >= 0")
        if not math.isfinite(float(self.gripper_ramp_step)) or self.gripper_ramp_step < 0.0:
            raise ValueError("gripper_ramp_step must be finite and >= 0")
        if int(self.ramp_max_steps) < 1:
            raise ValueError("ramp_max_steps must be >= 1")


def _grasp_site_description(arm: str, calibration: XTrainerCalibrationManifest) -> str:
    home_quat = "[0, 1, 0, 0]" if arm == "left" else "[0, 0, 1, 0]"
    tcp = calibration.gripper.nominal_tcp_offset_m
    max_open = calibration.gripper.max_opening_m
    return (
        f"Registered center between inner finger pads of the {arm} parallel-jaw gripper "
        f"(nominal {tcp:.3f} m along Link6 +Z). "
        f"Local +Z points forward toward fingertips (world [0, 0, -1] / quat_wxyz={home_quat} is home top-down "
        "with the wrist camera facing inward), "
        f"fingers close along +/-X, +Y completes right-handed frame. Positions in metres, quaternions wxyz, "
        f"metric openings in [{calibration.gripper.min_opening_m:.3f}, {max_open:.3f}] m (normalized [0, 1])."
    )


def _orientation_distance_rad(q_a_wxyz: np.ndarray, q_b_wxyz: np.ndarray) -> float:
    qa = np.asarray(q_a_wxyz, dtype=np.float64)
    qb = np.asarray(q_b_wxyz, dtype=np.float64)
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    return 2.0 * math.acos(float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0)))


def _slerp_wxyz(q0_wxyz: np.ndarray, q1_wxyz: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc unit quaternion spherical linear interpolation."""
    q0 = np.asarray(q0_wxyz, dtype=np.float64)
    q1 = np.asarray(q1_wxyz, dtype=np.float64)
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    alpha = float(np.clip(t, 0.0, 1.0))
    if dot > 0.9995:
        out = (1.0 - alpha) * q0 + alpha * q1
        return out / np.linalg.norm(out)
    theta0 = math.acos(float(np.clip(dot, -1.0, 1.0)))
    sin_theta0 = math.sin(theta0)
    theta = theta0 * alpha
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta0
    s1 = sin_theta / sin_theta0
    out = s0 * q0 + s1 * q1
    return out / np.linalg.norm(out)


def _scurve_tick_count(base_ticks: int, *, max_accel_ticks: int = 6) -> int:
    """Pad base linear ticks with symmetric accel/decel budget so plateau <= ramp_step_rad."""
    ticks = max(1, int(base_ticks))
    if ticks <= 3:
        return ticks
    accel = min(max_accel_ticks, max(1, ticks // 2))
    return ticks + accel


def _scurve_alphas(substeps: int, *, max_accel_ticks: int = 6) -> list[float]:
    """Normalized progress values in (0, 1] with cosine ease-in / plateau / cosine ease-out."""
    n = max(1, int(substeps))
    if n <= 3:
        return [float(i) / float(n) for i in range(1, n + 1)]
    accel = min(max_accel_ticks, n // 3)
    if accel < 1:
        return [float(i) / float(n) for i in range(1, n + 1)]
    weights: list[float] = []
    for k in range(n):
        if k < accel:
            w = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / accel))
        elif k >= n - accel:
            idx = n - 1 - k
            w = 0.5 * (1.0 - math.cos(math.pi * (idx + 0.5) / accel))
        else:
            w = 1.0
        weights.append(w)
    total = sum(weights)
    if total <= 0.0:
        return [float(i) / float(n) for i in range(1, n + 1)]
    alphas: list[float] = []
    acc = 0.0
    for w in weights[:-1]:
        acc += w
        alphas.append(acc / total)
    alphas.append(1.0)
    return alphas


class _TactileContactTracker:
    """Lightweight baseline-diff contact and slip summary for GelSight Mini RGB frames."""

    def __init__(
        self,
        camera_name: str,
        *,
        pixel_threshold: float = 18.0,
        area_threshold: float = 0.015,
        enable_motion: bool = True,
        motion_estimator: TactileMotionEstimator | None = None,
    ) -> None:
        self.camera_name = camera_name
        self.pixel_threshold = float(pixel_threshold)
        self.area_threshold = float(area_threshold)
        self._baseline: np.ndarray | None = None
        self._prev: np.ndarray | None = None
        self._latest: dict[str, Any] | None = None
        if motion_estimator is not None:
            self._motion: TactileMotionEstimator | None = motion_estimator
        else:
            self._motion = TactileMotionEstimator() if enable_motion else None

    @property
    def has_baseline(self) -> bool:
        return self._baseline is not None

    @property
    def latest(self) -> dict[str, Any] | None:
        return dict(self._latest) if self._latest is not None else None

    def calibrate_baseline(self, rgb: np.ndarray) -> None:
        arr = np.asarray(rgb, dtype=np.float32)
        self._baseline = arr.copy()
        self._prev = arr.copy()
        if self._motion is not None:
            try:
                self._motion.calibrate(rgb)
            except Exception:
                pass

    def update(self, rgb: np.ndarray) -> dict[str, Any]:
        cur = np.asarray(rgb, dtype=np.float32)
        if self._baseline is None or self._baseline.shape != cur.shape:
            self.calibrate_baseline(cur)
        assert self._baseline is not None
        diff_map = np.mean(np.abs(cur - self._baseline), axis=2)
        mask = diff_map >= self.pixel_threshold
        area_ratio = float(np.mean(mask))
        contact_intensity = float(np.mean(diff_map) / 255.0)
        peak_intensity = float(np.max(diff_map) / 255.0)
        contact_detected = bool(area_ratio >= self.area_threshold)
        centroid_uv: list[float] | None = None
        if contact_detected:
            h, w = diff_map.shape
            weights = np.where(mask, diff_map, 0.0)
            total_w = float(np.sum(weights))
            if total_w > 1e-6:
                ys, xs = np.indices((h, w), dtype=np.float64)
                u = float(np.sum(weights * xs) / (total_w * max(1, w - 1)))
                v = float(np.sum(weights * ys) / (total_w * max(1, h - 1)))
                centroid_uv = [round(u, 4), round(v, 4)]
        slip_delta = 0.0
        if self._prev is not None and self._prev.shape == cur.shape:
            slip_delta = float(np.mean(np.abs(cur - self._prev)) / 255.0)
        self._prev = cur.copy()
        summary = {
            "camera": self.camera_name,
            "contact_detected": contact_detected,
            "contact_area_ratio": round(area_ratio, 4),
            "contact_intensity": round(contact_intensity, 4),
            "peak_intensity": round(peak_intensity, 4),
            "contact_centroid_uv": centroid_uv,
            "slip_delta": round(slip_delta, 4),
        }
        if self._motion is not None:
            try:
                motion = self._motion.update(rgb)
            except Exception:
                motion = None
            if motion is not None:
                summary["motion"] = motion
        self._latest = summary
        return dict(summary)


class DobotXTrainerDirectAdapter:
    """EpisodeInfo (protocol 4) Direct control adapter over bottom-layer X-Trainer devices."""

    def __init__(
        self,
        *,
        left_arm: Any,
        right_arm: Any,
        left_gripper: Any,
        right_gripper: Any,
        cameras: dict[str, Any],
        episode_id: str,
        robot_id: str = "dobot-xtrainer-01",
        calibration: XTrainerCalibrationManifest | None = None,
        execute: bool = False,
        physical_hardware: bool = True,
        allow_unverified_calibration: bool = False,
        depth_enabled: bool = True,
        calibration_enabled: bool = True,
        camera_calibration_source: Literal["manifest", "device"] = "manifest",
        control_frequency_hz: float = DEFAULT_CONTROL_HZ,
        max_episode_steps: int = 0,
        safety: XTrainerDirectSafetyConfig | None = None,
        pace: bool = True,
        motion_execution: Literal["stepwise", "wholepath"] = "stepwise",
    ) -> None:
        if depth_enabled and not calibration_enabled:
            raise ValueError("Disabling camera calibration requires depth_enabled=False")
        if motion_execution not in MOTION_EXECUTIONS:
            raise ValueError(f"motion_execution must be one of {MOTION_EXECUTIONS}, got {motion_execution!r}")

        self.calibration = calibration or default_cad_calibration_manifest(station_id=robot_id)
        if (
            physical_hardware
            and execute
            and not self.calibration.physically_verified
            and not allow_unverified_calibration
        ):
            raise ValueError(
                "Refusing to enable physical hardware Direct motion with an unverified calibration manifest "
                "(physically_verified=False). Provide a physically verified calibration manifest or pass "
                "allow_unverified_calibration=True explicitly."
            )
        if physical_hardware and execute and not self.calibration.physically_verified:
            _LOGGER.warning(
                "Starting physical hardware Direct adapter with unverified calibration (%s); "
                "using conservative safety bounds.",
                self.calibration.station_id,
            )

        self.left_arm = left_arm
        self.right_arm = right_arm
        self.left_gripper = left_gripper
        self.right_gripper = right_gripper
        self._arms_by_name = {"left": left_arm, "right": right_arm}
        self._grippers_by_name = {"left": left_gripper, "right": right_gripper}
        self.cameras = dict(cameras)
        unknown_cameras = sorted(set(self.cameras) - set(CAMERA_NAMES) - set(TACTILE_CAMERA_NAMES))
        missing_base = sorted(set(CAMERA_NAMES) - set(self.cameras))
        if missing_base or unknown_cameras:
            raise ValueError(
                f"Expected base cameras {list(CAMERA_NAMES)} plus optional {list(TACTILE_CAMERA_NAMES)}, "
                f"got {sorted(self.cameras)}"
            )
        self._camera_names: tuple[str, ...] = tuple(
            name for name in (*CAMERA_NAMES, *TACTILE_CAMERA_NAMES) if name in self.cameras
        )

        self.episode_id = episode_id
        self.robot_id = robot_id
        self.execute = bool(execute)
        self.physical_hardware = bool(physical_hardware)
        self.allow_unverified_calibration = bool(allow_unverified_calibration)
        self.calibration_enabled = bool(calibration_enabled)
        self.camera_calibration_source = camera_calibration_source
        self.control_frequency_hz = float(control_frequency_hz)
        self.max_episode_steps = int(max_episode_steps)
        self.safety = safety or XTrainerDirectSafetyConfig()
        self.workspace_bounds = self.safety.workspace_bounds or self.calibration.workspace_bounds
        self.pace = bool(pace)
        self.motion_execution: Literal["stepwise", "wholepath"] = motion_execution

        # Advertise depth only on non-tactile cameras that expose read_rgbd_calibrated().
        self._camera_has_depth: dict[str, bool] = {
            name: bool(
                name not in TACTILE_CAMERA_NAMES
                and depth_enabled
                and callable(getattr(self.cameras[name], "read_rgbd_calibrated", None))
            )
            for name in self._camera_names
        }
        self._camera_has_calibration: dict[str, bool] = {
            name: bool(
                name not in TACTILE_CAMERA_NAMES
                and self.calibration_enabled
                and (
                    name in self.calibration.cameras
                    or (
                        self.camera_calibration_source == "device"
                        and callable(getattr(self.cameras[name], "read_rgbd_calibrated", None))
                    )
                )
            )
            for name in self._camera_names
        }
        self._tactile_camera_for_arm: dict[str, str] = {
            _TACTILE_CAMERA_ARM[name]: name
            for name in self._camera_names
            if name in _TACTILE_CAMERA_ARM
        }
        self._tactile_trackers: dict[str, _TactileContactTracker] = {
            arm: _TactileContactTracker(cam_name)
            for arm, cam_name in self._tactile_camera_for_arm.items()
        }

        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(
            max_workers=max(4, len(self._camera_names) + 1),
            thread_name_prefix="xtrainer-direct",
        )
        self._enabled_arms: list[Any] = []
        self._arms_ever_enabled = False
        self._arms_disabled_cleanly = False
        self._steps = 0
        self._finished = False
        self._closed = False
        self._operator_recovery_required = False
        self._outcome: dict[str, Any] | None = None
        self._stop_reason: str | None = None
        self._finish_request: dict[str, Any] | None = None
        self._last_capture_at = 0.0
        self._commanded_grippers: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._last_written_grippers: dict[str, float] = {}
        self._measured_joints: dict[str, np.ndarray] = {}
        self._measured_grippers: dict[str, float] = {}

        # Lazy MuJoCo kinematic runtime (never imported at module import time).
        self._mujoco, self._kin_model, self._kin_data, self._kin = self._build_kinematics_runtime()

        try:
            self._connect_all()
            if self.execute:
                self._enable_arms()
            self._refresh_measured_state()
            for arm, cam_name in self._tactile_camera_for_arm.items():
                baseline_rgb = np.asarray(self.cameras[cam_name].read_rgb(), dtype=np.uint8)
                tracker = self._tactile_trackers[arm]
                tracker.calibrate_baseline(baseline_rgb)
                tracker.update(baseline_rgb)
            for arm in ARMS:
                self._commanded_grippers[arm] = float(self._measured_grippers[arm])
                self._last_written_grippers[arm] = float(self._measured_grippers[arm])
            self.description = self._build_description()
        except BaseException:
            self.close()
            raise

    def _build_kinematics_runtime(self):
        import mujoco

        from ..sim.kinematics import XTrainerKinematics
        from ..sim.scene import DEFAULT_LEFT_HOME, DEFAULT_RIGHT_HOME, build_xtrainer_spec

        spec = build_xtrainer_spec(
            use_cad_meshes=False,
            include_objects=False,
            left_mount=self.calibration.mounts["left"].position_m,
            right_mount=self.calibration.mounts["right"].position_m,
            left_mount_quat=self.calibration.mounts["left"].quaternion_wxyz,
            right_mount_quat=self.calibration.mounts["right"].quaternion_wxyz,
            nominal_tcp_offset_m=self.calibration.gripper.nominal_tcp_offset_m,
            flange_to_tip_m=self.calibration.gripper.flange_to_tip_m,
            calibration=self.calibration,
            use_default_handeye_calibration=False,
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        home_joints = {
            "left": np.asarray(DEFAULT_LEFT_HOME, dtype=np.float64),
            "right": np.asarray(DEFAULT_RIGHT_HOME, dtype=np.float64),
        }
        kin = XTrainerKinematics(model, home_joints=home_joints)
        return mujoco, model, data, kin

    def _connect_all(self) -> None:
        for resource in (
            self.left_arm,
            self.right_arm,
            self.left_gripper,
            self.right_gripper,
            *self.cameras.values(),
        ):
            connect = getattr(resource, "connect", None)
            if callable(connect):
                connect()

    def _enable_arms(self) -> None:
        enabled: list[Any] = []
        try:
            for arm in (self.left_arm, self.right_arm):
                clear_error = getattr(arm, "clear_error", None)
                if callable(clear_error):
                    clear_error()
                arm.enable()
                enabled.append(arm)
        except BaseException:
            for arm in reversed(enabled):
                self._safe_disable(arm)
            raise
        self._enabled_arms = enabled
        self._arms_ever_enabled = True
        self._arms_disabled_cleanly = False

    def _disable_arms(self) -> None:
        if not self._enabled_arms:
            if self._arms_ever_enabled:
                self._arms_disabled_cleanly = True
            return
        errors: list[Exception] = []
        for arm in reversed(self._enabled_arms):
            try:
                arm.disable()
            except Exception as exc:  # pragma: no cover - defensive hardware teardown
                errors.append(exc)
        self._enabled_arms = []
        self._arms_disabled_cleanly = not errors
        if errors:
            raise RuntimeError(f"Failed to disable arm cleanly: {errors[0]}") from errors[0]

    @staticmethod
    def _safe_disable(arm: Any) -> None:
        try:
            arm.disable()
        except Exception:
            pass

    def _sync_kin_data(self, q_left: np.ndarray, q_right: np.ndarray, g_left: float, g_right: float) -> None:
        self._kin._set_arm_qpos(self._kin_data, "left", q_left)
        self._kin._set_arm_qpos(self._kin_data, "right", q_right)
        half_stroke = 0.5 * float(self.calibration.gripper.max_opening_m)
        for arm, grip in (("left", g_left), ("right", g_right)):
            slide = float(np.clip(grip, 0.0, 1.0)) * half_stroke
            for adr in self._kin._finger_qpos_adr[arm]:
                self._kin_data.qpos[adr] = slide
        self._mujoco.mj_kinematics(self._kin_model, self._kin_data)

    def _refresh_measured_state(self) -> None:
        futs: dict[str, Any] = {
            "left_arm": self._pool.submit(self.left_arm.read_joints),
            "right_arm": self._pool.submit(self.right_arm.read_joints),
            "left_gripper": self._pool.submit(self.left_gripper.read),
            "right_gripper": self._pool.submit(self.right_gripper.read),
        }
        tactile_futs: dict[str, Any] = {}
        for arm, cam_name in self._tactile_camera_for_arm.items():
            if self._tactile_trackers[arm].has_baseline:
                fut = self._pool.submit(self.cameras[cam_name].read_rgb)
                futs[f"tactile_{arm}"] = fut
                tactile_futs[arm] = fut
        wait(list(futs.values()))
        for arm in ARMS:
            q = np.asarray(futs[f"{arm}_arm"].result(), dtype=np.float64)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise RuntimeError(f"Invalid measured joints for {arm}: {q!r}")
            g = float(futs[f"{arm}_gripper"].result())
            if not math.isfinite(g):
                raise RuntimeError(f"Invalid measured gripper reading for {arm}: {g!r}")
            self._measured_joints[arm] = q
            self._measured_grippers[arm] = float(np.clip(g, 0.0, 1.0))
        for arm, fut in tactile_futs.items():
            rgb = np.asarray(fut.result(), dtype=np.uint8)
            self._tactile_trackers[arm].update(rgb)
        self._sync_kin_data(
            self._measured_joints["left"],
            self._measured_joints["right"],
            self._measured_grippers["left"],
            self._measured_grippers["right"],
        )

    def _build_motion_profiles(self) -> dict[str, dict[str, float]]:
        step_cap = float(self.safety.max_step_pos_m)
        std_step = min(0.04, round(0.85 * step_cap, 4))
        if self.safety.max_joint_delta_rad <= 0.25:
            std_step = min(std_step, 0.025)
            app_step = min(std_step, 0.020)
            prec_step = min(app_step, 0.010)
        else:
            app_step = min(std_step, 0.030)
            prec_step = min(app_step, 0.015)
        return {
            "standard": {
                "max_step_m": max(0.005, std_step),
                "position_tolerance_m": 0.025,
                "orientation_tolerance_rad": 0.10,
            },
            "approach": {
                "max_step_m": max(0.005, app_step),
                "position_tolerance_m": 0.015,
                "orientation_tolerance_rad": 0.05,
            },
            "precision": {
                "max_step_m": max(0.004, prec_step),
                "position_tolerance_m": 0.006,
                "orientation_tolerance_rad": 0.05,
            },
        }

    def _build_description(self) -> EnvironmentDescription:
        opening_model = self.calibration.gripper.opening_model()
        return EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=arm,
                    control_frame=f"{arm}_grasp_site",
                    grasp_site_description=_grasp_site_description(arm, self.calibration),
                    rotation_radius_m=float(self.calibration.gripper.nominal_tcp_offset_m),
                    joint_names=list(JOINTS_PER_ARM),
                    joint_tracking_tolerance_rad=float(self.safety.joint_tracking_tolerance_rad),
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
                    role="scene" if name == "top" else ("tactile" if name in TACTILE_CAMERA_NAMES else "wrist"),
                    has_depth=self._camera_has_depth[name],
                    has_calibration=self._camera_has_calibration[name],
                )
                for name in self._camera_names
            ],
            control_frequency_hz=self.control_frequency_hz,
            max_episode_steps=self.max_episode_steps if self._has_step_limit else _UNLIMITED_PROTOCOL_STEPS,
            action_binding="dobot_xtrainer_joint",
            metadata={
                "robot_id": self.robot_id,
                "execute": self.execute,
                "physical_hardware": self.physical_hardware,
                "calibration_station_id": self.calibration.station_id,
                "calibration_physically_verified": self.calibration.physically_verified,
                "calibration_source": self.calibration.source,
                "goal_region_search": True,
                "scene_geometry": True,
                "motion_execution": self.motion_execution,
                "workspace_bounds": [list(self.workspace_bounds[0]), list(self.workspace_bounds[1])],
                "motion_profiles": self._build_motion_profiles(),
                "gripper_opening_models": {arm: dict(opening_model) for arm in ARMS},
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
            raise RequestRejected("Dobot X-Trainer Direct episode is not active")
        if not self.execute:
            raise RequestRejected("Dobot X-Trainer Direct environment is observation-only; start with --execute")
        if self._operator_recovery_required:
            raise RequestRejected("Operator recovery is required after an interrupted hardware motion step")

    def _state_from_cache(self) -> EnvironmentState:
        g_cal = self.calibration.gripper
        arms: dict[str, ArmState] = {}
        for arm in ARMS:
            q = self._measured_joints[arm]
            fk = self._kin.fk(arm, q)
            grip_norm = float(self._measured_grippers[arm])
            cmd_norm = float(self._commanded_grippers[arm])
            opening_m = g_cal.command_offset_m + grip_norm * g_cal.command_scale_m
            target_m = g_cal.command_offset_m + cmd_norm * g_cal.command_scale_m
            arm_meta: dict[str, Any] = {
                "gripper_opening_m": float(opening_m),
                "gripper_target_opening_m": float(target_m),
                "gripper_opening_measured": True,
            }
            tracker = self._tactile_trackers.get(arm)
            if tracker is not None and tracker.latest is not None:
                arm_meta["tactile"] = tracker.latest
            arms[arm] = ArmState(
                control_pose=Pose(position=fk["position"], quaternion=fk["quaternion_wxyz"]),
                joints=q.tolist(),
                gripper=grip_norm,
                gripper_command=cmd_norm,
                metadata=arm_meta,
            )
        return EnvironmentState(
            arms=arms,
            state_version=self._steps,
            native_steps=self._steps,
            ended=self.ended,
            metadata={
                "execute": self.execute,
                "physical_hardware": self.physical_hardware,
                "remaining_steps": (
                    max(0, self.max_episode_steps - self._steps) if self._has_step_limit else None
                ),
                "arms_enabled": bool(self._enabled_arms),
            },
        )

    def read_state(self) -> EnvironmentState:
        with self._lock:
            if not self._closed:
                self._refresh_measured_state()
            return self._state_from_cache()

    def _check_joint_vector(
        self,
        arm: str,
        joints: list[float] | np.ndarray,
        cur_joints: np.ndarray,
        *,
        check_delta: bool = True,
    ) -> np.ndarray:
        vals = np.asarray(joints, dtype=np.float64)
        if vals.shape != (6,) or not np.isfinite(vals).all():
            raise RequestRejected(f"Expected 6 finite joints for {arm}")
        reset_j6 = 1.57 if arm == "left" else -1.57
        j6_lo = max(float(_LIMITS[5, 0]), reset_j6 - float(self.safety.wrist_j6_max_offset_from_reset_rad))
        j6_hi = min(float(_LIMITS[5, 1]), reset_j6 + float(self.safety.wrist_j6_max_offset_from_reset_rad))
        if vals[5] < j6_lo - 1e-5 or vals[5] > j6_hi + 1e-5:
            raise RequestRejected(
                f"{arm} wrist j6 target {vals[5]:.3f} rad exceeds cable-safe limit "
                f"[{j6_lo:.2f}, {j6_hi:.2f}] rad (+/-{math.degrees(self.safety.wrist_j6_max_offset_from_reset_rad):.0f} deg around reset)"
            )
        if np.any(vals < _LIMITS[:, 0] - 1e-5) or np.any(vals > _LIMITS[:, 1] + 1e-5):
            raise RequestRejected(f"{arm} joint target exceeds Nova 2 joint limits")
        if check_delta and np.max(np.abs(vals - cur_joints)) > self.safety.max_joint_delta_rad + 1e-9:
            raise RequestRejected(
                f"{arm} joint jump exceeds {self.safety.max_joint_delta_rad:.3f} rad safety limit"
            )
        return vals

    def _check_gripper_target(self, arm: str, gripper: float, cur_gripper: float) -> float:
        val = float(gripper)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise RequestRejected(f"{arm} gripper target must be in [0, 1], got {gripper!r}")
        if abs(val - cur_gripper) > self.safety.max_gripper_delta + 1e-9:
            raise RequestRejected(
                f"{arm} gripper delta {abs(val - cur_gripper):.3f} exceeds safety limit {self.safety.max_gripper_delta:.3f}"
            )
        return val

    def _check_workspace_bounds(self, arm: str, target_pose: Pose) -> str | None:
        pos = np.asarray(target_pose.position, dtype=np.float64)
        lo = np.asarray(self.workspace_bounds[0], dtype=np.float64)
        hi = np.asarray(self.workspace_bounds[1], dtype=np.float64)
        if np.any(pos < lo - 1e-9) or np.any(pos > hi + 1e-9):
            return (
                f"{arm} target position {np.round(pos, 4).tolist()} is outside workspace_bounds "
                f"[{lo.tolist()}, {hi.tolist()}]"
            )
        return None

    def _check_segment_collision(
        self,
        q0_left: np.ndarray | list[float],
        q0_right: np.ndarray | list[float],
        q1_left: np.ndarray | list[float],
        q1_right: np.ndarray | list[float],
        *,
        max_check_step_rad: float = 0.08,
    ) -> tuple[bool, list[str]]:
        """Check collision along a linear joint segment so large steps cannot graze mid-segment."""
        ql0 = np.asarray(q0_left, dtype=np.float64)
        qr0 = np.asarray(q0_right, dtype=np.float64)
        ql1 = np.asarray(q1_left, dtype=np.float64)
        qr1 = np.asarray(q1_right, dtype=np.float64)
        max_delta = max(float(np.max(np.abs(ql1 - ql0))), float(np.max(np.abs(qr1 - qr0))))
        checks = max(1, int(math.ceil((max_delta - 1e-9) / max(1e-3, float(max_check_step_rad)))))
        for idx in range(1, checks + 1):
            alpha = float(idx) / float(checks)
            ok_col, violations = self._kin.check_collision(
                ql0 + alpha * (ql1 - ql0),
                qr0 + alpha * (qr1 - qr0),
                self._kin_data,
            )
            if not ok_col:
                return False, violations
        return True, []

    def _check_pose_bounds(self, arm: str, target_pose: Pose, cur_pose: Pose) -> str | None:
        ws_err = self._check_workspace_bounds(arm, target_pose)
        if ws_err is not None:
            return ws_err
        pos = np.asarray(target_pose.position, dtype=np.float64)
        disp = float(np.linalg.norm(pos - np.asarray(cur_pose.position, dtype=np.float64)))
        if disp > self.safety.max_step_pos_m + 1e-9:
            return (
                f"{arm} pose step displacement {disp:.4f} m exceeds safety cap {self.safety.max_step_pos_m:.4f} m"
            )
        rot = _orientation_distance_rad(
            np.asarray(target_pose.quaternion, dtype=np.float64),
            np.asarray(cur_pose.quaternion, dtype=np.float64),
        )
        if rot > self.safety.max_step_rot_rad + 1e-9:
            return (
                f"{arm} pose step rotation {rot:.4f} rad exceeds safety cap {self.safety.max_step_rot_rad:.4f} rad"
            )
        return None

    def validate_commands(self, commands: list[Any], mode: str) -> None:
        with self._lock:
            self._require_active()
            state = self.read_state()
            prev_q = {arm: np.asarray(state.arms[arm].joints, dtype=np.float64) for arm in ARMS}
            prev_g = {arm: float(state.arms[arm].gripper) for arm in ARMS}
            for cmd in commands:
                if isinstance(cmd, NativeCommand):
                    raise RequestRejected("Dobot X-Trainer Direct does not accept opaque native commands")
                if set(cmd.arms) != set(ARMS):
                    raise RequestRejected("Control step must specify both 'left' and 'right' arms")
                for arm, target in cmd.arms.items():
                    self._check_gripper_target(arm, float(target.gripper), prev_g[arm])
                    prev_g[arm] = float(target.gripper)
                    if isinstance(target, JointTarget):
                        vals = self._check_joint_vector(arm, target.joints, prev_q[arm], check_delta=True)
                        prev_q[arm] = vals
                    elif isinstance(target, ArmCommand) and mode == "eef":
                        err = self._check_pose_bounds(arm, target.pose, state.arms[arm].control_pose)
                        if err is not None:
                            raise RequestRejected(err)

    def solve_goal_region(self, request: GoalRegionRequest) -> GoalRegionReply:
        with self._lock:
            self._require_active()
            if request.expected_state_version != self._steps:
                raise RequestRejected("Goal-region observation is stale")
            if request.arm not in ARMS:
                raise RequestRejected(f"Unknown arm {request.arm!r}")
            self._refresh_measured_state()
            res = self._kin.solve_goal_region(
                request.arm,
                self._measured_joints[request.arm],
                list(request.goal.position),
                list(request.goal.quaternion),
                float(request.position_tolerance_m),
                float(request.orientation_tolerance_rad),
                self._kin_data,
            )
            pose = Pose(**res["pose"]) if res["found"] else None
            return GoalRegionReply(
                found=bool(res["found"]),
                state_version=self._steps,
                pose=pose,
                diagnostics=res.get("diagnostics", {}),
            )

    def _send_single_substep(
        self,
        q_sub: dict[str, np.ndarray],
        g_sub: dict[str, float],
        prev_g: dict[str, float],
        *,
        force_gripper_arms: set[str] | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """Dispatch one concurrent ServoJ + conditional gripper tick matching X-Trainer-Pi05-Lerobot."""
        t0 = time.monotonic()
        futures: dict[str, Any] = {}
        thresh = float(self.safety.gripper_update_threshold)
        for arm in ARMS:
            futures[f"{arm}_arm"] = self._pool.submit(self._arms_by_name[arm].move_joints, q_sub[arm])
            last_written = self._last_written_grippers.get(arm)
            should_write = (
                (force_gripper_arms is not None and arm in force_gripper_arms)
                or last_written is None
                or (thresh == 0.0)
                or abs(g_sub[arm] - prev_g[arm]) > thresh
                or abs(g_sub[arm] - last_written) > thresh
            )
            if should_write:
                futures[f"{arm}_gripper"] = self._pool.submit(self._grippers_by_name[arm].write, g_sub[arm])
                self._commanded_grippers[arm] = g_sub[arm]
                self._last_written_grippers[arm] = g_sub[arm]

        wait(list(futures.values()))
        succeeded: list[str] = []
        errors: dict[str, str] = {}
        for key, fut in futures.items():
            try:
                fut.result()
                succeeded.append(key)
            except Exception as exc:
                errors[key] = str(exc)

        if not errors and self.pace and self.control_frequency_hz > 0:
            remaining = (1.0 / self.control_frequency_hz) - (time.monotonic() - t0)
            if remaining > 0.0:
                time.sleep(remaining)
        return succeeded, errors

    @staticmethod
    def _interp_waypoint_polyline(
        waypoints: list[dict[str, np.ndarray]],
        arc: list[float],
        alpha: float,
    ) -> dict[str, np.ndarray]:
        if len(waypoints) == 1:
            return {arm: waypoints[0][arm] for arm in ARMS}
        total = arc[-1]
        if total <= 1e-12:
            return {arm: waypoints[-1][arm] for arm in ARMS}
        target_s = float(np.clip(alpha, 0.0, 1.0)) * total
        for idx in range(len(arc) - 1):
            if target_s <= arc[idx + 1] + 1e-12 or idx == len(arc) - 2:
                seg_len = arc[idx + 1] - arc[idx]
                local_t = 1.0 if seg_len <= 1e-12 else (target_s - arc[idx]) / seg_len
                local_t = float(np.clip(local_t, 0.0, 1.0))
                return {
                    arm: waypoints[idx][arm] + local_t * (waypoints[idx + 1][arm] - waypoints[idx][arm])
                    for arm in ARMS
                }
        return {arm: waypoints[-1][arm] for arm in ARMS}

    def _stream_waypoints(
        self,
        waypoints: list[dict[str, np.ndarray]],
        g_end: dict[str, float],
        cur_state: EnvironmentState,
        *,
        step_increment: int,
        min_duration_s: float = 0.0,
        extra_diagnostics: dict[str, Any],
    ) -> StepReceipt:
        g_start: dict[str, float] = {}
        preload_arms: set[str] = set()
        for arm in ARMS:
            measured_g = float(self._measured_grippers[arm])
            commanded_g = float(self._commanded_grippers[arm])
            target_g = g_end[arm]
            if target_g > measured_g:
                g_start[arm] = measured_g
            elif commanded_g <= target_g + 1e-6:
                g_start[arm] = target_g
                if target_g <= 0.05 and abs(target_g - measured_g) > 0.02:
                    preload_arms.add(arm)
            else:
                g_start[arm] = min(measured_g, commanded_g)

        seg_count = max(1, len(waypoints) - 1)
        arc = [0.0]
        for idx in range(len(waypoints) - 1):
            seg_d = max(float(np.max(np.abs(waypoints[idx + 1][arm] - waypoints[idx][arm]))) for arm in ARMS)
            arc.append(arc[-1] + seg_d)
        total_joint_arc = arc[-1]
        is_multipoint = len(waypoints) > 2

        if self.physical_hardware or self.pace:
            joint_substeps = (
                int(math.ceil((total_joint_arc - 1e-9) / self.safety.ramp_step_rad))
                if self.safety.ramp_step_rad > 0.0
                else seg_count
            )
            max_grip_delta = max(abs(g_end[arm] - g_start[arm]) for arm in ARMS)
            grip_substeps = (
                int(math.ceil((max_grip_delta - 1e-9) / self.safety.gripper_ramp_step))
                if self.safety.gripper_ramp_step > 0.0
                else 1
            )
            base_ticks = max(seg_count if is_multipoint else 1, joint_substeps, grip_substeps)
            max_ticks = (
                max(int(self.safety.ramp_max_steps) * seg_count, 1500)
                if is_multipoint
                else int(self.safety.ramp_max_steps)
            )
            if total_joint_arc > 1e-6:
                substeps = min(_scurve_tick_count(base_ticks), max_ticks)
                alphas = _scurve_alphas(substeps)
            else:
                substeps = min(base_ticks, max_ticks)
                alphas = [float(i) / float(substeps) for i in range(1, substeps + 1)]
        else:
            if is_multipoint and total_joint_arc > 0.08:
                # Match smooth S-curve wholepath dynamics in MuJoCo simulation without wall-clock sleep.
                sim_step = (
                    min(0.03, max(0.007, float(self.safety.ramp_step_rad)))
                    if self.safety.ramp_step_rad > 0.0
                    else 0.03
                )
                sim_base = max(seg_count, int(math.ceil((total_joint_arc - 1e-9) / sim_step)))
                max_sim_ticks = max(int(self.safety.ramp_max_steps), 120)
                substeps = min(_scurve_tick_count(sim_base), max_sim_ticks)
                alphas = _scurve_alphas(substeps)
            else:
                substeps = seg_count if is_multipoint else 1
                alphas = [float(i) / float(substeps) for i in range(1, substeps + 1)]

        prev_g = dict(g_start)
        for sub_idx, alpha in enumerate(alphas, start=1):
            q_sub = self._interp_waypoint_polyline(waypoints, arc, alpha)
            g_sub = {arm: g_start[arm] + alpha * (g_end[arm] - g_start[arm]) for arm in ARMS}
            succeeded, errors = self._send_single_substep(
                q_sub,
                g_sub,
                prev_g,
                force_gripper_arms=preload_arms if sub_idx == 1 else None,
            )
            if errors:
                if self.physical_hardware:
                    self._operator_recovery_required = True
                try:
                    self._refresh_measured_state()
                    post_state = self._state_from_cache()
                except Exception:
                    post_state = cur_state
                self._steps += max(1, int(step_increment))
                return StepReceipt(
                    accepted=False,
                    state=post_state,
                    diagnostics={
                        **extra_diagnostics,
                        "reason": "hardware_step_failed",
                        "errors": errors,
                        "succeeded_channels": succeeded,
                        "ramp_substep": sub_idx,
                        "ramp_substeps": substeps,
                    },
                    execution_outcome="partial" if (succeeded or sub_idx > 1) else "unknown",
                    stop_confirmed=not self.physical_hardware,
                    requires_operator_recovery=self.physical_hardware,
                )
            prev_g = g_sub

        if self.pace and min_duration_s > 0.0 and self.control_frequency_hz > 0.0:
            min_ticks = int(math.ceil(float(min_duration_s) * self.control_frequency_hz))
            for _ in range(max(0, min_ticks - substeps)):
                _, errors = self._send_single_substep(waypoints[-1], g_end, g_end)
                if errors:
                    if self.physical_hardware:
                        self._operator_recovery_required = True
                    try:
                        self._refresh_measured_state()
                        post_state = self._state_from_cache()
                    except Exception:
                        post_state = cur_state
                    self._steps += max(1, int(step_increment))
                    return StepReceipt(
                        accepted=False,
                        state=post_state,
                        diagnostics={**extra_diagnostics, "reason": "hardware_step_failed", "errors": errors},
                        execution_outcome="partial",
                        stop_confirmed=not self.physical_hardware,
                        requires_operator_recovery=self.physical_hardware,
                    )

        self._steps += max(1, int(step_increment))
        self._refresh_measured_state()
        return StepReceipt(
            accepted=True,
            state=self._state_from_cache(),
            diagnostics={**extra_diagnostics, "ramp_substeps": substeps},
            stop_confirmed=True,
        )

    def _dispatch_targets(
        self,
        targets: dict[str, dict[str, Any]],
        cur_state: EnvironmentState,
        extra_diagnostics: dict[str, Any],
    ) -> StepReceipt:
        q_start = {arm: self._measured_joints[arm].copy() for arm in ARMS}
        q_end = {arm: np.asarray(targets[arm]["joints"], dtype=np.float64) for arm in ARMS}
        g_end = {arm: float(targets[arm]["gripper"]) for arm in ARMS}
        return self._stream_waypoints(
            [q_start, q_end],
            g_end,
            cur_state,
            step_increment=1,
            extra_diagnostics=extra_diagnostics,
        )

    def smooth_reset(
        self,
        target_pose: tuple[float, ...] | list[float] | np.ndarray = XTRAINER_RESET_POSE,
    ) -> EnvironmentState:
        """Smoothly interpolate both arms to a 14-D reset pose matching X-Trainer-Pi05-Lerobot.smooth_reset()."""
        with self._lock:
            self._require_active()
            arr = np.asarray(target_pose, dtype=np.float64)
            if arr.shape != (14,) or not np.isfinite(arr).all():
                raise RequestRejected(f"Expected finite 14-D reset pose, got shape {arr.shape}")
            self._refresh_measured_state()

            q_start = {arm: self._measured_joints[arm].copy() for arm in ARMS}
            g_start = {arm: float(self._measured_grippers[arm]) for arm in ARMS}
            q_end = {
                "left": self._check_joint_vector("left", arr[:6], q_start["left"], check_delta=False),
                "right": self._check_joint_vector("right", arr[7:13], q_start["right"], check_delta=False),
            }
            g_end = {
                "left": float(np.clip(arr[6], 0.0, 1.0)),
                "right": float(np.clip(arr[13], 0.0, 1.0)),
            }

            start_14 = np.concatenate([q_start["left"], [g_start["left"]], q_start["right"], [g_start["right"]]])
            end_14 = np.concatenate([q_end["left"], [g_end["left"]], q_end["right"], [g_end["right"]]])
            max_delta = float(np.max(np.abs(end_14 - start_14)))
            step_size = max(float(self.safety.ramp_step_rad), 1e-6)
            steps = min(max(1, int(math.ceil((max_delta - 1e-9) / step_size))), int(self.safety.ramp_max_steps))

            waypoints: list[tuple[dict[str, np.ndarray], dict[str, float]]] = []
            for idx in range(1, steps + 1):
                alpha = float(idx) / float(steps)
                q_sub = {arm: q_start[arm] + alpha * (q_end[arm] - q_start[arm]) for arm in ARMS}
                g_sub = {arm: g_start[arm] + alpha * (g_end[arm] - g_start[arm]) for arm in ARMS}
                ok_col, violations = self._kin.check_collision(q_sub["left"], q_sub["right"], self._kin_data)
                if not ok_col:
                    raise RequestRejected(
                        f"Reset ramp substep {idx}/{steps} failed collision preflight: {', '.join(violations)}"
                    )
                waypoints.append((q_sub, g_sub))

            prev_g = dict(g_start)
            for idx, (q_sub, g_sub) in enumerate(waypoints, start=1):
                _, errors = self._send_single_substep(q_sub, g_sub, prev_g)
                if errors:
                    if self.physical_hardware:
                        self._operator_recovery_required = True
                    raise RuntimeError(f"smooth_reset failed at substep {idx}/{steps}: {errors}")
                prev_g = g_sub

            self._refresh_measured_state()
            return self._state_from_cache()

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
                cur_g = float(cur_state.arms[arm].gripper)
                try:
                    g_val = self._check_gripper_target(arm, float(target.gripper), cur_g)
                except RequestRejected as exc:
                    return StepReceipt(
                        accepted=False,
                        state=cur_state,
                        diagnostics={"reason": "gripper_limit_rejected", "arm": arm, "message": str(exc)},
                        execution_outcome="none",
                        stop_confirmed=True,
                    )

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
                    targets[arm] = {"joints": q_val.tolist(), "gripper": g_val}
                    arm_diags[arm] = {"mode": "hold_joints"}
                else:
                    assert isinstance(target, ArmCommand)
                    bounds_err = self._check_pose_bounds(arm, target.pose, cur_state.arms[arm].control_pose)
                    if bounds_err is not None:
                        return StepReceipt(
                            accepted=False,
                            state=cur_state,
                            diagnostics={"reason": "workspace_or_step_cap_rejected", "arm": arm, "message": bounds_err},
                            execution_outcome="none",
                            stop_confirmed=True,
                        )
                    ik = self._kin.solve_ik(
                        arm,
                        list(target.pose.position),
                        list(target.pose.quaternion),
                        cur_q,
                        mode=command.solver,
                        max_joint_delta_rad=self.safety.max_joint_delta_rad,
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
                    targets[arm] = {"joints": ik["joints"].tolist(), "gripper": g_val}
                    arm_diags[arm] = {
                        "mode": ik["method"],
                        "ik_position_error_m": round(float(ik["position_error_m"]), 5),
                        "ik_rotation_error_rad": round(float(ik["rotation_error_rad"]), 5),
                    }

            ok_col, violations = self._check_segment_collision(
                cur_state.arms["left"].joints,
                cur_state.arms["right"].joints,
                targets["left"]["joints"],
                targets["right"]["joints"],
            )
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

            return self._dispatch_targets(targets, cur_state, {"solver": command.solver, "arms": arm_diags})

    def step_joints(self, command: JointCommand) -> StepReceipt:
        with self._lock:
            self._require_active()
            if set(command.arms) != set(ARMS):
                raise RequestRejected("JointCommand must cover both 'left' and 'right' arms")

            cur_state = self.read_state()
            targets: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                cur_q = np.asarray(cur_state.arms[arm].joints, dtype=np.float64)
                cur_g = float(cur_state.arms[arm].gripper)
                try:
                    g_val = self._check_gripper_target(arm, float(command.arms[arm].gripper), cur_g)
                    q_val = self._check_joint_vector(arm, command.arms[arm].joints, cur_q, check_delta=True)
                except RequestRejected as exc:
                    return StepReceipt(
                        accepted=False,
                        state=cur_state,
                        diagnostics={"reason": "joint_or_gripper_limit_rejected", "arm": arm, "message": str(exc)},
                        execution_outcome="none",
                        stop_confirmed=True,
                    )
                targets[arm] = {"joints": q_val.tolist(), "gripper": g_val}

            ok_col, violations = self._check_segment_collision(
                cur_state.arms["left"].joints,
                cur_state.arms["right"].joints,
                targets["left"]["joints"],
                targets["right"]["joints"],
            )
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

            return self._dispatch_targets(
                targets,
                cur_state,
                {"commanded_joints": {arm: targets[arm]["joints"] for arm in ARMS}},
            )

    def step_native(self, command: NativeCommand) -> StepReceipt:
        del command
        raise RequestRejected("Dobot X-Trainer Direct does not accept opaque native actions")

    def step_path(self, command: PathCommand) -> StepReceipt:
        """Preflight a whole Cartesian or joint-hold path and stream S-curve ServoJ ticks."""
        with self._lock:
            self._require_active()
            if self.motion_execution != "wholepath":
                raise RequestRejected("This environment is configured for stepwise motion")
            if set(command.arms) != set(ARMS):
                raise RequestRejected("PathCommand must cover both 'left' and 'right' arms")

            cur_state = self.read_state()
            cur_q = {arm: np.asarray(cur_state.arms[arm].joints, dtype=np.float64) for arm in ARMS}
            g_end: dict[str, float] = {}
            for arm in ARMS:
                cur_g = float(cur_state.arms[arm].gripper)
                try:
                    g_end[arm] = self._check_gripper_target(arm, float(command.arms[arm].gripper), cur_g)
                except RequestRejected as exc:
                    return StepReceipt(
                        accepted=False,
                        state=cur_state,
                        diagnostics={"reason": "gripper_limit_rejected", "arm": arm, "message": str(exc)},
                        execution_outcome="none",
                        stop_confirmed=True,
                    )

            # Stationary / JointTarget-only path (grasp, release, hold).
            if all(isinstance(command.arms[arm], JointTarget) for arm in ARMS):
                q_targets: dict[str, np.ndarray] = {}
                for arm in ARMS:
                    jt = command.arms[arm]
                    assert isinstance(jt, JointTarget)
                    try:
                        q_targets[arm] = self._check_joint_vector(arm, jt.joints, cur_q[arm], check_delta=True)
                    except RequestRejected as exc:
                        return StepReceipt(
                            accepted=False,
                            state=cur_state,
                            diagnostics={"reason": "joint_limit_rejected", "arm": arm, "message": str(exc)},
                            execution_outcome="none",
                            stop_confirmed=True,
                        )
                ok_col, violations = self._check_segment_collision(
                    cur_q["left"],
                    cur_q["right"],
                    q_targets["left"],
                    q_targets["right"],
                )
                if not ok_col:
                    return StepReceipt(
                        accepted=False,
                        state=cur_state,
                        diagnostics={
                            "reason": "collision_rejected",
                            "violations": violations,
                            "message": f"Joint hold preflight collision: {', '.join(violations)}",
                        },
                        execution_outcome="none",
                        stop_confirmed=True,
                    )
                return self._stream_waypoints(
                    [cur_q, q_targets],
                    g_end,
                    cur_state,
                    step_increment=1,
                    min_duration_s=float(command.min_duration_s),
                    extra_diagnostics={"execution": "wholepath", "reason": "completed", "hold_reports": {}},
                )

            # Cartesian whole-path move (one or both arms specify ArmCommand).
            start_pos: dict[str, np.ndarray] = {}
            start_quat: dict[str, np.ndarray] = {}
            goal_pos: dict[str, np.ndarray] = {}
            goal_quat: dict[str, np.ndarray] = {}
            held_q: dict[str, np.ndarray] = {}
            tcp_radius = max(0.05, float(self.calibration.gripper.nominal_tcp_offset_m))
            seg_len_m = max(1e-4, float(command.segment_m))
            requested_segs = 1

            for arm in ARMS:
                target = command.arms[arm]
                if isinstance(target, JointTarget):
                    try:
                        held_q[arm] = self._check_joint_vector(arm, target.joints, cur_q[arm], check_delta=True)
                    except RequestRejected as exc:
                        return StepReceipt(
                            accepted=False,
                            state=cur_state,
                            diagnostics={"reason": "joint_limit_rejected", "arm": arm, "message": str(exc)},
                            execution_outcome="none",
                            stop_confirmed=True,
                        )
                else:
                    assert isinstance(target, ArmCommand)
                    ws_err = self._check_workspace_bounds(arm, target.pose)
                    if ws_err is not None:
                        return StepReceipt(
                            accepted=False,
                            state=cur_state,
                            diagnostics={"reason": "workspace_bounds_rejected", "arm": arm, "message": ws_err},
                            execution_outcome="none",
                            stop_confirmed=True,
                        )
                    p0 = np.asarray(cur_state.arms[arm].control_pose.position, dtype=np.float64)
                    q0 = np.asarray(cur_state.arms[arm].control_pose.quaternion, dtype=np.float64)
                    p1 = np.asarray(target.pose.position, dtype=np.float64)
                    q1 = np.asarray(target.pose.quaternion, dtype=np.float64)
                    start_pos[arm], start_quat[arm] = p0, q0
                    goal_pos[arm], goal_quat[arm] = p1, q1
                    disp_m = float(np.linalg.norm(p1 - p0))
                    rot_rad = _orientation_distance_rad(q0, q1)
                    equiv_m = max(disp_m, rot_rad * tcp_radius)
                    requested_segs = max(requested_segs, int(math.ceil(equiv_m / seg_len_m)))

            plan_segs = min(int(command.max_segments), requested_segs)
            waypoints: list[dict[str, np.ndarray]] = [{arm: cur_q[arm].copy() for arm in ARMS}]
            prefix = False
            prefix_reason: str | None = None
            prefix_details: dict[str, Any] | None = None

            for seg_idx in range(1, plan_segs + 1):
                frac = float(seg_idx) / float(requested_segs)
                q_seg: dict[str, np.ndarray] = {}
                seg_fail: tuple[str, str | None, str, dict[str, Any]] | None = None
                for arm in ARMS:
                    if arm in held_q:
                        q_seg[arm] = held_q[arm]
                        continue
                    p_k = (1.0 - frac) * start_pos[arm] + frac * goal_pos[arm]
                    quat_k = _slerp_wxyz(start_quat[arm], goal_quat[arm], frac)
                    pose_k = Pose(position=p_k.tolist(), quaternion=quat_k.tolist())
                    ws_err = self._check_workspace_bounds(arm, pose_k)
                    if ws_err is not None:
                        seg_fail = ("workspace_bounds_rejected", arm, ws_err, {})
                        break
                    ik = self._kin.solve_ik(
                        arm,
                        pose_k.position,
                        pose_k.quaternion,
                        waypoints[-1][arm],
                        mode="native",
                        max_joint_delta_rad=self.safety.max_joint_delta_rad,
                    )
                    if not ik["accepted"]:
                        seg_fail = (
                            str(ik["reason"]),
                            arm,
                            str(ik["message"]),
                            {
                                "position_error_m": ik["position_error_m"],
                                "rotation_error_rad": ik["rotation_error_rad"],
                            },
                        )
                        break
                    q_seg[arm] = np.asarray(ik["joints"], dtype=np.float64)

                if seg_fail is None:
                    ok_col, violations = self._check_segment_collision(
                        waypoints[-1]["left"],
                        waypoints[-1]["right"],
                        q_seg["left"],
                        q_seg["right"],
                    )
                    if not ok_col:
                        seg_fail = (
                            "collision_rejected",
                            None,
                            f"Whole-path collision at segment {seg_idx}/{requested_segs}: {', '.join(violations)}",
                            {"violations": violations},
                        )

                if seg_fail is not None:
                    fail_reason, fail_arm, fail_msg, fail_extra = seg_fail
                    if len(waypoints) == 1:
                        diag: dict[str, Any] = {"reason": fail_reason, "message": fail_msg, **fail_extra}
                        if fail_arm is not None:
                            diag["arm"] = fail_arm
                        return StepReceipt(
                            accepted=False,
                            state=cur_state,
                            diagnostics=diag,
                            execution_outcome="none",
                            stop_confirmed=True,
                        )
                    prefix = True
                    prefix_reason = fail_reason
                    prefix_details = {"segment": seg_idx, "message": fail_msg, **fail_extra}
                    if fail_arm is not None:
                        prefix_details["arm"] = fail_arm
                    break

                waypoints.append(q_seg)

            if not prefix and plan_segs < requested_segs:
                prefix = True
                prefix_reason = "max_segments"
                prefix_details = {"planned_segments": plan_segs, "requested_segments": requested_segs}

            executed_segs = max(1, len(waypoints) - 1)
            extra: dict[str, Any] = {
                "execution": "wholepath",
                "reason": "reachable_prefix" if prefix else "completed",
                "hold_reports": {},
                "segments_executed": executed_segs,
                "requested_segments": requested_segs,
            }
            if prefix:
                extra["prefix_reason"] = prefix_reason
                extra["prefix_details"] = prefix_details
            return self._stream_waypoints(
                waypoints,
                g_end,
                cur_state,
                step_increment=executed_segs,
                min_duration_s=float(command.min_duration_s),
                extra_diagnostics=extra,
            )

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        with self._lock:
            trajectory = []
            for idx, cmd in enumerate(commands):
                if set(cmd.arms) != set(ARMS):
                    raise RequestRejected("Preview command must cover both arms")
                item: dict[str, Any] = {"index": idx}
                for arm in ARMS:
                    vals = np.asarray(cmd.arms[arm].joints, dtype=np.float64)
                    if vals.shape != (6,) or not np.isfinite(vals).all():
                        raise RequestRejected(f"Expected 6 finite joints for {arm}")
                    fk = self._kin.fk(arm, vals)
                    grip = float(cmd.arms[arm].gripper)
                    item[arm] = {
                        **fk,
                        "gripper_opening": grip,
                        "gripper_closed": bool(grip < 0.5),
                    }
                trajectory.append(item)
            return {
                "trajectory": trajectory,
                "physical_steps": 0,
                "frame": "world",
                "control_frames": {arm: f"{arm}_grasp_site" for arm in ARMS},
                "interpretation": "kinematic_targets_not_object_future",
            }

    def _body_world_transform(self, body_name: str) -> np.ndarray:
        body = self._kin_data.body(body_name)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = np.asarray(body.xmat, dtype=np.float64).reshape(3, 3)
        mat[:3, 3] = np.asarray(body.xpos, dtype=np.float64)
        return mat

    def _manifest_camera_calibration(self, name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        cam_cal = self.calibration.cameras[name]
        t_mount = cam_cal.transform_array()
        if cam_cal.mount_frame == "world":
            t_world = t_mount
        elif cam_cal.mount_frame == "left_link6":
            t_world = self._body_world_transform("left_Link6") @ t_mount
        elif cam_cal.mount_frame == "right_link6":
            t_world = self._body_world_transform("right_Link6") @ t_mount
        else:
            raise ValueError(f"Unsupported camera mount_frame {cam_cal.mount_frame!r}")
        cal_meta = {
            "status": "valid",
            "source": self.calibration.source,
            "station_id": self.calibration.station_id,
            "physically_verified": self.calibration.physically_verified,
            "mount_frame": cam_cal.mount_frame,
            "pixel_coordinates": "row_col_center",
        }
        return cam_cal.intrinsic_array(), t_world, cal_meta

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        del high_resolution
        with self._lock:
            names = list(self._camera_names) if cameras is None else list(cameras)
            if not names or len(names) != len(set(names)) or not set(names) <= set(self._camera_names):
                raise RequestRejected(f"Select distinct cameras from {list(self._camera_names)}")

            state = self.read_state()
            frames: dict[str, CameraFrame] = {}

            def _read_cam(cam_name: str) -> dict[str, Any]:
                cam = self.cameras[cam_name]
                if callable(getattr(cam, "read_rgbd_calibrated", None)):
                    return dict(cam.read_rgbd_calibrated())
                return {"rgb": cam.read_rgb(), "depth_m": None, "intrinsic_K": None, "T_world_from_optical": None}

            futs = {name: self._pool.submit(_read_cam, name) for name in names}
            wait(list(futs.values()))

            tactile_updated = False
            for name in names:
                raw = futs[name].result()
                rgb = np.asarray(raw["rgb"], dtype=np.uint8)
                if name in _TACTILE_CAMERA_ARM:
                    tracker = self._tactile_trackers.get(_TACTILE_CAMERA_ARM[name])
                    if tracker is not None:
                        if not tracker.has_baseline:
                            tracker.calibrate_baseline(rgb)
                        tracker.update(rgb)
                        tactile_updated = True
                depth_m = raw.get("depth_m") if self._camera_has_depth[name] else None
                if depth_m is not None:
                    depth_m = np.asarray(depth_m, dtype=np.float32)

                intrinsic_k = None
                t_world = None
                cal_meta: dict[str, Any] = {"status": "disabled", "reason": "Camera calibration disabled"}
                if self._camera_has_calibration[name]:
                    if (
                        self.camera_calibration_source == "device"
                        and raw.get("intrinsic_K") is not None
                        and raw.get("T_world_from_optical") is not None
                    ):
                        intrinsic_k = np.asarray(raw["intrinsic_K"], dtype=np.float64)
                        t_world = np.asarray(raw["T_world_from_optical"], dtype=np.float64)
                        cal_meta = dict(raw.get("calibration") or {"status": "valid", "source": "device"})
                    elif name in self.calibration.cameras:
                        intrinsic_k, t_world, cal_meta = self._manifest_camera_calibration(name)

                frames[name] = CameraFrame(
                    rgb=rgb,
                    depth_m=depth_m,
                    intrinsic_K=intrinsic_k,
                    T_world_from_optical=t_world,
                    calibration=cal_meta,
                )

            if tactile_updated:
                state = self._state_from_cache()

            now = max(time.time(), self._last_capture_at + 1e-6)
            self._last_capture_at = now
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
                self._disable_arms()
                self._outcome = {
                    "task_success": None,
                    "complete": True,
                    "completion_claim": status,
                    "reason": reason,
                    "finish_request": self._finish_request,
                    "steps": self._steps,
                    "step_limit": self.max_episode_steps if self._has_step_limit else None,
                    "stop_reason": reason,
                    "physical_hardware": self.physical_hardware,
                    "calibration_station_id": self.calibration.station_id,
                    "calibration_physically_verified": self.calibration.physically_verified,
                    "arms_disabled_cleanly": self._arms_disabled_cleanly,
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
                for resource in (
                    *self.cameras.values(),
                    self.left_arm,
                    self.right_arm,
                    self.left_gripper,
                    self.right_gripper,
                ):
                    close_fn = getattr(resource, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                self._pool.shutdown(wait=True)
