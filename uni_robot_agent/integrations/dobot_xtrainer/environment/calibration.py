"""Typed calibration manifest contract for Dobot X-Trainer hardware and Direct control."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ASSETS_DIR = Path(__file__).resolve().parent.parent / "sim" / "assets"
CAD_GEOM_PATH = ASSETS_DIR / "xtrainer_cad_geometry.json"

DEFAULT_IMAGE_WIDTH = 640
DEFAULT_IMAGE_HEIGHT = 480
DEFAULT_CAMERA_FOVY_DEG = 58.0
DEFAULT_GRIPPER_MAX_OPENING_M = 0.095
DEFAULT_NOMINAL_TCP_OFFSET_M = 0.187
DEFAULT_FLANGE_TO_TIP_M = 0.202
DEFAULT_LEFT_MOUNT_POS = (0.05, 0.53, -0.04)
DEFAULT_RIGHT_MOUNT_POS = (0.05, -0.53, -0.04)
DEFAULT_LEFT_MOUNT_QUAT = (1.0, 0.0, 0.0, 0.0)
DEFAULT_RIGHT_MOUNT_QUAT = (0.0, 0.0, 0.0, 1.0)
DEFAULT_TOP_POS = (-0.48755, 0.0425, 0.91207)
DEFAULT_TOP_FORWARD = (0.66913, 0.0, -0.74314)
DEFAULT_TOP_UP = (0.74314, 0.0, 0.66913)
DEFAULT_WRIST_POS = (-0.003, 0.0863, 0.04022)
DEFAULT_WRIST_FORWARD = (0.0, -0.01898, 0.99982)
DEFAULT_WRIST_UP = (0.0, -0.99982, -0.01898)


def _check_finite_vector(values: tuple[float, ...] | list[float], expected_len: int, label: str) -> tuple[float, ...]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (expected_len,) or not np.isfinite(arr).all():
        raise ValueError(f"{label} must contain {expected_len} finite numbers")
    return tuple(float(x) for x in arr)


def _optical_transform_from_look(
    eye: tuple[float, float, float] | list[float],
    forward: tuple[float, float, float] | list[float],
    up: tuple[float, float, float] | list[float],
) -> list[list[float]]:
    """Build 4x4 T_parent_from_optical (OpenCV +X right, +Y down, +Z forward) from look vectors."""
    eye_v = np.asarray(eye, dtype=np.float64)
    fwd_v = np.asarray(forward, dtype=np.float64)
    fwd_v = fwd_v / np.linalg.norm(fwd_v)
    up_v = np.asarray(up, dtype=np.float64)
    if abs(float(np.dot(fwd_v, up_v / np.linalg.norm(up_v)))) > 0.98:
        up_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(fwd_v, up_v)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd_v)
    cam_up /= np.linalg.norm(cam_up)
    # OpenCV optical axes: +X right, +Y down (-cam_up), +Z forward (+fwd_v).
    rot = np.column_stack([right, -cam_up, fwd_v])
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = eye_v
    return mat.tolist()


def _pinhole_intrinsics_matrix(
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
    fovy_deg: float = DEFAULT_CAMERA_FOVY_DEG,
) -> list[list[float]]:
    fovy_rad = math.radians(float(fovy_deg))
    fy = 0.5 * float(height) / math.tan(0.5 * fovy_rad)
    fx = fy
    cx = 0.5 * (float(width) - 1.0)
    cy = 0.5 * (float(height) - 1.0)
    return [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]


class ArmMountCalibration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]

    @field_validator("position_m")
    @classmethod
    def _validate_position(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        out = _check_finite_vector(value, 3, "position_m")
        return (out[0], out[1], out[2])

    @field_validator("quaternion_wxyz")
    @classmethod
    def _validate_quaternion(cls, value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        out = _check_finite_vector(value, 4, "quaternion_wxyz")
        norm = float(np.linalg.norm(out))
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-3):
            raise ValueError(f"quaternion_wxyz must be unit-length (got norm={norm:.6f})")
        return tuple(float(x / norm) for x in out)  # type: ignore[return-value]


class GripperCalibration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nominal_tcp_offset_m: float = DEFAULT_NOMINAL_TCP_OFFSET_M
    flange_to_tip_m: float = DEFAULT_FLANGE_TO_TIP_M
    min_opening_m: float = 0.0
    max_opening_m: float = DEFAULT_GRIPPER_MAX_OPENING_M
    closed_command: float = 0.0
    command_offset_m: float = 0.0
    command_scale_m: float = DEFAULT_GRIPPER_MAX_OPENING_M

    @model_validator(mode="after")
    def _validate_bounds(self) -> "GripperCalibration":
        for name in (
            "nominal_tcp_offset_m",
            "flange_to_tip_m",
            "min_opening_m",
            "max_opening_m",
            "closed_command",
            "command_offset_m",
            "command_scale_m",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"gripper.{name} must be finite")
        if self.nominal_tcp_offset_m <= 0.0:
            raise ValueError("gripper.nominal_tcp_offset_m must be positive")
        if self.flange_to_tip_m < self.nominal_tcp_offset_m:
            raise ValueError("gripper.flange_to_tip_m must be >= nominal_tcp_offset_m")
        if self.min_opening_m < 0.0 or self.max_opening_m <= self.min_opening_m:
            raise ValueError("gripper opening bounds must satisfy 0 <= min_opening_m < max_opening_m")
        if self.command_scale_m <= 0.0:
            raise ValueError("gripper.command_scale_m must be positive")
        return self

    def opening_model(self) -> dict[str, Any]:
        return {
            "kind": "affine_pad_gap_v1",
            "min_opening_m": float(self.min_opening_m),
            "max_opening_m": float(self.max_opening_m),
            "closed_command": float(self.closed_command),
            "command_offset_m": float(self.command_offset_m),
            "command_scale_m": float(self.command_scale_m),
        }


class CameraCalibration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mount_frame: Literal["world", "left_link6", "right_link6"]
    width: int = DEFAULT_IMAGE_WIDTH
    height: int = DEFAULT_IMAGE_HEIGHT
    intrinsic_K: list[list[float]]
    T_mount_from_optical: list[list[float]]
    distortion_coeffs: list[float] = Field(default_factory=list)
    serial_number: str | None = None

    @field_validator("width", "height")
    @classmethod
    def _validate_dims(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Camera image dimensions must be positive")
        return int(value)

    @field_validator("intrinsic_K")
    @classmethod
    def _validate_k(cls, value: list[list[float]]) -> list[list[float]]:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (3, 3) or not np.isfinite(arr).all():
            raise ValueError("intrinsic_K must be a finite 3x3 matrix")
        if arr[0, 0] <= 0.0 or arr[1, 1] <= 0.0:
            raise ValueError("intrinsic_K focal lengths fx and fy must be positive")
        if not np.allclose(arr[2], [0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError("intrinsic_K bottom row must be [0, 0, 1]")
        return arr.tolist()

    @field_validator("T_mount_from_optical")
    @classmethod
    def _validate_transform(cls, value: list[list[float]]) -> list[list[float]]:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (4, 4) or not np.isfinite(arr).all():
            raise ValueError("T_mount_from_optical must be a finite 4x4 matrix")
        if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError("T_mount_from_optical bottom row must be [0, 0, 0, 1]")
        rot = arr[:3, :3]
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        det = float(np.linalg.det(rot))
        if ortho_err > 1e-3 or not math.isclose(det, 1.0, abs_tol=1e-3):
            raise ValueError(
                f"T_mount_from_optical rotation must be proper orthonormal (ortho_err={ortho_err:.5f}, det={det:.5f})"
            )
        return arr.tolist()

    def intrinsic_array(self) -> np.ndarray:
        return np.asarray(self.intrinsic_K, dtype=np.float64)

    def transform_array(self) -> np.ndarray:
        return np.asarray(self.T_mount_from_optical, dtype=np.float64)


class XTrainerCalibrationManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["xtrainer-cal-v1"] = "xtrainer-cal-v1"
    station_id: str = "xtrainer-cad-nominal"
    physically_verified: bool = False
    source: str = "cad_nominal"
    mounts: dict[Literal["left", "right"], ArmMountCalibration]
    gripper: GripperCalibration = Field(default_factory=GripperCalibration)
    cameras: dict[str, CameraCalibration] = Field(default_factory=dict)
    workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (-0.35, -0.45, -0.02),
        (0.35, 0.45, 0.65),
    )

    @model_validator(mode="after")
    def _validate_manifest(self) -> "XTrainerCalibrationManifest":
        if set(self.mounts) != {"left", "right"}:
            raise ValueError("mounts must define both 'left' and 'right' arms")
        lo = np.asarray(self.workspace_bounds[0], dtype=np.float64)
        hi = np.asarray(self.workspace_bounds[1], dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("workspace_bounds must be two finite 3-vectors")
        if np.any(hi <= lo):
            raise ValueError("workspace_bounds upper bound must exceed lower bound on all axes")
        return self


def _load_optional_cad_geometry() -> dict[str, Any]:
    if CAD_GEOM_PATH.is_file():
        return json.loads(CAD_GEOM_PATH.read_text(encoding="utf-8"))
    return {}


def default_cad_calibration_manifest(*, station_id: str = "xtrainer-cad-nominal") -> XTrainerCalibrationManifest:
    """Construct an unverified CAD-nominal calibration manifest without importing MuJoCo."""
    cad = _load_optional_cad_geometry()
    mounts_cfg = cad.get("mounts", {})
    left_pos = tuple(float(v) for v in mounts_cfg.get("left", DEFAULT_LEFT_MOUNT_POS))
    right_pos = tuple(float(v) for v in mounts_cfg.get("right", DEFAULT_RIGHT_MOUNT_POS))

    grip_cfg = cad.get("gripper", {})
    tcp_offset = float(grip_cfg.get("nominal_tcp_offset_m", DEFAULT_NOMINAL_TCP_OFFSET_M))
    flange_to_tip = float(grip_cfg.get("flange_to_tip_m", DEFAULT_FLANGE_TO_TIP_M))

    top_cfg = cad.get("top_camera", {})
    top_eye = top_cfg.get("pos", DEFAULT_TOP_POS)
    top_fwd = top_cfg.get("forward", DEFAULT_TOP_FORWARD)
    top_up = top_cfg.get("up", DEFAULT_TOP_UP)

    wrist_cfg = cad.get("wrist_camera", {})
    wrist_pos = wrist_cfg.get("pos_in_link6", DEFAULT_WRIST_POS)
    wrist_fwd = wrist_cfg.get("forward_in_link6", DEFAULT_WRIST_FORWARD)
    wrist_up = wrist_cfg.get("up_in_link6", DEFAULT_WRIST_UP)

    k_default = _pinhole_intrinsics_matrix(DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT, DEFAULT_CAMERA_FOVY_DEG)
    t_top = _optical_transform_from_look(top_eye, top_fwd, top_up)
    t_wrist = _optical_transform_from_look(wrist_pos, wrist_fwd, wrist_up)

    return XTrainerCalibrationManifest(
        station_id=station_id,
        physically_verified=False,
        source="cad_nominal",
        mounts={
            "left": ArmMountCalibration(
                position_m=(left_pos[0], left_pos[1], left_pos[2]),
                quaternion_wxyz=DEFAULT_LEFT_MOUNT_QUAT,
            ),
            "right": ArmMountCalibration(
                position_m=(right_pos[0], right_pos[1], right_pos[2]),
                quaternion_wxyz=DEFAULT_RIGHT_MOUNT_QUAT,
            ),
        },
        gripper=GripperCalibration(
            nominal_tcp_offset_m=tcp_offset,
            flange_to_tip_m=flange_to_tip,
            min_opening_m=0.0,
            max_opening_m=DEFAULT_GRIPPER_MAX_OPENING_M,
            closed_command=0.0,
            command_offset_m=0.0,
            command_scale_m=DEFAULT_GRIPPER_MAX_OPENING_M,
        ),
        cameras={
            "top": CameraCalibration(
                mount_frame="world",
                width=DEFAULT_IMAGE_WIDTH,
                height=DEFAULT_IMAGE_HEIGHT,
                intrinsic_K=k_default,
                T_mount_from_optical=t_top,
            ),
            "left_wrist": CameraCalibration(
                mount_frame="left_link6",
                width=DEFAULT_IMAGE_WIDTH,
                height=DEFAULT_IMAGE_HEIGHT,
                intrinsic_K=k_default,
                T_mount_from_optical=t_wrist,
            ),
            "right_wrist": CameraCalibration(
                mount_frame="right_link6",
                width=DEFAULT_IMAGE_WIDTH,
                height=DEFAULT_IMAGE_HEIGHT,
                intrinsic_K=k_default,
                T_mount_from_optical=t_wrist,
            ),
        },
    )


def load_calibration_manifest(path: Path | str) -> XTrainerCalibrationManifest:
    """Load and validate an XTrainerCalibrationManifest from JSON."""
    file_path = Path(path).resolve()
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Calibration manifest at {file_path} must be a JSON object")
    return XTrainerCalibrationManifest.model_validate(raw)


def save_calibration_manifest(manifest: XTrainerCalibrationManifest, path: Path | str) -> None:
    """Write a validated XTrainerCalibrationManifest to JSON."""
    file_path = Path(path).resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
