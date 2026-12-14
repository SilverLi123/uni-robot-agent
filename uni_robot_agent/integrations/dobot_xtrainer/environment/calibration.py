"""Typed calibration manifest contract for Dobot X-Trainer hardware and Direct control."""
from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ASSETS_DIR = Path(__file__).resolve().parent.parent / "sim" / "assets"
CAD_GEOM_PATH = ASSETS_DIR / "xtrainer_cad_geometry.json"
HANDEYE_CALIBRATION_PATH = ASSETS_DIR / "xtrainer_handeye_calibration.json"
VENDORED_URDF_PATH = ASSETS_DIR / "urdf" / "x_trainer.urdf"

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
# Real hardware gripper mounting rotation on Nova 2 Link6 matching x_trainer.urdf L1_6 / L2_6:
# left_gripper_mount = Rz(+90 deg), right_gripper_mount = Rz(-90 deg).
DEFAULT_LEFT_GRIPPER_MOUNT_QUAT = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
DEFAULT_RIGHT_GRIPPER_MOUNT_QUAT = (math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5))
DEFAULT_TOP_POS = (-0.48755, 0.0425, 0.91207)
DEFAULT_TOP_FORWARD = (0.66913, 0.0, -0.74314)
DEFAULT_TOP_UP = (0.74314, 0.0, 0.66913)
DEFAULT_WRIST_POS = (-0.003, 0.0863, 0.04022)
DEFAULT_WRIST_FORWARD = (0.0, -0.01898, 0.99982)
DEFAULT_WRIST_UP = (0.0, -0.99982, -0.01898)

# ROS REP-103 camera_link (+X fwd, +Y left, +Z up) -> camera_color_optical_frame (+X right, +Y down, +Z fwd).
ROS_CAMERA_LINK_FROM_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Exact rigid-body correspondence between x_trainer.urdf (base_link at left mount, +X toward right mount)
# and canonical MuJoCo world (EVA mat center z=0, left mount at +Y, right mount at -Y).
T_WORLD_FROM_URDF_BASE = np.array(
    [
        [0.0, 1.0, 0.0, 0.05],
        [-1.0, 0.0, 0.0, 0.53],
        [0.0, 0.0, 1.0, -0.04],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
# Verified constant Link6 frame mapping across all 6-DOF joint angles (max residual < 2.5e-5).
T_MJ_LEFT_LINK6_FROM_URDF_L1_6 = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -0.000261],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
T_MJ_RIGHT_LINK6_FROM_URDF_L2_6 = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -0.000261],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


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


def rotate_camera_calibration_180(
    intrinsic_K: list[list[float]] | np.ndarray,
    T_mount_from_optical: list[list[float]] | np.ndarray,
    *,
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
) -> tuple[list[list[float]], np.ndarray]:
    """Rotate pinhole intrinsics and OpenCV optical extrinsics 180 deg in-plane around +Z_opt."""
    k = np.asarray(intrinsic_K, dtype=np.float64).copy()
    k[0, 2] = float(width - 1) - float(k[0, 2])
    k[1, 2] = float(height - 1) - float(k[1, 2])
    t = np.asarray(T_mount_from_optical, dtype=np.float64) @ np.diag([-1.0, -1.0, 1.0, 1.0])
    return k.tolist(), t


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
    # Apply the real hardware gripper flange rotations Rz(+90 deg) on left_Link6 and Rz(-90 deg) on right_Link6.
    t_wrist_mount = np.asarray(_optical_transform_from_look(wrist_pos, wrist_fwd, wrist_up), dtype=np.float64)
    t_rz_pos90 = np.array(
        [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    t_rz_neg90 = np.array(
        [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    t_left_wrist = (t_rz_pos90 @ t_wrist_mount).tolist()
    t_right_wrist = (t_rz_neg90 @ t_wrist_mount).tolist()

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
                T_mount_from_optical=t_left_wrist,
            ),
            "right_wrist": CameraCalibration(
                mount_frame="right_link6",
                width=DEFAULT_IMAGE_WIDTH,
                height=DEFAULT_IMAGE_HEIGHT,
                intrinsic_K=k_default,
                T_mount_from_optical=t_right_wrist,
            ),
        },
    )


def _quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        raise ValueError("Calibration quaternion has zero norm")
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def parse_easy_handeye2_calib(path: Path | str) -> dict[str, Any]:
    """Parse an easy_handeye2 YAML `.calib` file without external YAML dependencies."""
    file_path = Path(path).resolve()
    text = file_path.read_text(encoding="utf-8")

    def _get_str(key: str) -> str:
        m = re.search(rf"^\s+{re.escape(key)}:\s*([^\n#]+)", text, re.MULTILINE)
        if not m:
            raise ValueError(f"Missing parameter {key!r} in {file_path}")
        return m.group(1).strip().strip("'\"")

    def _get_section_float(section: str, key: str) -> float:
        m = re.search(
            rf"^\s+{re.escape(section)}:\s*(?:\n\s+\w+:[^\n]*)*?\n\s+{re.escape(key)}:\s*([-+0-9.eE]+)",
            text,
            re.MULTILINE,
        )
        if not m:
            raise ValueError(f"Missing transform.{section}.{key} in {file_path}")
        return float(m.group(1))

    tx = _get_section_float("translation", "x")
    ty = _get_section_float("translation", "y")
    tz = _get_section_float("translation", "z")
    qx = _get_section_float("rotation", "x")
    qy = _get_section_float("rotation", "y")
    qz = _get_section_float("rotation", "z")
    qw = _get_section_float("rotation", "w")

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _quat_xyzw_to_rotmat(qx, qy, qz, qw)
    mat[:3, 3] = [tx, ty, tz]
    return {
        "name": _get_str("name"),
        "calibration_type": _get_str("calibration_type"),
        "robot_base_frame": _get_str("robot_base_frame"),
        "robot_effector_frame": _get_str("robot_effector_frame"),
        "tracking_base_frame": _get_str("tracking_base_frame"),
        "tracking_marker_frame": _get_str("tracking_marker_frame"),
        "transform": mat,
        "source_path": str(file_path),
    }


def _read_urdf_reference_dimensions(urdf_path: Path | None) -> dict[str, float]:
    """Read key kinematic reference offsets from x_trainer.urdf (arm spacing, link6 z, tip offset)."""
    defaults = {"arm_spacing_m": 1.06, "link6_dz_m": -0.000261, "urdf_tip_m": 0.195}
    if urdf_path is None or not urdf_path.is_file():
        return defaults
    root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
    j_origins: dict[str, list[float]] = {}
    for joint in root.findall("joint"):
        name = joint.get("name") or ""
        origin = joint.find("origin")
        if origin is not None and origin.get("xyz"):
            j_origins[name] = [float(v) for v in origin.get("xyz", "").split()]
    out = dict(defaults)
    if "J1_1" in j_origins and "J2_1" in j_origins:
        out["arm_spacing_m"] = float(abs(j_origins["J2_1"][0] - j_origins["J1_1"][0]))
    if "J1_6" in j_origins:
        out["link6_dz_m"] = float(j_origins["J1_6"][1] - 0.088004)
    if "J1_gripper_tip" in j_origins:
        out["urdf_tip_m"] = float(j_origins["J1_gripper_tip"][2])
    return out


def convert_easy_handeye2_calibrations(
    *,
    top_calib: Path | str,
    left_calib: Path | str,
    right_calib: Path | str,
    urdf_path: Path | str | None = VENDORED_URDF_PATH,
    station_id: str = "xtrainer-handeye-urdf",
    nominal_tcp_offset_m: float | None = None,
    flange_to_tip_m: float | None = None,
    camera_link_to_optical_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
    fovy_deg: float = DEFAULT_CAMERA_FOVY_DEG,
) -> XTrainerCalibrationManifest:
    """Convert easy_handeye2 `.calib` files calibrated against `x_trainer.urdf` into XTrainerCalibrationManifest."""
    top = parse_easy_handeye2_calib(top_calib)
    left = parse_easy_handeye2_calib(left_calib)
    right = parse_easy_handeye2_calib(right_calib)

    if top["calibration_type"] != "eye_on_base" or top["robot_base_frame"] != "base_link":
        raise ValueError(f"Expected top calibration eye_on_base on base_link, got {top}")
    if left["calibration_type"] != "eye_in_hand" or left["robot_effector_frame"] != "L1_6":
        raise ValueError(f"Expected left calibration eye_in_hand on L1_6, got {left}")
    if right["calibration_type"] != "eye_in_hand" or right["robot_effector_frame"] != "L2_6":
        raise ValueError(f"Expected right calibration eye_in_hand on L2_6, got {right}")

    urdf_dims = _read_urdf_reference_dimensions(Path(urdf_path) if urdf_path is not None else None)
    half_spacing = 0.5 * urdf_dims["arm_spacing_m"]
    link6_dz = urdf_dims["link6_dz_m"]

    t_world_urdf = T_WORLD_FROM_URDF_BASE.copy()
    t_world_urdf[1, 3] = half_spacing
    t_mj_l6_from_l1_6 = T_MJ_LEFT_LINK6_FROM_URDF_L1_6.copy()
    t_mj_l6_from_l1_6[2, 3] = link6_dz
    t_mj_r6_from_l2_6 = T_MJ_RIGHT_LINK6_FROM_URDF_L2_6.copy()
    t_mj_r6_from_l2_6[2, 3] = link6_dz

    t_link_opt = ROS_CAMERA_LINK_FROM_OPTICAL.copy()
    t_link_opt[:3, 3] = np.asarray(camera_link_to_optical_xyz, dtype=np.float64)

    t_world_top_opt = t_world_urdf @ top["transform"] @ t_link_opt
    t_l6_left_opt = t_mj_l6_from_l1_6 @ left["transform"] @ t_link_opt
    t_r6_right_opt = t_mj_r6_from_l2_6 @ right["transform"] @ t_link_opt

    k_mat = _pinhole_intrinsics_matrix(width=width, height=height, fovy_deg=fovy_deg)
    top_k_mat = [list(row) for row in k_mat]
    if float(t_world_top_opt[2, 1]) > 0.0:
        top_k_mat, t_world_top_opt = rotate_camera_calibration_180(
            top_k_mat,
            t_world_top_opt,
            width=width,
            height=height,
        )
    cad_base = default_cad_calibration_manifest(station_id=station_id)
    resolved_tcp = cad_base.gripper.nominal_tcp_offset_m if nominal_tcp_offset_m is None else float(nominal_tcp_offset_m)
    resolved_tip = max(
        resolved_tcp,
        cad_base.gripper.flange_to_tip_m if flange_to_tip_m is None else float(flange_to_tip_m),
    )

    return XTrainerCalibrationManifest(
        station_id=station_id,
        physically_verified=True,
        source="easy_handeye2_urdf_v1",
        mounts={
            "left": ArmMountCalibration(
                position_m=(DEFAULT_LEFT_MOUNT_POS[0], half_spacing, DEFAULT_LEFT_MOUNT_POS[2]),
                quaternion_wxyz=DEFAULT_LEFT_MOUNT_QUAT,
            ),
            "right": ArmMountCalibration(
                position_m=(DEFAULT_RIGHT_MOUNT_POS[0], -half_spacing, DEFAULT_RIGHT_MOUNT_POS[2]),
                quaternion_wxyz=DEFAULT_RIGHT_MOUNT_QUAT,
            ),
        },
        gripper=GripperCalibration(
            nominal_tcp_offset_m=resolved_tcp,
            flange_to_tip_m=resolved_tip,
            min_opening_m=0.0,
            max_opening_m=DEFAULT_GRIPPER_MAX_OPENING_M,
            closed_command=0.0,
            command_offset_m=0.0,
            command_scale_m=DEFAULT_GRIPPER_MAX_OPENING_M,
        ),
        cameras={
            "top": CameraCalibration(
                mount_frame="world",
                width=width,
                height=height,
                intrinsic_K=top_k_mat,
                T_mount_from_optical=t_world_top_opt.tolist(),
            ),
            "left_wrist": CameraCalibration(
                mount_frame="left_link6",
                width=width,
                height=height,
                intrinsic_K=k_mat,
                T_mount_from_optical=t_l6_left_opt.tolist(),
            ),
            "right_wrist": CameraCalibration(
                mount_frame="right_link6",
                width=width,
                height=height,
                intrinsic_K=k_mat,
                T_mount_from_optical=t_r6_right_opt.tolist(),
            ),
        },
    )


def load_default_calibration_manifest(*, station_id: str = "xtrainer-cad-nominal") -> XTrainerCalibrationManifest:
    """Load local station hand-eye calibration when present, else fall back to CAD-nominal manifest."""
    if HANDEYE_CALIBRATION_PATH.is_file():
        return load_calibration_manifest(HANDEYE_CALIBRATION_PATH)
    return default_cad_calibration_manifest(station_id=station_id)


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
