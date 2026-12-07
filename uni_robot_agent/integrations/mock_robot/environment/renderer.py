"""Synthetic RGB camera rendering and pinhole calibration for mock_robot."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from uni_robot_agent.services.environment.contracts import EnvironmentState
from uni_robot_agent.services.environment.snapshots import CameraFrame

DEFAULT_WIDTH = 320
DEFAULT_HEIGHT = 240


def _rotation_from_wxyz(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def camera_calibration(
    camera_name: str,
    state: EnvironmentState,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite pinhole intrinsic_K (3x3) and SE(3) T_world_from_optical (4x4)."""
    fx = 260.0 * (width / DEFAULT_WIDTH)
    fy = 260.0 * (height / DEFAULT_HEIGHT)
    intrinsic_k = np.array(
        [
            [fx, 0.0, width / 2.0],
            [0.0, fy, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Downward-looking optical convention: +X_opt -> -Y_world (right), +Y_opt -> -X_world (back), +Z_opt -> -Z_world (down).
    # det([[0,-1,0],[-1,0,0],[0,0,-1]]) = +1.
    r_down = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    t_world_from_optical = np.eye(4, dtype=np.float64)
    if camera_name == "top":
        t_world_from_optical[:3, :3] = r_down
        t_world_from_optical[:3, 3] = [0.35, 0.0, 0.95]
    elif camera_name in {"left_wrist", "right_wrist"}:
        arm_name = "left" if camera_name == "left_wrist" else "right"
        arm = state.arms[arm_name]
        r_arm = _rotation_from_wxyz(arm.control_pose.quaternion)
        t_world_from_optical[:3, :3] = r_arm @ r_down
        t_world_from_optical[:3, 3] = np.asarray(arm.control_pose.position, dtype=np.float64) + np.array([0.0, 0.0, 0.08])
    else:
        raise ValueError(f"Unknown camera {camera_name!r}")
    return intrinsic_k, t_world_from_optical


def _world_to_top_px(
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    x_range: tuple[float, float] = (-0.05, 0.72),
    y_range: tuple[float, float] = (-0.65, 0.65),
) -> tuple[int, int]:
    # +Y_world maps to left side of image, -Y_world to right; +X_world maps upward.
    u_norm = (y_range[1] - y) / max(1e-6, y_range[1] - y_range[0])
    v_norm = (x_range[1] - x) / max(1e-6, x_range[1] - x_range[0])
    u = int(np.clip(round(u_norm * (width - 1)), 0, width - 1))
    v = int(np.clip(round(28 + v_norm * (height - 34)), 28, height - 6))
    return u, v


def _draw_top_view(
    draw: ImageDraw.ImageDraw,
    state: EnvironmentState,
    *,
    workspace_min: tuple[float, float, float],
    workspace_max: tuple[float, float, float],
    left_base_xyz: tuple[float, float, float],
    right_base_xyz: tuple[float, float, float],
    width: int,
    height: int,
) -> None:
    # Draw workspace boundary rectangle.
    p1 = _world_to_top_px(workspace_max[0], workspace_max[1], width=width, height=height)
    p2 = _world_to_top_px(workspace_min[0], workspace_min[1], width=width, height=height)
    draw.rectangle([p1[0], p1[1], p2[0], p2[1]], fill=(32, 38, 46), outline=(85, 110, 130), width=1)

    # Grid lines at 0.1m intervals.
    for gx in np.arange(0.1, 0.7, 0.1):
        a = _world_to_top_px(float(gx), workspace_max[1], width=width, height=height)
        b = _world_to_top_px(float(gx), workspace_min[1], width=width, height=height)
        draw.line([a, b], fill=(45, 52, 62), width=1)
    for gy in np.arange(-0.5, 0.6, 0.2):
        a = _world_to_top_px(workspace_max[0], float(gy), width=width, height=height)
        b = _world_to_top_px(workspace_min[0], float(gy), width=width, height=height)
        draw.line([a, b], fill=(45, 52, 62), width=1)

    styles = {
        "left": (left_base_xyz, (70, 165, 255), (160, 215, 255)),
        "right": (right_base_xyz, (255, 155, 70), (255, 205, 150)),
    }
    for arm_name, (base_xyz, color, highlight) in styles.items():
        arm = state.arms[arm_name]
        bx, by = _world_to_top_px(base_xyz[0], base_xyz[1], width=width, height=height)
        ex, ey = _world_to_top_px(arm.control_pose.position[0], arm.control_pose.position[1], width=width, height=height)
        # Arm link and base mount.
        draw.line([(bx, by), (ex, ey)], fill=color, width=5)
        draw.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=(120, 130, 140), outline=color)
        # EEF marker scaled slightly with Z height.
        radius = int(6 + np.clip(arm.control_pose.position[2] * 10.0, 1, 7))
        draw.ellipse([ex - radius, ey - radius, ex + radius, ey + radius], fill=color, outline=highlight, width=2)
        # Gripper fingers showing opening [0=closed, 1=open].
        gap = int(3 + round(arm.gripper * 11))
        draw.rectangle([ex - gap - 3, ey - 5, ex - gap, ey + 5], fill=highlight)
        draw.rectangle([ex + gap, ey - 5, ex + gap + 3, ey + 5], fill=highlight)
        draw.text((ex + 10, ey - 8), f"{arm_name[0].upper()} z={arm.control_pose.position[2]:.2f}", fill=highlight)


def _draw_wrist_view(
    draw: ImageDraw.ImageDraw,
    camera_name: str,
    state: EnvironmentState,
    *,
    width: int,
    height: int,
) -> None:
    arm_name = "left" if camera_name == "left_wrist" else "right"
    arm = state.arms[arm_name]
    accent = (70, 165, 255) if arm_name == "left" else (255, 155, 70)
    x, y, z = arm.control_pose.position

    # Shift grid relative to arm XY to create a realistic viewpoint change as the arm moves.
    cx, cy = width // 2, height // 2 + 10
    step_px = 36
    shift_u = int((-y * 200.0) % step_px)
    shift_v = int((-x * 200.0) % step_px)
    for u in range(shift_u, width, step_px):
        draw.line([(u, 26), (u, height)], fill=(38, 45, 54), width=1)
    for v in range(26 + shift_v, height, step_px):
        draw.line([(0, v), (width, v)], fill=(38, 45, 54), width=1)

    # Center crosshair reticle.
    draw.line([(cx - 14, cy), (cx + 14, cy)], fill=(100, 115, 130), width=1)
    draw.line([(cx, cy - 14), (cx, cy + 14)], fill=(100, 115, 130), width=1)

    # Two gripper jaw bars reflecting normalized opening [0, 1].
    half_gap = int(6 + round(arm.gripper * 44))
    jaw_w = 12
    jaw_h = int(42 + np.clip((0.5 - z) * 40.0, 0, 28))
    draw.rectangle([cx - half_gap - jaw_w, cy - jaw_h // 2, cx - half_gap, cy + jaw_h // 2], fill=accent, outline=(235, 240, 245))
    draw.rectangle([cx + half_gap, cy - jaw_h // 2, cx + half_gap + jaw_w, cy + jaw_h // 2], fill=accent, outline=(235, 240, 245))


def render_camera_frame(
    camera_name: str,
    state: EnvironmentState,
    *,
    workspace_min: tuple[float, float, float],
    workspace_max: tuple[float, float, float],
    left_base_xyz: tuple[float, float, float],
    right_base_xyz: tuple[float, float, float],
    fault_banner: str | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> CameraFrame:
    """Render a synthetic calibrated RGB CameraFrame (no depth) from the current state."""
    image = Image.new("RGB", (width, height), color=(22, 26, 32))
    draw = ImageDraw.Draw(image)

    if camera_name == "top":
        _draw_top_view(
            draw,
            state,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            left_base_xyz=left_base_xyz,
            right_base_xyz=right_base_xyz,
            width=width,
            height=height,
        )
        left = state.arms["left"]
        right = state.arms["right"]
        header = (
            f"TOP s={state.native_steps} "
            f"L({left.control_pose.position[0]:.2f},{left.control_pose.position[1]:.2f},{left.control_pose.position[2]:.2f},g={left.gripper:.2f}) "
            f"R({right.control_pose.position[0]:.2f},{right.control_pose.position[1]:.2f},{right.control_pose.position[2]:.2f},g={right.gripper:.2f})"
        )
    elif camera_name in {"left_wrist", "right_wrist"}:
        _draw_wrist_view(draw, camera_name, state, width=width, height=height)
        arm = state.arms["left" if camera_name == "left_wrist" else "right"]
        header = (
            f"{camera_name.upper()} s={state.native_steps} "
            f"xyz=({arm.control_pose.position[0]:.2f},{arm.control_pose.position[1]:.2f},{arm.control_pose.position[2]:.2f}) "
            f"g={arm.gripper:.2f}"
        )
    else:
        raise ValueError(f"Unknown camera {camera_name!r}")

    draw.rectangle([0, 0, width - 1, 22], fill=(12, 14, 18))
    draw.text((6, 5), header[:54], fill=(225, 232, 240))
    if fault_banner:
        draw.rectangle([0, height - 22, width - 1, height - 1], fill=(165, 35, 35))
        draw.text((8, height - 17), fault_banner[:50], fill=(255, 245, 245))

    intrinsic_k, t_world_from_optical = camera_calibration(camera_name, state, width=width, height=height)
    rgb = np.asarray(image, dtype=np.uint8)
    return CameraFrame(
        rgb=rgb,
        depth_m=None,
        intrinsic_K=intrinsic_k,
        T_world_from_optical=t_world_from_optical,
        calibration={"camera_name": camera_name, "data_origin": "fake", "model": "pinhole"},
    )
