"""Procedural MjSpec scene builder for the dual-arm Dobot X-Trainer."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..environment.calibration import (
    DEFAULT_LEFT_GRIPPER_MOUNT_QUAT,
    DEFAULT_RIGHT_GRIPPER_MOUNT_QUAT,
    HANDEYE_CALIBRATION_PATH,
    XTrainerCalibrationManifest,
    load_calibration_manifest,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MESHES_DIR = ASSETS_DIR / "meshes"
CAD_GEOM_PATH = ASSETS_DIR / "xtrainer_cad_geometry.json"


def _load_cad_geometry() -> dict[str, Any]:
    if CAD_GEOM_PATH.is_file():
        return json.loads(CAD_GEOM_PATH.read_text(encoding="utf-8"))
    return {}


CAD_GEOMETRY: dict[str, Any] = _load_cad_geometry()

NOVA2_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-6.28, 6.28),
    (-3.14, 3.14),
    (-2.79, 2.79),
    (-6.28, 6.28),
    (-6.28, 6.28),
    (-6.28, 6.28),
)

GRIPPER_HALF_STROKE_M = 0.0475
GRIPPER_MAX_OPENING_M = 2.0 * GRIPPER_HALF_STROKE_M  # 0.095 m max opening across parallel jaws
NOMINAL_TCP_OFFSET_M = float(
    CAD_GEOMETRY.get("gripper", {}).get("nominal_tcp_offset_m", 0.187)
)
FLANGE_TO_TIP_M = float(
    CAD_GEOMETRY.get("gripper", {}).get("flange_to_tip_m", 0.202)
)
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
CAMERA_FOVY_DEG = 58.0  # RealSense D405 vertical FOV (~58 deg at 640x480)

DEFAULT_LEFT_MOUNT = tuple(CAD_GEOMETRY.get("mounts", {}).get("left", (0.05, 0.53, -0.04)))
DEFAULT_RIGHT_MOUNT = tuple(CAD_GEOMETRY.get("mounts", {}).get("right", (0.05, -0.53, -0.04)))
# CAD base orientations: left arm y=+0.53 (yaw=0), right arm y=-0.53 (yaw=pi),
# matching XTRAINER_RESET_POSE (-1.57, 0, -1.57, 0, 1.57, 1.57 | +1.57, 0, +1.57, 0, -1.57, -1.57).
DEFAULT_LEFT_MOUNT_QUAT = (1.0, 0.0, 0.0, 0.0)
DEFAULT_RIGHT_MOUNT_QUAT = (0.0, 0.0, 0.0, 1.0)

# Mirror-symmetric initial posture matching real hardware XTRAINER_RESET_POSE branch:
# hovering symmetrically over the left/right EVA mat (left=[0.04,+0.22,0.23], right=[0.04,-0.22,0.23])
# with both wrist D405 cameras facing symmetrically inward toward the workspace center.
DEFAULT_LEFT_HOME = (-1.21559, 0.19024, -1.55216, -0.20887, 1.57088, 1.92593)
DEFAULT_RIGHT_HOME = (1.21559, -0.19024, 1.55216, 0.20887, -1.57088, -1.92593)
# Exact reset joint posture from X-Trainer-Pi05-Lerobot/deploy/xtrainer/real/constants.py.
RESET_LEFT_HOME = (-1.57, 0.0, -1.57, 0.0, 1.57, 1.57)
RESET_RIGHT_HOME = (1.57, 0.0, 1.57, 0.0, -1.57, -1.57)

# Physical wrist cable-protection soft limit around XTRAINER_RESET_POSE:
# External RealSense D405 USB-C and Feetech gripper servo cables routed over Link5/Link6
# restrict safe wrist rotation to +/-110 deg (+/-1.92 rad) from reset neutral.
WRIST_J6_CABLE_MAX_OFFSET_RAD = 1.92
XTRAINER_ARM_JOINT_LIMITS: dict[str, tuple[tuple[float, float], ...]] = {
    "left": (
        *NOVA2_JOINT_LIMITS[:5],
        (round(RESET_LEFT_HOME[5] - WRIST_J6_CABLE_MAX_OFFSET_RAD, 4), round(RESET_LEFT_HOME[5] + WRIST_J6_CABLE_MAX_OFFSET_RAD, 4)),
    ),
    "right": (
        *NOVA2_JOINT_LIMITS[:5],
        (round(RESET_RIGHT_HOME[5] - WRIST_J6_CABLE_MAX_OFFSET_RAD, 4), round(RESET_RIGHT_HOME[5] + WRIST_J6_CABLE_MAX_OFFSET_RAD, 4)),
    ),
}

DEFAULT_STATIC_COLLIDERS: tuple[dict[str, Any], ...] = (
    {"name": "gantry_crossbar", "pos": [-0.46, 0.0, 1.085], "half_size": [0.02, 0.66, 0.02]},
    {"name": "gantry_post_left", "pos": [-0.46, 0.68, 0.59], "half_size": [0.02, 0.02, 0.60]},
    {"name": "gantry_post_right", "pos": [-0.46, -0.68, 0.59], "half_size": [0.02, 0.02, 0.60]},
    {"name": "gantry_base_left", "pos": [-0.385, 0.68, -0.03], "half_size": [0.16, 0.02, 0.02]},
    {"name": "gantry_base_right", "pos": [-0.385, -0.68, -0.03], "half_size": [0.16, 0.02, 0.02]},
    {"name": "control_box", "pos": [-0.2712, -0.8757, 0.0692], "half_size": [0.1857, 0.09, 0.1732]},
)


@dataclass(frozen=True)
class TaskPresetSpec:
    name: str
    target_object: str
    distractor_objects: tuple[str, ...]
    target_zone_center_xy: tuple[float, float]
    target_zone_half_size_xy: tuple[float, float]
    object_half_height_m: float
    default_instruction: str
    objects: tuple[dict[str, Any], ...]
    zones: tuple[dict[str, Any], ...]
    goals: tuple[dict[str, Any], ...] = ()
    obstacles: tuple[dict[str, Any], ...] = ()
    fixtures: tuple[dict[str, Any], ...] = ()


TASK_PRESETS: dict[str, TaskPresetSpec] = {
    "pick_place_red_cube": TaskPresetSpec(
        name="pick_place_red_cube",
        target_object="red_cube",
        distractor_objects=("blue_cube",),
        target_zone_center_xy=(0.04, -0.01),
        target_zone_half_size_xy=(0.075, 0.075),
        object_half_height_m=0.025,
        default_instruction=(
            "Pick up the red cube on the left side of the tabletop and place it inside "
            "the green target square, then release it and withdraw the arm."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.04, 0.16, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.08,
            },
            {
                "name": "blue_cube",
                "pos": [0.08, -0.18, 0.024],
                "size": [0.024, 0.024, 0.024],
                "rgba": [0.14, 0.36, 0.88, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(
            {
                "name": "green_target_zone",
                "pos": [0.04, -0.01, 0.001],
                "size": [0.075, 0.075, 0.001],
                "rgba": [0.14, 0.72, 0.28, 1.0],
            },
        ),
    ),
    "dual_arm_sort": TaskPresetSpec(
        name="dual_arm_sort",
        target_object="red_cube",
        distractor_objects=("blue_cube",),
        target_zone_center_xy=(0.04, 0.0),
        target_zone_half_size_xy=(0.08, 0.08),
        object_half_height_m=0.025,
        default_instruction=(
            "Pick up the red cube on the left and place it inside the green target square "
            "at the center of the table, avoiding the blue cube."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.04, 0.20, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.08,
            },
            {
                "name": "blue_cube",
                "pos": [0.04, -0.20, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.14, 0.36, 0.88, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(
            {
                "name": "green_target_zone",
                "pos": [0.04, 0.0, 0.001],
                "size": [0.08, 0.08, 0.001],
                "rgba": [0.14, 0.72, 0.28, 1.0],
            },
        ),
    ),
    "dual_arm_bimanual_sort": TaskPresetSpec(
        name="dual_arm_bimanual_sort",
        target_object="red_cube",
        distractor_objects=(),
        target_zone_center_xy=(0.04, 0.07),
        target_zone_half_size_xy=(0.065, 0.065),
        object_half_height_m=0.025,
        default_instruction=(
            "Sort both cubes using both arms: pick up the red cube on the left and place it "
            "inside the red-tinted target square on the left-center, and pick up the blue cube "
            "on the right and place it inside the blue-tinted target square on the right-center. "
            "Release both cubes and withdraw both arms."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.04, 0.21, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.08,
            },
            {
                "name": "blue_cube",
                "pos": [0.04, -0.21, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.14, 0.36, 0.88, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(
            {
                "name": "red_target_zone",
                "pos": [0.04, 0.07, 0.001],
                "size": [0.065, 0.065, 0.001],
                "rgba": [0.82, 0.28, 0.24, 1.0],
            },
            {
                "name": "blue_target_zone",
                "pos": [0.04, -0.07, 0.001],
                "size": [0.065, 0.065, 0.001],
                "rgba": [0.22, 0.44, 0.84, 1.0],
            },
        ),
        goals=(
            {
                "type": "zone",
                "object": "red_cube",
                "zone_center_xy": (0.04, 0.07),
                "zone_half_size_xy": (0.065, 0.065),
                "object_half_height_m": 0.025,
                "require_arms": ("left",),
            },
            {
                "type": "zone",
                "object": "blue_cube",
                "zone_center_xy": (0.04, -0.07),
                "zone_half_size_xy": (0.065, 0.065),
                "object_half_height_m": 0.025,
                "require_arms": ("right",),
            },
        ),
    ),
    "dual_arm_handover": TaskPresetSpec(
        name="dual_arm_handover",
        target_object="red_cube",
        distractor_objects=(),
        target_zone_center_xy=(0.04, -0.22),
        target_zone_half_size_xy=(0.075, 0.075),
        object_half_height_m=0.025,
        default_instruction=(
            "Transfer the red cube from the far-left side of the table to the green target square "
            "on the far-right side using both arms (pick with the left arm, stage near the center "
            "or hand over, then pick with the right arm and place inside the green square). "
            "Release the cube and withdraw both arms."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.04, 0.24, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(
            {
                "name": "green_target_zone",
                "pos": [0.04, -0.22, 0.001],
                "size": [0.075, 0.075, 0.001],
                "rgba": [0.14, 0.72, 0.28, 1.0],
            },
        ),
        goals=(
            {
                "type": "zone",
                "object": "red_cube",
                "zone_center_xy": (0.04, -0.22),
                "zone_half_size_xy": (0.075, 0.075),
                "object_half_height_m": 0.025,
                "require_arms": ("left", "right"),
            },
        ),
    ),
    "stack_red_on_blue": TaskPresetSpec(
        name="stack_red_on_blue",
        target_object="red_cube",
        distractor_objects=("blue_cube",),
        target_zone_center_xy=(0.04, 0.01),
        target_zone_half_size_xy=(0.032, 0.032),
        object_half_height_m=0.025,
        default_instruction=(
            "Pick up the red cube on the left and stack it neatly on top of the blue cube near "
            "the center of the table, then release it and withdraw the arm without knocking the stack over."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.04, 0.17, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.08,
            },
            {
                "name": "blue_cube",
                "pos": [0.04, 0.01, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.14, 0.36, 0.88, 1.0],
                "mass": 0.18,
            },
        ),
        zones=(),
        goals=(
            {
                "type": "stack",
                "object": "red_cube",
                "base_object": "blue_cube",
                "xy_tolerance_m": 0.032,
                "z_tolerance_m": 0.015,
                "object_half_height_m": 0.025,
                "base_half_height_m": 0.025,
            },
        ),
    ),
    "obstacle_pick_place": TaskPresetSpec(
        name="obstacle_pick_place",
        target_object="amber_cylinder",
        distractor_objects=(),
        target_zone_center_xy=(0.04, 0.02),
        target_zone_half_size_xy=(0.075, 0.075),
        object_half_height_m=0.030,
        default_instruction=(
            "Pick up the amber cylinder on the left side of the tabletop divider barrier, lift it "
            "cleanly over the barrier without colliding, and place it inside the green target square "
            "on the opposite side. Release it and withdraw the arm."
        ),
        objects=(
            {
                "name": "amber_cylinder",
                "shape": "cylinder",
                "pos": [0.04, 0.23, 0.030],
                "size": [0.022, 0.030],
                "rgba": [0.92, 0.62, 0.12, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(
            {
                "name": "green_target_zone",
                "pos": [0.04, 0.02, 0.001],
                "size": [0.075, 0.075, 0.001],
                "rgba": [0.14, 0.72, 0.28, 1.0],
            },
        ),
        obstacles=(
            {
                "name": "center_barrier",
                "pos": [0.04, 0.13, 0.040],
                "size": [0.11, 0.012, 0.040],
                "rgba": [0.36, 0.39, 0.44, 1.0],
            },
        ),
        goals=(
            {
                "type": "zone",
                "object": "amber_cylinder",
                "zone_center_xy": (0.04, 0.02),
                "zone_half_size_xy": (0.075, 0.075),
                "object_half_height_m": 0.030,
            },
        ),
    ),
    "unscrew_bottle_cap": TaskPresetSpec(
        name="unscrew_bottle_cap",
        target_object="bottle_cap",
        distractor_objects=("water_bottle",),
        target_zone_center_xy=(0.04, -0.17),
        target_zone_half_size_xy=(0.065, 0.065),
        object_half_height_m=0.013,
        default_instruction=(
            "Unscrew the orange cap from the water bottle using both arms: first locate the water "
            "bottle, orange screw cap, and green target square. Approach the lower bottle cylinder "
            "from the front-left (+X/+Y) diagonal angled slightly downward (~25 deg below horizontal, "
            "roll~2.01, pitch~0.0) in two cable-safe steps: stage ~6 cm back with yaw~-0.52 rad "
            "(keeping left J6 well below its +3.49 rad cable limit), then close in around the lower "
            "bottle body with yaw~-0.79 rad and close the left gripper to hold the bottle firmly "
            "against torque. Then grasp the orange screw cap from above (top-down) with the right "
            "arm. Because external wrist camera/gripper cables restrict J6 to +/-110 deg around "
            "reset neutral, unscrew the cap using two re-grasp turns: pre-wind slightly clockwise "
            "(e.g. ~-35 deg from neutral), grasp the cap, twist counter-clockwise ~105-115 deg "
            "(to ~+75-80 deg from neutral while rising ~7 mm along the threads), release the cap, "
            "lift slightly and unwind the right wrist back clockwise to ~-35 deg, descend and "
            "re-grasp the cap, and twist counter-clockwise another ~105 deg while rising ~7 mm "
            "until total cap rotation exceeds 169 deg and threads disengage. Lift the cap cleanly "
            "off the bottle neck and place it inside the green target square on the right side of "
            "the table, then release both the cap and the bottle (retracting the left arm back via "
            "the diagonal staging pose so the bottle stays upright) and withdraw both arms."
        ),
        objects=(
            {
                "name": "water_bottle",
                "kind": "water_bottle",
                "shape": "cylinder",
                "pos": [0.04, 0.00, 0.065],
                "size": [0.032, 0.065],
                "rgba": [0.18, 0.58, 0.92, 1.0],
                "mass": 0.42,
            },
            {
                "name": "bottle_cap",
                "kind": "bottle_cap",
                "attached_to": "water_bottle",
                "shape": "cylinder",
                "pos": [0.04, 0.00, 0.162],
                "size": [0.022, 0.013],
                "rgba": [0.95, 0.36, 0.10, 1.0],
                "mass": 0.045,
                "thread_pitch_m_per_rad": 0.0045,
                "unscrew_threshold_rad": 2.95,
            },
        ),
        zones=(
            {
                "name": "green_target_zone",
                "pos": [0.04, -0.17, 0.001],
                "size": [0.065, 0.065, 0.001],
                "rgba": [0.14, 0.72, 0.28, 1.0],
            },
        ),
        goals=(
            {
                "type": "unscrew_cap",
                "object": "bottle_cap",
                "bottle_object": "water_bottle",
                "zone_center_xy": (0.04, -0.17),
                "zone_half_size_xy": (0.065, 0.065),
                "object_half_height_m": 0.013,
                "unscrew_threshold_rad": 2.95,
            },
        ),
    ),
    "draw_with_pen": TaskPresetSpec(
        name="draw_with_pen",
        target_object="marker_pen",
        distractor_objects=(),
        target_zone_center_xy=(0.04, -0.07),
        target_zone_half_size_xy=(0.10, 0.10),
        object_half_height_m=0.042,
        default_instruction=(
            "Pick up the blue whiteboard marker from the pen holder on the right side of the table "
            "using the right arm (top-down grasp on the white square grip sleeve near z~0.060 m), lift it "
            "cleanly out of the holder, lower the marker tip onto the white drawing board (z_grasp~0.066 m "
            "so the felt tip touches the board at z=0.004 m), and draw a closed triangle connecting "
            "all three colored target dots (red -> green -> blue -> red) so visible blue ink covers "
            "every edge. Lift the pen off the board when finished and release it safely."
        ),
        objects=(
            {
                "name": "marker_pen",
                "kind": "marker_pen",
                "shape": "cylinder",
                "pos": [0.10, -0.22, 0.046],
                "size": [0.011, 0.042],
                "rgba": [0.10, 0.42, 0.94, 1.0],
                "mass": 0.050,
                "fixed_xy": True,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "whiteboard",
                "name": "whiteboard",
                "pos": [0.04, -0.07, 0.002],
                "half_size": [0.105, 0.105, 0.002],
                "vertices_xy": [
                    [0.085, -0.070],
                    [-0.005, -0.115],
                    [-0.005, -0.025],
                ],
                "ink_dot_count": 180,
            },
            {
                "type": "pen_holder",
                "name": "pen_holder",
                "pos": [0.10, -0.22, 0.0],
                "inner_half_xy": 0.0135,
                "wall_thickness": 0.005,
                "wall_height": 0.032,
                "base_thickness": 0.004,
            },
        ),
        goals=(
            {
                "type": "draw_shape",
                "object": "marker_pen",
                "vertices_xy": [
                    [0.085, -0.070],
                    [-0.005, -0.115],
                    [-0.005, -0.025],
                ],
                "vertex_tolerance_m": 0.016,
                "edge_tolerance_m": 0.016,
                "min_edge_coverage": 0.72,
                "min_ink_length_m": 0.20,
                "board_top_z_m": 0.004,
            },
        ),
    ),
    "fit_gears": TaskPresetSpec(
        name="fit_gears",
        target_object="orange_gear",
        distractor_objects=(),
        target_zone_center_xy=(0.04, -0.020),
        target_zone_half_size_xy=(0.045, 0.045),
        object_half_height_m=0.008,
        default_instruction=(
            "Assemble and mesh-test the two interlocking spur gears using both arms: first locate "
            "the loose orange 8-tooth gear on the left side of the table, the empty steel target "
            "shaft ringed in green on the dark gear board, and the blue drive gear mounted next to it. "
            "Grasp the orange gear's raised central collar from above with the left arm, carry it "
            "above the green-ringed target shaft, and lower it straight onto the shaft so its teeth "
            "interleave cleanly with the blue drive gear and it seats flush on the baseplate. Release "
            "and withdraw the left arm. Then grasp the blue drive gear's top knob with the right arm "
            "and twist it smoothly (~65-80 deg, staying within J6 +/-110 deg cable limits) so the "
            "meshed teeth physically spin the seated orange gear to verify proper mesh alignment, "
            "then release and withdraw both arms."
        ),
        objects=(
            {
                "name": "orange_gear",
                "kind": "spur_gear",
                "shape": "cylinder",
                "pos": [0.04, 0.13, 0.0085],
                "size": [0.042, 0.008],
                "rgba": [0.95, 0.44, 0.10, 1.0],
                "mass": 0.085,
                "num_teeth": 8,
                "tooth_phase_rad": math.pi / 8.0,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "gear_board",
                "name": "gear_board",
                "pos": [0.04, -0.056, 0.006],
                "half_size": [0.095, 0.105, 0.006],
                "drive_shaft_xy": [0.04, -0.092],
                "target_shaft_xy": [0.04, -0.020],
                "board_top_z": 0.012,
                "shaft_radius": 0.0060,
                "num_teeth": 8,
            },
        ),
        goals=(
            {
                "type": "fit_and_mesh_gears",
                "object": "orange_gear",
                "drive_gear_body": "drive_gear",
                "drive_gear_joint": "drive_gear_spin",
                "target_shaft_xy": [0.04, -0.020],
                "board_top_z_m": 0.012,
                "gear_half_height_m": 0.008,
                "seat_xy_tolerance_m": 0.008,
                "seat_z_tolerance_m": 0.007,
                "min_drive_spin_rad": 0.60,
                "min_driven_spin_rad": 0.42,
            },
        ),
    ),
    "solve_rubiks_cube": TaskPresetSpec(
        name="solve_rubiks_cube",
        target_object="rubiks_cube",
        distractor_objects=(),
        target_zone_center_xy=(0.04, 0.00),
        target_zone_half_size_xy=(0.09, 0.09),
        object_half_height_m=0.030,
        default_instruction=(
            "Solve the scrambled 60 mm 3x3 Rubik's Cube on the center display pedestal using both arms: the "
            "top white layer (U) is rotated +90 deg and the bottom yellow layer (D) is rotated -90 deg "
            "relative to the middle band (Red/Blue/Orange/Green). First hold the lower cube layers "
            "steady from the front-left diagonal (x~0.058, y~0.018, z~0.042 m, roll~1.82, yaw~-0.79) with "
            "the left arm while grasping the top U-layer (z~0.086 m) from above with the right arm and "
            "twisting it -90 deg (within J6 +/-110 deg cable limits) so all upper side colors align with "
            "the middle band. Then release the right arm, lift and flip the cube 180 deg upside down in "
            "mid-air (handing off to the right arm to place the yellow D-layer on top back on the pedestal), "
            "stabilize the lower band with the left arm again, and twist the yellow layer with the "
            "right arm by 90 deg until every face of the cube is a uniform solid color. Release the "
            "cube resting cleanly on the pedestal/table and withdraw both arms."
        ),
        objects=(
            {
                "name": "rubiks_cube",
                "kind": "rubiks_cube",
                "shape": "box",
                "pos": [0.04, 0.00, 0.0605],
                "quat": [math.cos(math.pi / 8.0), 0.0, 0.0, math.sin(math.pi / 8.0)],
                "size": [0.030, 0.030, 0.030],
                "rgba": [0.08, 0.08, 0.09, 1.0],
                "mass": 0.30,
                "initial_u_spin_rad": math.pi / 2.0,
                "initial_d_spin_rad": -math.pi / 2.0,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "rubiks_pad",
                "name": "rubiks_pad",
                "pos": [0.04, 0.00, 0.015],
                "radius": 0.025,
                "half_height": 0.015,
            },
        ),
        goals=(
            {
                "type": "solve_rubiks_cube",
                "object": "rubiks_cube",
                "u_joint": "rubiks_cube_u_spin",
                "d_joint": "rubiks_cube_d_spin",
                "angle_tolerance_rad": 0.22,
                "object_half_height_m": 0.030,
                "pad_top_z_m": 0.030,
            },
        ),
    ),
    "bin_drop_cuboid": TaskPresetSpec(
        name="bin_drop_cuboid",
        target_object="blue_cuboid",
        distractor_objects=("red_cube",),
        target_zone_center_xy=(0.05, -0.04),
        target_zone_half_size_xy=(0.065, 0.065),
        object_half_height_m=0.018,
        default_instruction=(
            "Pick up the rotated blue cuboid and place it inside the light blue storage bin without "
            "colliding with the bin walls or the red distractor cube, then release it and withdraw the arm."
        ),
        objects=(
            {
                "name": "blue_cuboid",
                "kind": "labeled_cuboid",
                "shape": "box",
                "pos": [0.04, 0.17, 0.018],
                "quat": [math.cos(math.radians(17.5)), 0.0, 0.0, math.sin(math.radians(17.5))],
                "size": [0.045, 0.018, 0.018],
                "rgba": [0.10, 0.34, 0.88, 1.0],
                "mass": 0.09,
            },
            {
                "name": "red_cube",
                "pos": [0.09, -0.20, 0.022],
                "size": [0.022, 0.022, 0.022],
                "rgba": [0.88, 0.16, 0.16, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "storage_bin",
                "name": "light_blue_bin",
                "pos": [0.05, -0.04, 0.0],
                "inner_half_xy": [0.068, 0.068],
                "wall_thickness": 0.006,
                "wall_height": 0.044,
                "floor_thickness": 0.006,
                "wall_rgba": [0.42, 0.74, 0.96, 1.0],
                "floor_rgba": [0.76, 0.90, 0.99, 1.0],
            },
        ),
        goals=(
            {
                "type": "zone",
                "object": "blue_cuboid",
                "zone_center_xy": (0.05, -0.04),
                "zone_half_size_xy": (0.065, 0.065),
                "object_half_height_m": 0.018,
                "floor_z_m": 0.006,
                "min_lift_z_m": 0.065,
            },
        ),
    ),
    "pour_cup_to_bowl": TaskPresetSpec(
        name="pour_cup_to_bowl",
        target_object="pouring_cup",
        distractor_objects=(),
        target_zone_center_xy=(0.04, -0.10),
        target_zone_half_size_xy=(0.062, 0.062),
        object_half_height_m=0.038,
        default_instruction=(
            "Pick up the yellow mug containing the red beads by its orange side handle (or side wall, "
            "keeping the top opening clear), carry it over the green bowl, smoothly tilt the mug "
            "(staying within wrist cable limits) to pour the red beads into the bowl, then place the "
            "mug upright back on the tabletop and withdraw the arm."
        ),
        objects=(
            {
                "name": "pouring_cup",
                "kind": "pouring_cup",
                "shape": "cylinder",
                "pos": [0.04, 0.15, 0.038],
                "size": [0.031, 0.038],
                "rgba": [0.95, 0.78, 0.14, 1.0],
                "mass": 0.075,
            },
            {
                "name": "bead_0",
                "shape": "sphere",
                "attached_to": "pouring_cup",
                "pos": [0.029, 0.15, 0.020],
                "size": [0.0095],
                "rgba": [0.92, 0.16, 0.16, 1.0],
                "mass": 0.008,
            },
            {
                "name": "bead_1",
                "shape": "sphere",
                "attached_to": "pouring_cup",
                "pos": [0.051, 0.15, 0.020],
                "size": [0.0095],
                "rgba": [0.96, 0.34, 0.12, 1.0],
                "mass": 0.008,
            },
            {
                "name": "bead_2",
                "shape": "sphere",
                "attached_to": "pouring_cup",
                "pos": [0.04, 0.139, 0.038],
                "size": [0.0095],
                "rgba": [0.88, 0.12, 0.24, 1.0],
                "mass": 0.008,
            },
            {
                "name": "bead_3",
                "shape": "sphere",
                "attached_to": "pouring_cup",
                "pos": [0.04, 0.161, 0.038],
                "size": [0.0095],
                "rgba": [0.94, 0.22, 0.14, 1.0],
                "mass": 0.008,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "receiving_bowl",
                "name": "green_bowl",
                "pos": [0.04, -0.10, 0.0],
                "inner_radius": 0.070,
                "wall_thickness": 0.006,
                "wall_height": 0.052,
                "floor_thickness": 0.006,
                "rgba": [0.16, 0.72, 0.34, 1.0],
            },
        ),
        goals=(
            {
                "type": "pour_into_bowl",
                "object": "pouring_cup",
                "bead_objects": ("bead_0", "bead_1", "bead_2", "bead_3"),
                "bowl_center_xy": (0.04, -0.10),
                "bowl_inner_radius_m": 0.070,
                "min_beads_in_bowl": 3,
                "cup_upright_min_z": 0.88,
            },
        ),
    ),
    "drawer_store_cube": TaskPresetSpec(
        name="drawer_store_cube",
        target_object="red_cube",
        distractor_objects=(),
        target_zone_center_xy=(-0.06, -0.05),
        target_zone_half_size_xy=(0.056, 0.054),
        object_half_height_m=0.018,
        default_instruction=(
            "Pull open the tabletop sliding drawer along +X using its protruding orange front handle, "
            "pick up the red cube and place it inside the open drawer, then push the drawer closed "
            "again and withdraw both arms."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.08, 0.16, 0.018],
                "size": [0.018, 0.018, 0.018],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.06,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "drawer_cabinet",
                "name": "drawer_cabinet",
                "pos": [-0.06, -0.05, 0.0],
                "slide_range": [0.0, 0.125],
            },
        ),
        goals=(
            {
                "type": "drawer_store",
                "object": "red_cube",
                "drawer_joint": "drawer_slide",
                "drawer_body": "drawer_tray",
                "min_open_m": 0.070,
                "max_closed_m": 0.035,
                "cavity_half_xy": (0.056, 0.054),
            },
        ),
    ),
    "peg_in_hole_insert": TaskPresetSpec(
        name="peg_in_hole_insert",
        target_object="insert_peg",
        distractor_objects=(),
        target_zone_center_xy=(0.04, -0.10),
        target_zone_half_size_xy=(0.012, 0.012),
        object_half_height_m=0.036,
        default_instruction=(
            "Pick up the upright amber cylindrical peg, align it accurately over the cyan-rimmed "
            "circular socket hole in the dark pedestal block, insert it smoothly straight down into "
            "the hole until seated, then release it and withdraw the arm."
        ),
        objects=(
            {
                "name": "insert_peg",
                "kind": "insert_peg",
                "shape": "cylinder",
                "pos": [0.04, 0.16, 0.036],
                "size": [0.0145, 0.036],
                "rgba": [0.95, 0.62, 0.10, 1.0],
                "mass": 0.09,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "peg_socket_block",
                "name": "peg_socket_block",
                "pos": [0.04, -0.10, 0.0],
                "bore_radius": 0.0205,
                "block_half_xy": 0.055,
                "block_height": 0.042,
                "floor_thickness": 0.008,
            },
        ),
        goals=(
            {
                "type": "peg_in_hole",
                "object": "insert_peg",
                "socket_center_xy": (0.04, -0.10),
                "socket_floor_z_m": 0.008,
                "peg_half_height_m": 0.036,
                "xy_tolerance_m": 0.009,
                "z_tolerance_m": 0.009,
                "min_up_z": 0.95,
            },
        ),
    ),
    "cluttered_table_tidy": TaskPresetSpec(
        name="cluttered_table_tidy",
        target_object="red_cube",
        distractor_objects=(),
        target_zone_center_xy=(-0.08, 0.0),
        target_zone_half_size_xy=(0.075, 0.120),
        object_half_height_m=0.022,
        default_instruction=(
            "Tidy the cluttered tabletop using both arms: pick up the red cube, the green cylindrical "
            "can, and the rotated yellow bar, and place all three cleanly inside the teal-lined "
            "organizer tray without collisions, then release and withdraw both arms."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.09, 0.17, 0.022],
                "size": [0.022, 0.022, 0.022],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.07,
            },
            {
                "name": "green_can",
                "shape": "cylinder",
                "pos": [0.12, 0.01, 0.030],
                "size": [0.019, 0.030],
                "rgba": [0.14, 0.74, 0.30, 1.0],
                "mass": 0.07,
            },
            {
                "name": "yellow_bar",
                "kind": "labeled_cuboid",
                "shape": "box",
                "pos": [0.09, -0.17, 0.017],
                "quat": [math.cos(math.radians(-15.0)), 0.0, 0.0, math.sin(math.radians(-15.0))],
                "size": [0.040, 0.017, 0.017],
                "rgba": [0.95, 0.78, 0.10, 1.0],
                "mass": 0.07,
            },
        ),
        zones=(),
        fixtures=(
            {
                "type": "storage_bin",
                "name": "organizer_tray",
                "pos": [-0.08, 0.0, 0.0],
                "inner_half_xy": [0.075, 0.120],
                "wall_thickness": 0.006,
                "wall_height": 0.032,
                "floor_thickness": 0.006,
                "wall_rgba": [0.72, 0.76, 0.80, 1.0],
                "floor_rgba": [0.22, 0.62, 0.64, 1.0],
            },
        ),
        goals=(
            {
                "type": "zone",
                "object": "red_cube",
                "zone_center_xy": (-0.08, 0.0),
                "zone_half_size_xy": (0.075, 0.120),
                "object_half_height_m": 0.022,
                "floor_z_m": 0.006,
                "min_lift_z_m": 0.055,
            },
            {
                "type": "zone",
                "object": "green_can",
                "zone_center_xy": (-0.08, 0.0),
                "zone_half_size_xy": (0.075, 0.120),
                "object_half_height_m": 0.030,
                "floor_z_m": 0.006,
                "min_lift_z_m": 0.060,
            },
            {
                "type": "zone",
                "object": "yellow_bar",
                "zone_center_xy": (-0.08, 0.0),
                "zone_half_size_xy": (0.075, 0.120),
                "object_half_height_m": 0.017,
                "floor_z_m": 0.006,
                "min_lift_z_m": 0.050,
            },
        ),
    ),
}


def look_at_quat_wxyz(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> list[float]:
    """Return MuJoCo camera orientation (wxyz) where camera looks along local -Z with +X right, +Y up."""
    eye_v = np.asarray(eye, dtype=np.float64)
    target_v = np.asarray(target, dtype=np.float64)
    up_v = np.array([0.0, 0.0, 1.0] if up is None else up, dtype=np.float64)

    forward = target_v - eye_v
    forward /= np.linalg.norm(forward)
    if abs(float(np.dot(forward, up_v))) > 0.98:
        up_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(forward, up_v)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    cam_up /= np.linalg.norm(cam_up)

    rot = np.column_stack([right, cam_up, -forward])
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.reshape(-1))
    return quat.tolist()


def mujoco_camera_pose_from_optical(t_parent_from_optical: np.ndarray) -> tuple[list[float], list[float]]:
    """Convert 4x4 OpenCV optical transform (+X right, +Y down, +Z fwd) to MuJoCo camera (pos, quat_wxyz)."""
    t = np.asarray(t_parent_from_optical, dtype=np.float64)
    r_mj = t[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, r_mj.reshape(-1))
    return t[:3, 3].tolist(), quat.tolist()


def _apply_calibrated_camera_intrinsics(cam: Any, cal_cam: Any) -> None:
    """Configure MuJoCo camera resolution/focal_pixel/principal_pixel from manifest intrinsic_K."""
    k = cal_cam.intrinsic_array()
    height, width = int(cal_cam.height), int(cal_cam.width)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    cam.resolution = [width, height]
    cam.sensor_size = [width * 1e-5, height * 1e-5]
    cam.focal_pixel = [fx, fy]
    cam.principal_pixel = [0.5 * (width - 1.0) - cx, 0.5 * (height - 1.0) - cy]


def _add_nova2_arm_subtree(
    spec: mujoco.MjSpec,
    parent_frame: mujoco.MjsFrame,
    prefix: str,
    mesh_names: dict[str, str],
    *,
    nominal_tcp_offset_m: float = NOMINAL_TCP_OFFSET_M,
    flange_to_tip_m: float = FLANGE_TO_TIP_M,
    wrist_camera_optical_in_link6: np.ndarray | None = None,
    wrist_camera_calibration: Any | None = None,
) -> dict[str, str]:
    """Build a single Dobot Nova 2 arm + CAD slave parallel-jaw gripper on parent_frame."""
    arm_key = "left" if prefix.startswith("left") else "right"
    arm_limits = XTRAINER_ARM_JOINT_LIMITS[arm_key]
    # Exact ROS2 V4 / nova2.xml link tree, with base_link flush (z=0) on mounting plate.
    links_spec = [
        {
            "body": f"{prefix}base_link",
            "pos": [0.0, 0.0, 0.0],
            "quat": None,
            "joint": None,
            "mesh": mesh_names["base_link"],
            "col_pos": [0.0, 0.0, 0.0673975],
            "col_size": [0.06, 0.06, 0.0674028],
            "mass": 1.8,
        },
        {
            "body": f"{prefix}Link1",
            "pos": [0.0, 0.0, 0.2234],
            "quat": None,
            "joint": f"{prefix}j1",
            "range": list(arm_limits[0]),
            "armature": 0.12,
            "damping": 8.0,
            "mesh": mesh_names["Link1"],
            "col_pos": [-5e-8, -0.0164795, -0.0217965],
            "col_size": [0.0444859, 0.0611205, 0.0663035],
            "mass": 1.6,
        },
        {
            "body": f"{prefix}Link2",
            "pos": [0.0, 0.0, 0.0],
            "quat": [0.49999816, 0.5, 0.5, -0.50000184],
            "joint": f"{prefix}j2",
            "range": list(arm_limits[1]),
            "armature": 0.12,
            "damping": 8.0,
            "mesh": mesh_names["Link2"],
            "col_pos": [-0.1379234, 0.0, 0.0892484],
            "col_size": [0.1833415, 0.0449987, 0.0647483],
            "mass": 2.2,
        },
        {
            "body": f"{prefix}Link3",
            "pos": [-0.28, 0.0, 0.0],
            "quat": None,
            "joint": f"{prefix}j3",
            "range": list(arm_limits[2]),
            "armature": 0.10,
            "damping": 6.0,
            "mesh": mesh_names["Link3"],
            "col_pos": [-0.1100069, 0.0, 0.0159088],
            "col_size": [0.1508677, 0.04099997, 0.0585913],
            "mass": 1.7,
        },
        {
            "body": f"{prefix}Link4",
            "pos": [-0.22501, 0.0, 0.1175],
            "quat": [0.70710548, 0.0, 0.0, -0.70710808],
            "joint": f"{prefix}j4",
            "range": list(arm_limits[3]),
            "armature": 0.06,
            "damping": 4.0,
            "mesh": mesh_names["Link4"],
            "col_pos": [-4e-7, -0.0207461, -0.0182461],
            "col_size": [0.0355001, 0.05575, 0.0532499],
            "mass": 0.9,
        },
        {
            "body": f"{prefix}Link5",
            "pos": [0.0, -0.12, 0.0],
            "quat": [0.70710548, 0.70710808, 0.0, 0.0],
            "joint": f"{prefix}j5",
            "range": list(arm_limits[4]),
            "armature": 0.06,
            "damping": 4.0,
            "mesh": mesh_names["Link5"],
            "col_pos": [3e-7, 0.0013631, -0.0103160],
            "col_size": [0.0357698, 0.0631409, 0.0456893],
            "mass": 0.8,
        },
        {
            "body": f"{prefix}Link6",
            "pos": [0.0, 0.088004, 0.0],
            "quat": [0.70710548, -0.70710808, 0.0, 0.0],
            "joint": f"{prefix}j6",
            "range": list(arm_limits[5]),
            "armature": 0.05,
            "damping": 3.0,
            "mesh": mesh_names["Link6"],
            "col_pos": [-5e-7, 0.0, -0.018],
            "col_size": [0.035, 0.035, 0.018],
            "mass": 0.5,
        },
    ]

    parent: Any = parent_frame
    bodies: list[str] = []
    joint_names: list[str] = []

    for idx, entry in enumerate(links_spec):
        kwargs: dict[str, Any] = {"name": entry["body"], "pos": entry["pos"]}
        if entry["quat"] is not None:
            kwargs["quat"] = entry["quat"]
        body = parent.add_body(**kwargs)
        bodies.append(entry["body"])

        if entry["joint"] is not None:
            body.add_joint(
                name=entry["joint"],
                type=mujoco.mjtJoint.mjJNT_HINGE,
                axis=[0.0, 0.0, 1.0],
                range=entry["range"],
                armature=entry["armature"],
                damping=entry["damping"],
            )
            joint_names.append(entry["joint"])
            kp = 1800.0 if idx <= 3 else 900.0
            fmax = 180.0 if idx <= 3 else 100.0
            act = spec.add_actuator(
                name=f"{entry['joint']}_servo",
                target=entry["joint"],
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
            )
            act.set_to_position(kp=kp, dampratio=1.0)
            act.ctrllimited = True
            act.ctrlrange = entry["range"]
            act.forcelimited = True
            act.forcerange = [-fmax, fmax]

        # Official STL visual mesh (group 2, non-colliding, mass=0).
        body.add_geom(
            name=f"{entry['body']}_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=entry["mesh"],
            material="nova_pearl",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
        # Collision proxy box (group 3, toggleable debug, owns link mass).
        body.add_geom(
            name=f"{entry['body']}_collision",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=entry["col_pos"],
            size=entry["col_size"],
            rgba=[0.2, 0.7, 0.9, 0.25],
            contype=1,
            conaffinity=1,
            group=3,
            mass=entry["mass"],
        )
        parent = body

    # Link6 holds wrist D405 camera and CAD slave parallel-jaw gripper assembly.
    # Real hardware bolts the gripper flange rotated Rz(+90 deg) on left_Link6 and Rz(-90 deg) on right_Link6,
    # matching x_trainer.urdf L1_6 / L2_6 and real hand-eye calibrations.
    link6 = parent
    gripper_mount_quat = (
        list(DEFAULT_LEFT_GRIPPER_MOUNT_QUAT) if prefix == "left_" else list(DEFAULT_RIGHT_GRIPPER_MOUNT_QUAT)
    )
    mount = link6.add_body(name=f"{prefix}gripper_mount", pos=[0.0, 0.0, 0.0], quat=gripper_mount_quat)

    wrist_cfg = CAD_GEOMETRY.get("wrist_camera", {})
    cam_pos = np.array(wrist_cfg.get("pos_in_link6", [-0.003, 0.0863, 0.04022]), dtype=np.float64)
    if wrist_camera_optical_in_link6 is not None:
        cal_pos, cal_quat = mujoco_camera_pose_from_optical(wrist_camera_optical_in_link6)
        cam = link6.add_camera(
            name=f"{prefix}wrist",
            pos=cal_pos,
            quat=cal_quat,
        )
        if wrist_camera_calibration is not None:
            _apply_calibrated_camera_intrinsics(cam, wrist_camera_calibration)
        else:
            cam.fovy = CAMERA_FOVY_DEG
    else:
        cam_fwd = np.array(wrist_cfg.get("forward_in_link6", [0.0, -0.01898, 0.99982]), dtype=np.float64)
        cam_up = np.array(wrist_cfg.get("up_in_link6", [0.0, -0.99982, -0.01898]), dtype=np.float64)
        cam_quat = look_at_quat_wxyz(cam_pos, cam_pos + 0.20 * cam_fwd, up=cam_up)
        mount.add_camera(
            name=f"{prefix}wrist",
            pos=cam_pos.tolist(),
            quat=cam_quat,
            fovy=CAMERA_FOVY_DEG,
        )

    # Parallel-jaw gripper mounted flush with Link6 flange (z=0), using CAD STL when present.
    if "gripper_body" in mesh_names:
        mount.add_geom(
            name=f"{prefix}gripper_body_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_names["gripper_body"],
            material="gripper_dark",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
    else:
        mount.add_geom(
            name=f"{prefix}gripper_stem_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.026],
            size=[0.034, 0.026],
            material="gripper_dark",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
        mount.add_geom(
            name=f"{prefix}gripper_palm_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.076],
            size=[0.078, 0.036, 0.026],
            material="gripper_dark",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
        mount.add_geom(
            name=f"{prefix}wrist_cam_bracket_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.5 * float(cam_pos[1]), float(cam_pos[2])],
            size=[0.012, 0.5 * abs(float(cam_pos[1])), 0.006],
            material="gripper_dark",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
        mount.add_geom(
            name=f"{prefix}wrist_cam_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=cam_pos.tolist(),
            size=[0.021, 0.021, 0.012],
            material="gripper_dark",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
    mount.add_geom(
        name=f"{prefix}gripper_stem_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.025],
        size=[0.037, 0.037, 0.025],
        rgba=[0.2, 0.7, 0.9, 0.25],
        contype=1,
        conaffinity=1,
        group=3,
        mass=0.20,
    )
    mount.add_geom(
        name=f"{prefix}gripper_palm_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.076],
        size=[0.078, 0.036, 0.026],
        rgba=[0.2, 0.7, 0.9, 0.25],
        contype=1,
        conaffinity=1,
        group=3,
        mass=0.18,
    )
    # Protective collision box covering the protruding wrist RealSense D405 camera & aluminum bracket
    # (CAD gripper_body.stl extends y in [+0.036, +0.108], z in [+0.003, +0.059] on the +Y camera side).
    mount.add_geom(
        name=f"{prefix}wrist_cam_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.001, 0.072, 0.031],
        size=[0.025, 0.038, 0.029],
        rgba=[0.95, 0.45, 0.15, 0.30],
        contype=1,
        conaffinity=1,
        group=3,
        mass=0.06,
    )
    mount.add_site(
        name=f"{prefix}grasp_site",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, float(nominal_tcp_offset_m)],
        size=[0.004],
        rgba=[0.1, 0.85, 0.2, 0.0],
    )

    finger_joints: list[str] = []
    # Pad collision boxes sit with inner faces at x=0 when slide=0 and tips flush at flange_to_tip_m.
    pad_half_x = 0.008
    pad_half_y = 0.022
    pad_half_z = 0.023
    pad_center_z = float(flange_to_tip_m) - pad_half_z
    for suffix, sign, mesh_key in (
        ("a", 1.0, "gripper_finger_a"),
        ("b", -1.0, "gripper_finger_b"),
    ):
        fbody = mount.add_body(
            name=f"{prefix}finger_{suffix}",
            pos=[0.0, 0.0, 0.0],
        )
        jname = f"{prefix}finger_{suffix}_slide"
        fbody.add_joint(
            name=jname,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[sign, 0.0, 0.0],
            range=[0.0, GRIPPER_HALF_STROKE_M],
            damping=8.0,
            armature=0.01,
        )
        finger_joints.append(jname)
        if mesh_key in mesh_names:
            fbody.add_geom(
                name=f"{prefix}finger_{suffix}_pad_vis",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_names[mesh_key],
                material="finger_jaw_silver",
                contype=0,
                conaffinity=0,
                group=2,
                mass=0.0,
            )
        else:
            fbody.add_geom(
                name=f"{prefix}finger_{suffix}_pad_vis",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[sign * 0.012, 0.0, 0.5 * (0.102 + float(flange_to_tip_m))],
                size=[0.012, 0.022, 0.5 * (float(flange_to_tip_m) - 0.102)],
                material="finger_jaw_silver",
                contype=0,
                conaffinity=0,
                group=2,
                mass=0.0,
            )
        fbody.add_geom(
            name=f"{prefix}finger_{suffix}_strut_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sign * 0.012, 0.0, 0.130],
            size=[0.011, 0.022, 0.025],
            rgba=[0.95, 0.70, 0.25, 0.28],
            contype=1,
            conaffinity=1,
            group=3,
            mass=0.04,
            condim=4,
            friction=[0.9, 0.005, 0.0002],
        )
        fbody.add_geom(
            name=f"{prefix}finger_{suffix}_pad_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sign * pad_half_x, 0.0, pad_center_z],
            size=[pad_half_x, pad_half_y, pad_half_z],
            rgba=[0.95, 0.85, 0.3, 0.3],
            contype=1,
            conaffinity=1,
            group=3,
            mass=0.08,
            condim=4,
            friction=[1.4, 0.008, 0.0002],
            solref=[0.005, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )
        fact = spec.add_actuator(
            name=f"{jname}_servo",
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        fact.set_to_position(kp=2800.0, dampratio=1.0)
        fact.ctrllimited = True
        fact.ctrlrange = [0.0, GRIPPER_HALF_STROKE_M]
        fact.forcelimited = True
        fact.forcerange = [-18.0, 18.0]

    # Couple symmetric fingers via equality constraint.
    eq = spec.add_equality(
        name=f"{prefix}symmetric_fingers",
        type=mujoco.mjtEq.mjEQ_JOINT,
        objtype=mujoco.mjtObj.mjOBJ_JOINT,
        name1=finger_joints[0],
        name2=finger_joints[1],
    )
    eq.data[0:5] = [0.0, 1.0, 0.0, 0.0, 0.0]
    eq.solref = [0.004, 1.0]

    # Exclude adjacent parent/child link pairs + gripper self-pairs from contact checking.
    all_chain = [*bodies, f"{prefix}gripper_mount"]
    for a, b in zip(all_chain[:-1], all_chain[1:]):
        spec.add_exclude(bodyname1=a, bodyname2=b)
    spec.add_exclude(bodyname1=f"{prefix}base_link", bodyname2="world")
    spec.add_exclude(bodyname1=f"{prefix}Link5", bodyname2=f"{prefix}gripper_mount")
    for suffix in ("a", "b"):
        spec.add_exclude(bodyname1=f"{prefix}gripper_mount", bodyname2=f"{prefix}finger_{suffix}")
        spec.add_exclude(bodyname1=f"{prefix}Link6", bodyname2=f"{prefix}finger_{suffix}")
    spec.add_exclude(bodyname1=f"{prefix}finger_a", bodyname2=f"{prefix}finger_b")

    return {
        "arm_joints": joint_names,
        "finger_joints": finger_joints,
        "grasp_site": f"{prefix}grasp_site",
        "wrist_camera": f"{prefix}wrist",
    }


def _add_procedural_workstation_visuals(
    spec: mujoco.MjSpec,
    colliders: tuple[dict[str, Any], ...] | list[dict[str, Any]],
) -> None:
    """Procedural visual fallback matching CAD workstation layout when optional STL exports are absent."""
    spec.worldbody.add_geom(
        name="xtrainer_baseplate_fallback",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.13, 0.0, -0.065],
        size=[0.48, 0.70, 0.015],
        material="frame_silver",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    spec.worldbody.add_geom(
        name="xtrainer_eva_fallback",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -0.025],
        size=[0.35, 0.35, 0.025],
        material="eva_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    for side, y in (("left", DEFAULT_LEFT_MOUNT[1]), ("right", DEFAULT_RIGHT_MOUNT[1])):
        spec.worldbody.add_geom(
            name=f"xtrainer_plate_{side}_fallback",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[DEFAULT_LEFT_MOUNT[0], y, -0.045],
            size=[0.12, 0.085, 0.005],
            material="plates_dark",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
    for idx, col_box in enumerate(colliders):
        is_ctrl = str(col_box["name"]) == "control_box"
        spec.worldbody.add_geom(
            name=f"xtrainer_frame_{idx}_fallback",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=col_box["pos"],
            size=col_box["half_size"],
            material="control_box_gray" if is_ctrl else "frame_silver",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )


def _quat_z(angle_rad: float) -> list[float]:
    half = 0.5 * float(angle_rad)
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _add_whiteboard_fixture(spec: mujoco.MjSpec, fx: dict[str, Any]) -> None:
    """Add tabletop drawing whiteboard with 3 colored target vertices and pre-allocated ink dot pool."""
    name = str(fx["name"])
    pos = [float(v) for v in fx["pos"]]
    hs = [float(v) for v in fx["half_size"]]
    top_z = pos[2] + hs[2]

    # Collision & visible white drawing surface (low sliding friction like a dry-erase whiteboard).
    spec.worldbody.add_geom(
        name=f"{name}_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=hs,
        rgba=[0.96, 0.97, 0.98, 1.0],
        contype=1,
        conaffinity=1,
        group=2,
        condim=3,
        friction=[0.05, 0.002, 0.0001],
    )
    # Dark slim bezel frame around the whiteboard.
    bw = 0.006
    bh = hs[2] + 0.0008
    for idx, (fp, fs) in enumerate(
        (
            ([pos[0] + hs[0] + bw, pos[1], bh], [bw, hs[1] + 2 * bw, bh]),
            ([pos[0] - hs[0] - bw, pos[1], bh], [bw, hs[1] + 2 * bw, bh]),
            ([pos[0], pos[1] + hs[1] + bw, bh], [hs[0], bw, bh]),
            ([pos[0], pos[1] - hs[1] - bw, bh], [hs[0], bw, bh]),
        )
    ):
        spec.worldbody.add_geom(
            name=f"{name}_frame_{idx}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=fp,
            size=fs,
            rgba=[0.18, 0.21, 0.26, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )

    # Colored vertex dots (Red, Green, Blue) and subtle dashed guide segments.
    verts = [[float(v[0]), float(v[1])] for v in fx["vertices_xy"]]
    dot_colors = (
        [0.92, 0.16, 0.16, 1.0],
        [0.14, 0.74, 0.26, 1.0],
        [0.14, 0.44, 0.94, 1.0],
    )
    for vi, (vx, vy) in enumerate(verts):
        spec.worldbody.add_geom(
            name=f"{name}_vertex_{vi}_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[vx, vy, top_z + 0.0003],
            size=[0.0065, 0.0003],
            rgba=dot_colors[vi % len(dot_colors)],
            contype=0,
            conaffinity=0,
            group=2,
        )
        nx, ny = verts[(vi + 1) % len(verts)]
        mx, my = 0.5 * (vx + nx), 0.5 * (vy + ny)
        length = math.hypot(nx - vx, ny - vy)
        ang = math.atan2(ny - vy, nx - vx)
        spec.worldbody.add_geom(
            name=f"{name}_guide_{vi}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[mx, my, top_z + 0.00018],
            quat=_quat_z(ang),
            size=[0.5 * length, 0.0011, 0.00018],
            rgba=[0.74, 0.78, 0.84, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )

    # Pre-allocated pool of visual-only ink dots dynamically stamped onto the whiteboard as the pen tip draws.
    ink_count = int(fx.get("ink_dot_count", 180))
    for k in range(ink_count):
        spec.worldbody.add_geom(
            name=f"ink_dot_{k}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, -0.5],
            size=[0.0028, 0.00045],
            rgba=[0.06, 0.34, 0.96, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )


def _add_pen_holder_fixture(spec: mujoco.MjSpec, fx: dict[str, Any]) -> None:
    """Add an open 4-wall upright pen stand holding the marker pen cleanly vertical."""
    name = str(fx["name"])
    px, py, pz = [float(v) for v in fx["pos"]]
    inner = float(fx.get("inner_half_xy", 0.0135))
    wt = float(fx.get("wall_thickness", 0.005))
    wh = float(fx.get("wall_height", 0.032))
    bt = float(fx.get("base_thickness", 0.004))
    outer = inner + wt
    rgba = [0.22, 0.26, 0.32, 1.0]

    # Base pad.
    spec.worldbody.add_geom(
        name=f"{name}_base_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[px, py, pz + 0.5 * bt],
        size=[outer + 0.008, outer + 0.008, 0.5 * bt],
        rgba=rgba,
        contype=1,
        conaffinity=1,
        group=2,
        condim=3,
        friction=[0.8, 0.01, 0.0002],
    )
    # 4 low side walls forming a snug open pocket around the marker barrel.
    wall_cz = pz + bt + 0.5 * wh
    for idx, (wp, ws) in enumerate(
        (
            ([px + inner + 0.5 * wt, py, wall_cz], [0.5 * wt, outer, 0.5 * wh]),
            ([px - inner - 0.5 * wt, py, wall_cz], [0.5 * wt, outer, 0.5 * wh]),
            ([px, py + inner + 0.5 * wt, wall_cz], [inner, 0.5 * wt, 0.5 * wh]),
            ([px, py - inner - 0.5 * wt, wall_cz], [inner, 0.5 * wt, 0.5 * wh]),
        )
    ):
        spec.worldbody.add_geom(
            name=f"{name}_wall_{idx}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=wp,
            size=ws,
            rgba=[0.28, 0.33, 0.40, 1.0],
            contype=1,
            conaffinity=1,
            group=2,
            condim=3,
            friction=[0.25, 0.005, 0.0001],
        )


def _add_spur_gear_geoms(
    body: Any,
    name: str,
    *,
    num_teeth: int,
    tooth_phase_rad: float,
    rgba: list[float],
    hub_rgba: list[float],
    mass: float,
    hollow_bore: bool,
    top_knob: bool,
) -> None:
    """Build an 8-tooth rigid-body spur gear (either solid+knob drive gear or hollow-bore driven gear)."""
    half_h = 0.008
    r_root = 0.027
    r_out = 0.042
    r_mid = 0.5 * (r_root + r_out)
    half_radial = 0.5 * (r_out - r_root)
    half_tang = 0.0048
    tooth_mass = float(mass) * 0.40 / max(1, num_teeth)
    hub_mass = float(mass) * 0.60

    if hollow_bore:
        # 8-segment octagonal ring leaving a real Ø 21.2 mm hollow bore (r >= 0.0106 m) for shaft insertion.
        seg_mass = hub_mass * 0.72 / 8.0
        for i in range(8):
            ang = tooth_phase_rad + i * (2.0 * math.pi / 8.0)
            cx = 0.0188 * math.cos(ang)
            cy = 0.0188 * math.sin(ang)
            body.add_geom(
                name=f"{name}_geom" if i == 0 else f"{name}_ring_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[cx, cy, 0.0],
                quat=_quat_z(ang),
                size=[0.0082, 0.0078, half_h],
                rgba=rgba,
                mass=seg_mass,
                contype=1,
                conaffinity=1,
                group=2,
                condim=4,
                friction=[0.35, 0.005, 0.0002],
                solref=[0.005, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
        # Hollow raised grasp collar (4 walls around r in [0.011, 0.018] m, z in [+0.008, +0.028] m).
        collar_mass = hub_mass * 0.28 / 4.0
        for ci in range(4):
            ang = ci * (0.5 * math.pi)
            cx = 0.0145 * math.cos(ang)
            cy = 0.0145 * math.sin(ang)
            body.add_geom(
                name=f"{name}_collar_{ci}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[cx, cy, 0.018],
                quat=_quat_z(ang),
                size=[0.0035, 0.0145, 0.010],
                rgba=hub_rgba,
                mass=collar_mass,
                contype=1,
                conaffinity=1,
                group=2,
                condim=4,
                friction=[1.6, 0.02, 0.001],
                solref=[0.005, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
    else:
        body.add_geom(
            name=f"{name}_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0],
            size=[r_root, half_h],
            rgba=rgba,
            mass=hub_mass * 0.70,
            contype=1,
            conaffinity=1,
            group=2,
            condim=4,
            friction=[0.35, 0.005, 0.0002],
        )
        if top_knob:
            body.add_geom(
                name=f"{name}_knob",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[0.0, 0.0, 0.022],
                size=[0.015, 0.014],
                rgba=hub_rgba,
                mass=hub_mass * 0.30,
                contype=1,
                conaffinity=1,
                group=2,
                condim=4,
                friction=[1.7, 0.025, 0.001],
                solref=[0.005, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )

    # Real rigid collision teeth for genuine tooth-to-tooth meshing.
    for ti in range(num_teeth):
        ang = tooth_phase_rad + ti * (2.0 * math.pi / num_teeth)
        tx = r_mid * math.cos(ang)
        ty = r_mid * math.sin(ang)
        body.add_geom(
            name=f"{name}_tooth_{ti}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[tx, ty, 0.0],
            quat=_quat_z(ang),
            size=[half_radial, half_tang, half_h * 0.96],
            rgba=rgba,
            mass=tooth_mass,
            contype=1,
            conaffinity=1,
            group=2,
            condim=3,
            friction=[0.22, 0.004, 0.0001],
            solref=[0.004, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )

    # High-contrast white rotation indicator bar + pointer dot.
    bar_z = 0.0365 if top_knob else (half_h + 0.0008)
    bar_r = 0.011 if top_knob else 0.026
    body.add_geom(
        name=f"{name}_bar_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.5 * bar_r, 0.0, bar_z],
        size=[0.5 * bar_r, 0.0028, 0.0007],
        rgba=[0.98, 0.98, 0.99, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    body.add_geom(
        name=f"{name}_dot_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[bar_r, 0.0, bar_z + 0.0003],
        size=[0.0032, 0.0007],
        rgba=[1.0, 0.92, 0.14, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _add_gear_board_fixture(spec: mujoco.MjSpec, fx: dict[str, Any]) -> None:
    """Add gear assembly baseplate, chamfered steel target shaft, and rotating blue drive gear."""
    name = str(fx["name"])
    pos = [float(v) for v in fx["pos"]]
    hs = [float(v) for v in fx["half_size"]]
    top_z = float(fx.get("board_top_z", pos[2] + hs[2]))
    shaft_r = float(fx.get("shaft_radius", 0.0060))
    drive_x, drive_y = [float(v) for v in fx["drive_shaft_xy"]]
    target_x, target_y = [float(v) for v in fx["target_shaft_xy"]]
    num_teeth = int(fx.get("num_teeth", 8))

    # Dark anodized baseplate (low friction so seated orange gear spins freely under mesh drive).
    spec.worldbody.add_geom(
        name=f"{name}_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=hs,
        rgba=[0.16, 0.19, 0.24, 1.0],
        contype=1,
        conaffinity=1,
        group=2,
        condim=3,
        friction=[0.08, 0.002, 0.0001],
    )
    # Green visual target ring on the baseplate marking where orange_gear mounts.
    for ri in range(12):
        ang = ri * (2.0 * math.pi / 12.0)
        spec.worldbody.add_geom(
            name=f"{name}_target_ring_{ri}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[target_x + 0.044 * math.cos(ang), target_y + 0.044 * math.sin(ang), top_z + 0.0003],
            quat=_quat_z(ang),
            size=[0.0022, 0.0115, 0.0003],
            rgba=[0.14, 0.80, 0.32, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
    # Target shaft (chamfered vertical steel peg for peg-in-hole gear insertion).
    shaft_hh = 0.013
    spec.worldbody.add_geom(
        name="target_shaft_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[target_x, target_y, top_z + shaft_hh],
        size=[shaft_r, shaft_hh],
        rgba=[0.76, 0.80, 0.85, 1.0],
        contype=1,
        conaffinity=1,
        group=2,
        condim=3,
        friction=[0.06, 0.002, 0.0001],
    )
    spec.worldbody.add_geom(
        name="target_shaft_tip_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[target_x, target_y, top_z + 2.0 * shaft_hh],
        size=[shaft_r * 0.92],
        rgba=[0.84, 0.88, 0.92, 1.0],
        contype=1,
        conaffinity=1,
        group=2,
        condim=3,
        friction=[0.05, 0.002, 0.0001],
    )
    # Visual drive shaft center pin.
    spec.worldbody.add_geom(
        name="drive_shaft_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[drive_x, drive_y, top_z + 0.004],
        size=[shaft_r, 0.004],
        rgba=[0.76, 0.80, 0.85, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
    )
    # Rotating blue drive gear mounted on hinge joint at drive_shaft_xy.
    drive_body = spec.worldbody.add_body(
        name="drive_gear",
        pos=[drive_x, drive_y, top_z + 0.009],
    )
    drive_body.add_joint(
        name="drive_gear_spin",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        damping=0.03,
        frictionloss=0.008,
        armature=0.001,
    )
    _add_spur_gear_geoms(
        drive_body,
        "drive_gear",
        num_teeth=num_teeth,
        tooth_phase_rad=0.0,
        rgba=[0.16, 0.48, 0.92, 1.0],
        hub_rgba=[0.10, 0.34, 0.78, 1.0],
        mass=0.11,
        hollow_bore=False,
        top_knob=True,
    )


def _add_marker_pen_geoms(body: Any, name: str, obj: dict[str, Any]) -> None:
    """Build an upright whiteboard marker pen with flat-sided grasp collar and smooth felt sphere nib."""
    radius, half_h = float(obj["size"][0]), float(obj["size"][1])
    total_mass = float(obj["mass"])
    # Main cylindrical barrel (ends 4 mm above tip so rounded nib contacts whiteboard smoothly).
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.002],
        size=[radius, half_h - 0.002],
        rgba=obj["rgba"],
        mass=total_mass * 0.55,
        contype=1,
        conaffinity=1,
        group=2,
        condim=4,
        friction=[1.4, 0.02, 0.001],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    # Flat-sided white square grasp sleeve (24 mm x 24 mm x 36 mm) with condim=6 full flat-pad clamping.
    body.add_geom(
        name=f"{name}_grip_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.014],
        size=[0.012, 0.012, 0.018],
        rgba=[0.96, 0.97, 0.99, 1.0],
        mass=total_mass * 0.35,
        contype=1,
        conaffinity=1,
        group=2,
        condim=6,
        friction=[1.8, 0.05, 0.02],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    # Smooth low-friction rounded felt tip at bottom so pen glides smoothly without chattering.
    body.add_geom(
        name=f"{name}_nib_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, -half_h + 0.004],
        size=[0.004],
        rgba=[0.04, 0.24, 0.86, 1.0],
        mass=total_mass * 0.10,
        contype=1,
        conaffinity=1,
        group=2,
        condim=3,
        friction=[0.04, 0.002, 0.0001],
        solref=[0.006, 1.0],
        solimp=[0.90, 0.98, 0.002, 0.5, 2.0],
    )
    # Dark top cap visual cue.
    body.add_geom(
        name=f"{name}_cap_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, half_h - 0.0045],
        size=[radius + 0.0007, 0.0055],
        rgba=[0.10, 0.14, 0.22, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    body.add_site(
        name=f"{name}_tip",
        pos=[0.0, 0.0, -half_h],
        size=[0.003],
        rgba=[0.1, 0.4, 1.0, 0.8],
        group=2,
    )


def _add_rubiks_layer_stickers(
    layer_body: Any,
    prefix: str,
    *,
    half_xy: float,
    half_z: float,
    cap_face: str | None = None,
) -> None:
    """Attach crisp 3x1 side stickers (Red/+X, Orange/-X, Blue/+Y, Green/-Y) and optional 3x3 top/bottom face."""
    pitch = (2.0 * half_xy) / 3.0
    st_xy = 0.40 * pitch
    st_z = min(0.40 * pitch, half_z - 0.0014)
    st_t = 0.0006
    side_specs = (
        ("red", [1.0, 0.0, 0.0], [0.88, 0.12, 0.12, 1.0]),
        ("orange", [-1.0, 0.0, 0.0], [0.98, 0.46, 0.06, 1.0]),
        ("blue", [0.0, 1.0, 0.0], [0.10, 0.34, 0.90, 1.0]),
        ("green", [0.0, -1.0, 0.0], [0.10, 0.72, 0.24, 1.0]),
    )
    for cname, normal, rgba in side_specs:
        nx, ny, _ = normal
        for idx, off in enumerate((-pitch, 0.0, pitch)):
            if nx != 0.0:
                pos = [nx * (half_xy + st_t * 0.5), off, 0.0]
                size = [st_t, st_xy, st_z]
            else:
                pos = [off, ny * (half_xy + st_t * 0.5), 0.0]
                size = [st_xy, st_t, st_z]
            layer_body.add_geom(
                name=f"{prefix}_st_{cname}_{idx}_vis",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=rgba,
                contype=0,
                conaffinity=0,
                group=2,
                mass=0.0,
            )

    if cap_face in ("top", "bottom"):
        sign = 1.0 if cap_face == "top" else -1.0
        cap_rgba = [0.97, 0.97, 0.98, 1.0] if cap_face == "top" else [0.98, 0.86, 0.10, 1.0]
        for ix, ox in enumerate((-pitch, 0.0, pitch)):
            for iy, oy in enumerate((-pitch, 0.0, pitch)):
                layer_body.add_geom(
                    name=f"{prefix}_cap_{ix}_{iy}_vis",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[ox, oy, sign * (half_z + st_t * 0.5)],
                    size=[st_xy, st_xy, st_t],
                    rgba=cap_rgba,
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0.0,
                )


def _add_rubiks_cube_subtrees(body: Any, name: str, obj: dict[str, Any]) -> None:
    """Build a 60 mm 3x3x3 Rubik's Cube with real U-layer and D-layer hinge joints around middle core."""
    half_xy = float(obj["size"][0])
    layer_hz = float(obj["size"][2]) / 3.0  # 0.010 m per layer (total 60 mm)
    total_mass = float(obj["mass"])
    bezel_rgba = [0.07, 0.08, 0.09, 1.0]

    # Middle core (E-layer).
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[half_xy, half_xy, layer_hz - 0.0003],
        rgba=bezel_rgba,
        mass=total_mass * 0.44,
        contype=1,
        conaffinity=1,
        group=2,
        condim=6,
        friction=[1.8, 0.04, 0.005],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    _add_rubiks_layer_stickers(body, f"{name}_e", half_xy=half_xy, half_z=layer_hz - 0.0003, cap_face=None)

    # Top U-layer (white face) and Bottom D-layer (yellow face) on independent Z hinge joints.
    for tag, z_off, cap_face in (("u", 2.0 * layer_hz, "top"), ("d", -2.0 * layer_hz, "bottom")):
        layer = body.add_body(name=f"{name}_{tag}_layer", pos=[0.0, 0.0, z_off])
        layer.add_joint(
            name=f"{name}_{tag}_spin",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 0.0, 1.0],
            range=[-3.6, 3.6],
            damping=0.018,
            frictionloss=0.018,
            armature=0.0015,
        )
        layer.add_geom(
            name=f"{name}_{tag}_layer_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.0],
            size=[half_xy - 0.0002, half_xy - 0.0002, layer_hz - 0.0003],
            rgba=bezel_rgba,
            mass=total_mass * 0.28,
            contype=1,
            conaffinity=1,
            group=2,
            condim=6,
            friction=[1.8, 0.04, 0.005],
            solref=[0.005, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )
        _add_rubiks_layer_stickers(
            layer,
            f"{name}_{tag}",
            half_xy=half_xy - 0.0002,
            half_z=layer_hz - 0.0003,
            cap_face=cap_face,
        )


def _add_storage_bin_fixture(spec: mujoco.MjSpec, fx: dict[str, Any]) -> None:
    """Add a fixed open-top walled storage bin or organizer tray on the tabletop."""
    name = str(fx["name"])
    cx, cy, cz = [float(v) for v in fx["pos"]]
    ihx, ihy = [float(v) for v in fx["inner_half_xy"]]
    wt = float(fx.get("wall_thickness", 0.006))
    wh = float(fx.get("wall_height", 0.044))
    ft = float(fx.get("floor_thickness", 0.006))
    wall_rgba = list(fx.get("wall_rgba", [0.42, 0.74, 0.96, 1.0]))
    floor_rgba = list(fx.get("floor_rgba", [0.76, 0.90, 0.99, 1.0]))

    spec.worldbody.add_geom(
        name=f"{name}_floor_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy, cz + 0.5 * ft],
        size=[ihx + wt, ihy + wt, 0.5 * ft],
        rgba=floor_rgba,
        contype=1,
        conaffinity=1,
        group=2,
        condim=4,
        friction=[1.1, 0.008, 0.0002],
    )
    wall_z = cz + ft + 0.5 * (wh - ft)
    wall_hz = 0.5 * (wh - ft)
    walls = (
        ("front", [cx + ihx + 0.5 * wt, cy, wall_z], [0.5 * wt, ihy + wt, wall_hz]),
        ("back", [cx - ihx - 0.5 * wt, cy, wall_z], [0.5 * wt, ihy + wt, wall_hz]),
        ("left", [cx, cy + ihy + 0.5 * wt, wall_z], [ihx, 0.5 * wt, wall_hz]),
        ("right", [cx, cy - ihy - 0.5 * wt, wall_z], [ihx, 0.5 * wt, wall_hz]),
    )
    for tag, wpos, wsize in walls:
        spec.worldbody.add_geom(
            name=f"{name}_wall_{tag}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=wpos,
            size=wsize,
            rgba=wall_rgba,
            contype=1,
            conaffinity=1,
            group=2,
            condim=4,
            friction=[0.8, 0.006, 0.0002],
        )


def _add_receiving_bowl_fixture(spec: mujoco.MjSpec, fx: dict[str, Any]) -> None:
    """Add a fixed 12-sided circular open receiving bowl for bead/liquid pouring."""
    name = str(fx["name"])
    cx, cy, cz = [float(v) for v in fx["pos"]]
    ir = float(fx.get("inner_radius", 0.062))
    wt = float(fx.get("wall_thickness", 0.006))
    wh = float(fx.get("wall_height", 0.044))
    ft = float(fx.get("floor_thickness", 0.006))
    rgba = list(fx.get("rgba", [0.16, 0.72, 0.34, 1.0]))

    spec.worldbody.add_geom(
        name=f"{name}_floor_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[cx, cy, cz + 0.5 * ft],
        size=[ir + wt, 0.5 * ft],
        rgba=[min(1.0, rgba[0] + 0.16), min(1.0, rgba[1] + 0.14), min(1.0, rgba[2] + 0.16), 1.0],
        contype=1,
        conaffinity=1,
        group=2,
        condim=4,
        friction=[0.9, 0.005, 0.0002],
        solref=[0.025, 1.6],
        solimp=[0.85, 0.95, 0.002, 0.5, 2.0],
    )
    n_seg = 12
    r_mid = ir + 0.5 * wt
    seg_half_len = r_mid * math.tan(math.pi / n_seg) + 0.0015
    wall_hz = 0.5 * (wh - ft)
    wall_z = cz + ft + wall_hz
    for idx in range(n_seg):
        ang = idx * (2.0 * math.pi / n_seg)
        wx = cx + r_mid * math.cos(ang)
        wy = cy + r_mid * math.sin(ang)
        spec.worldbody.add_geom(
            name=f"{name}_wall_{idx}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[wx, wy, wall_z],
            quat=_quat_z(ang),
            size=[0.5 * wt, seg_half_len, wall_hz],
            rgba=rgba,
            contype=1,
            conaffinity=1,
            group=2,
            condim=4,
            friction=[0.7, 0.005, 0.0002],
        )


def _add_drawer_cabinet_fixture(spec: mujoco.MjSpec, fx: dict[str, Any]) -> None:
    """Add a fixed tabletop cabinet housing a sliding drawer tray with an orange front pull handle."""
    name = str(fx["name"])
    cx, cy, cz = [float(v) for v in fx["pos"]]
    slide_range = [float(v) for v in fx.get("slide_range", [0.0, 0.125])]
    shell_rgba = [0.22, 0.25, 0.30, 1.0]
    tray_rgba = [0.76, 0.79, 0.84, 1.0]
    handle_rgba = [0.96, 0.44, 0.08, 1.0]

    # Fixed outer cabinet shell (back, left, right, slightly recessed roof so front handle is unobstructed).
    shell_geoms = (
        ("back", [cx - 0.070, cy, cz + 0.047], [0.005, 0.075, 0.047]),
        ("left", [cx, cy + 0.070, cz + 0.047], [0.070, 0.005, 0.047]),
        ("right", [cx, cy - 0.070, cz + 0.047], [0.070, 0.005, 0.047]),
        ("roof", [cx - 0.008, cy, cz + 0.089], [0.062, 0.075, 0.005]),
    )
    for tag, gpos, gsize in shell_geoms:
        spec.worldbody.add_geom(
            name=f"{name}_{tag}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=gpos,
            size=gsize,
            rgba=shell_rgba,
            contype=1,
            conaffinity=1,
            group=2,
            condim=4,
            friction=[0.6, 0.005, 0.0002],
        )

    # Articulated sliding drawer tray (slides along +X with crisp rail friction).
    tray = spec.worldbody.add_body(name="drawer_tray", pos=[cx, cy, cz])
    tray.add_joint(
        name="drawer_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1.0, 0.0, 0.0],
        range=slide_range,
        damping=2.5,
        frictionloss=0.18,
        armature=0.02,
    )
    tray_geoms = (
        ("floor", [0.0, 0.0, 0.005], [0.062, 0.060, 0.004], 0.12),
        ("back", [-0.059, 0.0, 0.031], [0.003, 0.060, 0.022], 0.04),
        ("front", [0.059, 0.0, 0.031], [0.003, 0.060, 0.022], 0.04),
        ("left", [0.0, 0.057, 0.031], [0.056, 0.003, 0.022], 0.04),
        ("right", [0.0, -0.057, 0.031], [0.056, 0.003, 0.022], 0.04),
    )
    for tag, tpos, tsize, tmass in tray_geoms:
        tray.add_geom(
            name=f"drawer_tray_{tag}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=tpos,
            size=tsize,
            rgba=tray_rgba,
            mass=tmass,
            contype=1,
            conaffinity=1,
            group=2,
            condim=4,
            friction=[1.0, 0.008, 0.0002],
        )
    # High-contrast orange front pull handle extending cleanly forward for unobstructed top/wrist view.
    for s_tag, sy in (("left", 0.026), ("right", -0.026)):
        tray.add_geom(
            name=f"drawer_handle_post_{s_tag}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.078, sy, 0.036],
            size=[0.016, 0.004, 0.006],
            rgba=[0.84, 0.36, 0.06, 1.0],
            mass=0.015,
            contype=1,
            conaffinity=1,
            group=2,
            condim=4,
            friction=[1.4, 0.02, 0.002],
        )
    tray.add_geom(
        name="drawer_handle_bar_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.100, 0.0, 0.036],
        size=[0.010, 0.036, 0.010],
        rgba=handle_rgba,
        mass=0.03,
        contype=1,
        conaffinity=1,
        group=2,
        condim=6,
        friction=[1.8, 0.04, 0.01],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )


def _add_peg_socket_block_fixture(spec: mujoco.MjSpec, fx: dict[str, Any]) -> None:
    """Add a heavy tabletop socket pedestal with an 8-sided circular bore and bright cyan rim cue."""
    name = str(fx["name"])
    cx, cy, cz = [float(v) for v in fx["pos"]]
    bore_r = float(fx.get("bore_radius", 0.0205))
    outer_r = float(fx.get("block_half_xy", 0.055))
    height = float(fx.get("block_height", 0.042))
    ft = float(fx.get("floor_thickness", 0.008))
    block_rgba = [0.20, 0.23, 0.28, 1.0]
    rim_rgba = [0.12, 0.82, 0.94, 1.0]

    # Solid socket base floor.
    spec.worldbody.add_geom(
        name=f"{name}_floor_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy, cz + 0.5 * ft],
        size=[outer_r, outer_r, 0.5 * ft],
        rgba=[0.12, 0.14, 0.18, 1.0],
        contype=1,
        conaffinity=1,
        group=2,
        condim=4,
        friction=[0.6, 0.005, 0.0002],
    )
    # 8 radial wall wedges surrounding a circular open bore of inner radius bore_r.
    n_seg = 8
    wall_t = outer_r - bore_r
    r_mid = bore_r + 0.5 * wall_t
    seg_half_w = bore_r * math.tan(math.pi / n_seg) + 0.009
    wall_hz = 0.5 * (height - ft)
    wall_z = cz + ft + wall_hz
    for idx in range(n_seg):
        ang = idx * (2.0 * math.pi / n_seg)
        wx = cx + r_mid * math.cos(ang)
        wy = cy + r_mid * math.sin(ang)
        # Subtle 0.15 mm height stagger eliminates coplanar z-fighting on the top face.
        dz_vis = 0.00015 * (idx % 2)
        spec.worldbody.add_geom(
            name=f"{name}_wall_{idx}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[wx, wy, wall_z - 0.5 * dz_vis],
            quat=_quat_z(ang),
            size=[0.5 * wall_t, seg_half_w, wall_hz - 0.5 * dz_vis],
            rgba=block_rgba,
            contype=1,
            conaffinity=1,
            group=2,
            condim=3,
            friction=[0.18, 0.004, 0.0002],
        )
    # High-contrast cyan visual target ring around the bore rim for pure-RGB localization.
    for idx in range(12):
        ang = idx * (2.0 * math.pi / 12.0)
        rx = cx + (bore_r + 0.0035) * math.cos(ang)
        ry = cy + (bore_r + 0.0035) * math.sin(ang)
        spec.worldbody.add_geom(
            name=f"{name}_rim_{idx}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[rx, ry, cz + height + 0.0006],
            quat=_quat_z(ang),
            size=[0.0030, 0.0068, 0.0006],
            rgba=rim_rgba,
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )


def _add_pouring_cup_geoms(body: Any, name: str, obj: dict[str, Any]) -> None:
    """Build a hollow 8-sided pouring mug with smooth inner walls and a high-friction side handle."""
    outer_r, half_h = float(obj["size"][0]), float(obj["size"][1])
    total_mass = float(obj["mass"])
    rgba = list(obj["rgba"])
    wall_t = 0.005
    r_mid = outer_r - 0.5 * wall_t
    base_hh = 0.004
    wall_hz = half_h - base_hh

    # Solid bottom disc.
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, -half_h + base_hh],
        size=[outer_r, base_hh],
        rgba=rgba,
        mass=total_mass * 0.35,
        contype=1,
        conaffinity=1,
        group=2,
        condim=4,
        friction=[0.9, 0.008, 0.001],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    n_seg = 8
    seg_half_w = r_mid * math.tan(math.pi / n_seg) + 0.0012
    for idx in range(n_seg):
        ang = idx * (2.0 * math.pi / n_seg)
        wx = r_mid * math.cos(ang)
        wy = r_mid * math.sin(ang)
        # Smooth low-friction inner/outer cup walls so beads pour out effortlessly when tilted.
        body.add_geom(
            name=f"{name}_wall_{idx}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[wx, wy, base_hh],
            quat=_quat_z(ang),
            size=[0.5 * wall_t, seg_half_w, wall_hz],
            rgba=rgba,
            mass=(total_mass * 0.45) / float(n_seg),
            contype=1,
            conaffinity=1,
            group=2,
            condim=3,
            friction=[0.12, 0.002, 0.0001],
            solref=[0.005, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )
    # Sturdy protruding orange side handle (+Y side) with wide flat grip faces so top-down grasps stay rigid.
    handle_rgba = [0.94, 0.42, 0.08, 1.0]
    for tag, hz in (("top", 0.020), ("bot", -0.016)):
        body.add_geom(
            name=f"{name}_handle_{tag}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, outer_r + 0.010, hz],
            size=[0.010, 0.012, 0.006],
            rgba=handle_rgba,
            mass=total_mass * 0.04,
            contype=1,
            conaffinity=1,
            group=2,
            condim=6,
            friction=[1.8, 0.04, 0.01],
        )
    body.add_geom(
        name=f"{name}_handle_grip_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, outer_r + 0.023, 0.002],
        size=[0.012, 0.012, 0.026],
        rgba=handle_rgba,
        mass=total_mass * 0.12,
        contype=1,
        conaffinity=1,
        group=2,
        condim=6,
        friction=[2.2, 0.08, 0.03],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    # Dark orange visual pouring rim band at the top edge.
    for idx in range(n_seg):
        ang = idx * (2.0 * math.pi / n_seg)
        wx = (r_mid + 0.0005) * math.cos(ang)
        wy = (r_mid + 0.0005) * math.sin(ang)
        body.add_geom(
            name=f"{name}_rim_{idx}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[wx, wy, half_h - 0.003],
            quat=_quat_z(ang),
            size=[0.003, seg_half_w, 0.003],
            rgba=[0.84, 0.36, 0.06, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )


def _add_labeled_cuboid_geoms(body: Any, name: str, obj: dict[str, Any]) -> None:
    """Build a rectangular cuboid with high-contrast lengthwise centerline stripe for yaw alignment."""
    sx, sy, sz = [float(v) for v in obj["size"]]
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[sx, sy, sz],
        rgba=obj["rgba"],
        mass=obj["mass"],
        contype=1,
        conaffinity=1,
        group=2,
        condim=6,
        friction=[1.5, 0.02, 0.002],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    body.add_geom(
        name=f"{name}_stripe_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, sz + 0.0006],
        size=[sx * 0.82, min(0.0035, sy * 0.25), 0.0006],
        rgba=[0.97, 0.98, 0.99, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _add_insert_peg_geoms(body: Any, name: str, obj: dict[str, Any]) -> None:
    """Build an upright cylindrical insertion peg with low-friction shaft and high-friction grasp band."""
    radius, half_h = float(obj["size"][0]), float(obj["size"][1])
    total_mass = float(obj["mass"])
    # Lower smooth insertion shaft (bottom 65%) slides cleanly into socket bore.
    lower_hh = half_h * 0.65
    upper_hh = half_h - lower_hh
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, -half_h + lower_hh],
        size=[radius, lower_hh],
        rgba=obj["rgba"],
        mass=total_mass * 0.65,
        contype=1,
        conaffinity=1,
        group=2,
        condim=3,
        friction=[0.22, 0.004, 0.0002],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    # Upper high-friction grasp collar (top 35%) stays above socket rim when seated.
    body.add_geom(
        name=f"{name}_grip_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, half_h - upper_hh],
        size=[radius + 0.0004, upper_hh],
        rgba=[0.20, 0.24, 0.30, 1.0],
        mass=total_mass * 0.35,
        contype=1,
        conaffinity=1,
        group=2,
        condim=6,
        friction=[1.8, 0.04, 0.01],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    # Crisp white center dot on top face for pure-RGB triangulation.
    body.add_geom(
        name=f"{name}_top_dot_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, half_h + 0.0006],
        size=[0.0045, 0.0006],
        rgba=[0.98, 0.98, 0.99, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _resolve_object_positions(
    preset: TaskPresetSpec,
    *,
    scene_seed: int | None = None,
    randomize_xy_m: float = 0.0,
) -> list[list[float]]:
    """Return per-object initial [x, y, z] positions with optional deterministic XY jitter."""
    radius = float(randomize_xy_m)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(f"randomize_xy_m must be finite and >= 0, got {randomize_xy_m!r}")
    base_positions = [list(map(float, obj["pos"])) for obj in preset.objects]
    if radius == 0.0:
        return base_positions

    rng = np.random.default_rng(scene_seed)
    placed: list[list[float]] = []
    placed_by_name: dict[str, list[float]] = {}
    base_by_name: dict[str, list[float]] = {
        str(obj["name"]): bp for obj, bp in zip(preset.objects, base_positions, strict=True)
    }
    for obj, base_pos in zip(preset.objects, base_positions, strict=True):
        if obj.get("fixed_xy"):
            chosen = list(base_pos)
            placed.append(chosen)
            placed_by_name[str(obj["name"])] = chosen
            continue
        attached_to = obj.get("attached_to")
        if attached_to and str(attached_to) in placed_by_name:
            parent_pos = placed_by_name[str(attached_to)]
            parent_base = base_by_name[str(attached_to)]
            chosen = [
                parent_pos[0] + (base_pos[0] - parent_base[0]),
                parent_pos[1] + (base_pos[1] - parent_base[1]),
                base_pos[2],
            ]
            placed.append(chosen)
            placed_by_name[str(obj["name"])] = chosen
            continue
        # Compute object footprint radius for clearance checks.
        size = obj["size"]
        shape_l = str(obj.get("shape", "box")).lower()
        obj_r = float(size[0]) if shape_l in {"cylinder", "sphere"} else float(max(size[0], size[1]))
        chosen = list(base_pos)
        for _ in range(80):
            cand_x = float(np.clip(base_pos[0] + rng.uniform(-radius, radius), -0.22, 0.24))
            cand_y = float(np.clip(base_pos[1] + rng.uniform(-radius, radius), -0.27, 0.27))
            # Check clearance from static tabletop obstacles and fixtures.
            blocked = False
            for obs in preset.obstacles:
                ox, oy = float(obs["pos"][0]), float(obs["pos"][1])
                ohx, ohy = float(obs["size"][0]), float(obs["size"][1])
                if abs(cand_x - ox) < ohx + obj_r + 0.018 and abs(cand_y - oy) < ohy + obj_r + 0.018:
                    blocked = True
                    break
            if not blocked:
                for fx in preset.fixtures:
                    fpos = fx.get("pos")
                    if fpos is None:
                        continue
                    fx_x, fx_y = float(fpos[0]), float(fpos[1])
                    if "inner_half_xy" in fx:
                        wt = float(fx.get("wall_thickness", 0.006))
                        fhx = float(fx["inner_half_xy"][0]) + wt
                        fhy = float(fx["inner_half_xy"][1]) + wt
                    elif "half_size" in fx:
                        fhx = float(fx["half_size"][0])
                        fhy = float(fx["half_size"][1])
                    elif "inner_radius" in fx:
                        fhx = fhy = float(fx["inner_radius"]) + float(fx.get("wall_thickness", 0.006))
                    elif "block_half_xy" in fx:
                        fhx = fhy = float(fx["block_half_xy"])
                    else:
                        fhx = fhy = 0.08
                    if abs(cand_x - fx_x) < fhx + obj_r + 0.018 and abs(cand_y - fx_y) < fhy + obj_r + 0.018:
                        blocked = True
                        break
            if blocked:
                continue
            # Avoid accidentally spawning inside a target zone if the base pose was outside it.
            for zone in preset.zones:
                zx, zy = float(zone["pos"][0]), float(zone["pos"][1])
                zhx, zhy = float(zone["size"][0]), float(zone["size"][1])
                base_in_zone = abs(base_pos[0] - zx) <= zhx + obj_r and abs(base_pos[1] - zy) <= zhy + obj_r
                cand_in_zone = abs(cand_x - zx) <= zhx + obj_r + 0.01 and abs(cand_y - zy) <= zhy + obj_r + 0.01
                if (not base_in_zone) and cand_in_zone:
                    blocked = True
                    break
            if blocked:
                continue
            # Check clearance from already-placed manipulable objects.
            for prev in placed:
                if math.hypot(cand_x - prev[0], cand_y - prev[1]) < 2.0 * obj_r + 0.03:
                    blocked = True
                    break
            if not blocked:
                chosen = [round(cand_x, 5), round(cand_y, 5), base_pos[2]]
                break
        placed.append(chosen)
        placed_by_name[str(obj["name"])] = chosen
    return placed


def resolve_scene_calibration(
    calibration: XTrainerCalibrationManifest | Path | str | None = None,
    *,
    use_default_handeye_calibration: bool = True,
) -> XTrainerCalibrationManifest | None:
    """Resolve an optional station hand-eye calibration manifest for MuJoCo scene building."""
    if isinstance(calibration, XTrainerCalibrationManifest):
        return calibration
    if calibration is not None:
        return load_calibration_manifest(calibration)
    if use_default_handeye_calibration and HANDEYE_CALIBRATION_PATH.is_file():
        return load_calibration_manifest(HANDEYE_CALIBRATION_PATH)
    return None


def build_xtrainer_spec(
    task_preset: str = "pick_place_red_cube",
    *,
    use_cad_meshes: bool = True,
    scene_seed: int | None = None,
    randomize_xy_m: float = 0.0,
    left_mount: tuple[float, float, float] | list[float] | None = None,
    right_mount: tuple[float, float, float] | list[float] | None = None,
    left_mount_quat: tuple[float, float, float, float] | list[float] | None = None,
    right_mount_quat: tuple[float, float, float, float] | list[float] | None = None,
    nominal_tcp_offset_m: float | None = None,
    flange_to_tip_m: float | None = None,
    include_objects: bool = True,
    calibration: XTrainerCalibrationManifest | Path | str | None = None,
    use_default_handeye_calibration: bool = True,
) -> mujoco.MjSpec:
    """Construct the complete dual-arm Dobot X-Trainer MjSpec scene."""
    if task_preset not in TASK_PRESETS:
        raise ValueError(f"Unknown task_preset {task_preset!r}; choose from {list(TASK_PRESETS)}")
    preset = TASK_PRESETS[task_preset]
    cal_manifest = resolve_scene_calibration(
        calibration,
        use_default_handeye_calibration=use_default_handeye_calibration,
    )

    spec = mujoco.MjSpec()
    spec.modelname = f"dobot_xtrainer_{task_preset}"
    spec.compiler.degree = False
    spec.compiler.autolimits = True
    spec.compiler.meshdir = str(MESHES_DIR)

    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 80

    # Single <visual> block rule.
    spec.visual.global_.offwidth = IMAGE_WIDTH
    spec.visual.global_.offheight = IMAGE_HEIGHT
    spec.visual.headlight.ambient = [0.46, 0.46, 0.46]
    spec.visual.headlight.diffuse = [0.78, 0.78, 0.78]
    spec.visual.headlight.specular = [0.22, 0.22, 0.22]

    # PBR-tuned materials matching real Dobot X-Trainer workstation.
    spec.add_material(name="nova_pearl", rgba=[0.93, 0.94, 0.96, 1.0], specular=0.35, shininess=0.45)
    spec.add_material(name="frame_silver", rgba=[0.74, 0.76, 0.79, 1.0], specular=0.55, shininess=0.65)
    spec.add_material(name="plates_dark", rgba=[0.18, 0.19, 0.22, 1.0], specular=0.25, shininess=0.35)
    spec.add_material(name="eva_mat", rgba=[0.14, 0.15, 0.17, 1.0], specular=0.04, shininess=0.08)
    spec.add_material(name="control_box_gray", rgba=[0.84, 0.85, 0.87, 1.0], specular=0.2, shininess=0.3)
    spec.add_material(name="master_dark", rgba=[0.20, 0.22, 0.25, 1.0], specular=0.25, shininess=0.35)
    spec.add_material(name="accent_red", rgba=[0.78, 0.18, 0.16, 1.0], specular=0.3, shininess=0.4)
    spec.add_material(name="gripper_dark", rgba=[0.22, 0.24, 0.28, 1.0], specular=0.3, shininess=0.4)
    spec.add_material(name="finger_jaw_silver", rgba=[0.78, 0.80, 0.83, 1.0], specular=0.5, shininess=0.55)
    spec.add_material(name="floor_mat", rgba=[0.24, 0.25, 0.28, 1.0], specular=0.02, shininess=0.05)

    mesh_names: dict[str, str] = {}
    for link_name in ("base_link", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6"):
        mname = f"{link_name.lower()}_mesh"
        spec.add_mesh(name=mname, file=f"{link_name}.STL")
        mesh_names[link_name] = mname

    for cad_key in (
        "frame_silver",
        "plates_dark",
        "eva_mat",
        "control_box",
        "master_arms",
        "accents",
        "gripper_body",
        "gripper_finger_a",
        "gripper_finger_b",
    ):
        stl_path = MESHES_DIR / "xtrainer" / f"{cad_key}.stl"
        if use_cad_meshes and stl_path.is_file():
            spec.add_mesh(name=f"xtrainer_{cad_key}", file=f"xtrainer/{cad_key}.stl")
            mesh_names[cad_key] = f"xtrainer_{cad_key}"

    # Studio lighting.
    spec.worldbody.add_light(
        name="overhead_key",
        pos=[0.35, -0.25, 1.85],
        dir=[-0.2, 0.1, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.78, 0.78, 0.78],
        specular=[0.18, 0.18, 0.18],
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[-0.45, 0.40, 1.55],
        dir=[0.3, -0.2, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.38, 0.38, 0.38],
        specular=[0.06, 0.06, 0.06],
    )

    # Lab bench surface below the rig rubber feet (bottom of CAD feet is z = -0.104 m).
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.104],
        size=[3.0, 3.0, 0.1],
        material="floor_mat",
        contype=1,
        conaffinity=1,
    )

    # Flat contact box matching EVA tabletop mat + aluminum baseplate top workspace (z=0.0).
    spec.worldbody.add_geom(
        name="workbench",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.13, 0.0, -0.025],
        size=[0.48, 0.70, 0.025],
        rgba=[0.14, 0.15, 0.17, 0.0],
        contype=1,
        conaffinity=1,
        group=3,
        condim=4,
        friction=[0.95, 0.005, 0.0001],
        solref=[0.006, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )

    static_colliders = CAD_GEOMETRY.get("static_colliders", DEFAULT_STATIC_COLLIDERS)

    # Visual CAD workstation meshes when present (group=2), with procedural fallback otherwise.
    cad_visuals = (
        ("frame_silver", "frame_silver"),
        ("plates_dark", "plates_dark"),
        ("eva_mat", "eva_mat"),
        ("control_box", "control_box_gray"),
        ("master_arms", "master_dark"),
        ("accents", "accent_red"),
    )
    if all(part_name in mesh_names for part_name, _ in cad_visuals):
        for part_name, mat_name in cad_visuals:
            spec.worldbody.add_geom(
                name=f"xtrainer_{part_name}_vis",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_names[part_name],
                material=mat_name,
                contype=0,
                conaffinity=0,
                group=2,
                mass=0.0,
            )
    else:
        _add_procedural_workstation_visuals(spec, static_colliders)

    # Non-visual static collision boxes for aluminum gantry, control box, and rear master teleop arms (group=3).
    for idx, col_box in enumerate(static_colliders):
        raw_name = str(col_box["name"])
        prefix = "control_box_col" if raw_name == "control_box" else f"gantry_col_{idx}"
        spec.worldbody.add_geom(
            name=prefix,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=col_box["pos"],
            size=col_box["half_size"],
            rgba=[0.9, 0.3, 0.2, 0.25],
            contype=1,
            conaffinity=1,
            group=3,
        )
    spec.worldbody.add_geom(
        name="master_arms_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.605, 0.0, 0.207],
        size=[0.148, 0.417, 0.183],
        rgba=[0.9, 0.3, 0.2, 0.20],
        contype=1,
        conaffinity=1,
        group=3,
    )

    # Target zone mat on top of EVA mat (visual).
    for zone in preset.zones:
        spec.worldbody.add_geom(
            name=zone["name"],
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=zone["pos"],
            size=zone["size"],
            rgba=zone["rgba"],
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )

    # Static tabletop obstacles (visible & colliding, checked by collision preflight).
    for obs in preset.obstacles:
        spec.worldbody.add_geom(
            name=f"obstacle_col_{obs['name']}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=obs["pos"],
            size=obs["size"],
            rgba=obs["rgba"],
            contype=1,
            conaffinity=1,
            group=2,
            condim=4,
            friction=[0.8, 0.005, 0.0001],
        )

    # Overhead RealSense D405 camera on the gantry ("top"): prefer station hand-eye calibration when present.
    if cal_manifest is not None and "top" in cal_manifest.cameras:
        top_pos, top_quat = mujoco_camera_pose_from_optical(cal_manifest.cameras["top"].transform_array())
        top_cam = spec.worldbody.add_camera(
            name="top",
            pos=top_pos,
            quat=top_quat,
        )
        _apply_calibrated_camera_intrinsics(top_cam, cal_manifest.cameras["top"])
    else:
        top_cfg = CAD_GEOMETRY.get("top_camera", {})
        top_eye = np.array(top_cfg.get("pos", [-0.48755, 0.0425, 0.91207]), dtype=np.float64)
        top_fwd = np.array(top_cfg.get("forward", [0.66913, 0.0, -0.74314]), dtype=np.float64)
        top_up = np.array(top_cfg.get("up", [0.74314, 0.0, 0.66913]), dtype=np.float64)
        spec.worldbody.add_camera(
            name="top",
            pos=top_eye.tolist(),
            quat=look_at_quat_wxyz(top_eye, top_eye + 0.90 * top_fwd, up=top_up),
            fovy=CAMERA_FOVY_DEG,
        )

    # External 3/4 workstation overview camera (inspection/debug only, not part of CAMERA_NAMES).
    ov_eye = np.array([1.22, -1.05, 0.88], dtype=np.float64)
    ov_target = np.array([-0.12, -0.05, 0.16], dtype=np.float64)
    spec.worldbody.add_camera(
        name="overview",
        pos=ov_eye.tolist(),
        quat=look_at_quat_wxyz(ov_eye, ov_target, up=np.array([0.0, 0.0, 1.0])),
        fovy=46.0,
    )

    # Mount left and right Nova 2 arms + CAD grippers + wrist D405 cameras.
    default_l_pos = cal_manifest.mounts["left"].position_m if cal_manifest is not None else DEFAULT_LEFT_MOUNT
    default_r_pos = cal_manifest.mounts["right"].position_m if cal_manifest is not None else DEFAULT_RIGHT_MOUNT
    default_l_quat = cal_manifest.mounts["left"].quaternion_wxyz if cal_manifest is not None else DEFAULT_LEFT_MOUNT_QUAT
    default_r_quat = cal_manifest.mounts["right"].quaternion_wxyz if cal_manifest is not None else DEFAULT_RIGHT_MOUNT_QUAT
    default_tcp = cal_manifest.gripper.nominal_tcp_offset_m if cal_manifest is not None else NOMINAL_TCP_OFFSET_M
    default_tip = cal_manifest.gripper.flange_to_tip_m if cal_manifest is not None else FLANGE_TO_TIP_M

    resolved_left_mount = list(default_l_pos if left_mount is None else left_mount)
    resolved_right_mount = list(default_r_pos if right_mount is None else right_mount)
    resolved_left_quat = list(default_l_quat if left_mount_quat is None else left_mount_quat)
    resolved_right_quat = list(default_r_quat if right_mount_quat is None else right_mount_quat)
    resolved_tcp = float(default_tcp if nominal_tcp_offset_m is None else nominal_tcp_offset_m)
    resolved_tip = float(default_tip if flange_to_tip_m is None else flange_to_tip_m)

    left_wrist_opt = (
        cal_manifest.cameras["left_wrist"].transform_array()
        if cal_manifest is not None and "left_wrist" in cal_manifest.cameras
        else None
    )
    right_wrist_opt = (
        cal_manifest.cameras["right_wrist"].transform_array()
        if cal_manifest is not None and "right_wrist" in cal_manifest.cameras
        else None
    )

    left_frame = spec.worldbody.add_frame(
        name="left_mount",
        pos=resolved_left_mount,
        quat=resolved_left_quat,
    )
    right_frame = spec.worldbody.add_frame(
        name="right_mount",
        pos=resolved_right_mount,
        quat=resolved_right_quat,
    )
    _add_nova2_arm_subtree(
        spec,
        left_frame,
        "left_",
        mesh_names,
        nominal_tcp_offset_m=resolved_tcp,
        flange_to_tip_m=resolved_tip,
        wrist_camera_optical_in_link6=left_wrist_opt,
        wrist_camera_calibration=cal_manifest.cameras.get("left_wrist") if cal_manifest is not None else None,
    )
    _add_nova2_arm_subtree(
        spec,
        right_frame,
        "right_",
        mesh_names,
        nominal_tcp_offset_m=resolved_tcp,
        flange_to_tip_m=resolved_tip,
        wrist_camera_optical_in_link6=right_wrist_opt,
        wrist_camera_calibration=cal_manifest.cameras.get("right_wrist") if cal_manifest is not None else None,
    )

    # Manipulable tabletop objects (freejoints) and task fixtures.
    if include_objects:
        for fx in preset.fixtures:
            ftype = str(fx.get("type", "")).lower()
            if ftype == "whiteboard":
                _add_whiteboard_fixture(spec, fx)
            elif ftype == "pen_holder":
                _add_pen_holder_fixture(spec, fx)
            elif ftype == "gear_board":
                _add_gear_board_fixture(spec, fx)
            elif ftype == "storage_bin":
                _add_storage_bin_fixture(spec, fx)
            elif ftype == "receiving_bowl":
                _add_receiving_bowl_fixture(spec, fx)
            elif ftype == "drawer_cabinet":
                _add_drawer_cabinet_fixture(spec, fx)
            elif ftype == "peg_socket_block":
                _add_peg_socket_block_fixture(spec, fx)
            elif ftype == "rubiks_pad":
                pos = [float(v) for v in fx["pos"]]
                radius = float(fx.get("radius", 0.025))
                half_h = float(fx.get("half_height", 0.015))
                spec.worldbody.add_geom(
                    name=f"{fx['name']}_col",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=pos,
                    size=[radius, half_h, 0.0],
                    rgba=[0.16, 0.19, 0.24, 1.0],
                    contype=1,
                    conaffinity=1,
                    group=2,
                    condim=4,
                    friction=[1.4, 0.02, 0.001],
                )
                spec.worldbody.add_geom(
                    name=f"{fx['name']}_base_ring",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[pos[0], pos[1], 0.0015],
                    size=[radius + 0.006, 0.0015, 0.0],
                    rgba=[0.24, 0.28, 0.35, 1.0],
                    contype=0,
                    conaffinity=0,
                    group=2,
                )

        resolved_positions = _resolve_object_positions(
            preset,
            scene_seed=scene_seed,
            randomize_xy_m=randomize_xy_m,
        )
        obj_pos_by_name = {
            str(obj["name"]): pos for obj, pos in zip(preset.objects, resolved_positions, strict=True)
        }
        thread_couplings: list[tuple[str, str, float]] = []
        for obj, pos in zip(preset.objects, resolved_positions, strict=True):
            kind = str(obj.get("kind", "")).lower()
            name = str(obj["name"])
            body = spec.worldbody.add_body(
                name=name,
                pos=pos,
                quat=list(obj["quat"]) if obj.get("quat") is not None else [1.0, 0.0, 0.0, 0.0],
            )
            body.add_freejoint(name=f"{name}_free")

            if kind == "water_bottle":
                radius, half_h = float(obj["size"][0]), float(obj["size"][1])
                # Main collision cylinder (group=3) so translucent + labeled visual shell renders cleanly.
                body.add_geom(
                    name=f"{name}_geom",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, 0.0],
                    size=[radius, half_h],
                    rgba=[0.18, 0.58, 0.92, 0.0],
                    mass=float(obj["mass"]) * 0.90,
                    contype=1,
                    conaffinity=1,
                    group=3,
                    condim=4,
                    friction=[1.4, 0.008, 0.0002],
                    solref=[0.005, 1.0],
                    solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                )
                # Non-interpenetrating neck collision (top at z_local=+0.081, 3 mm below seated cap bottom).
                body.add_geom(
                    name=f"{name}_neck_col",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, half_h + 0.008],
                    size=[0.017, 0.008],
                    rgba=[0.7, 0.85, 0.95, 0.0],
                    mass=float(obj["mass"]) * 0.10,
                    contype=1,
                    conaffinity=1,
                    group=3,
                    condim=4,
                    friction=[0.9, 0.006, 0.0002],
                )
                # Rich visual bottle body (group=2): weighted base, water fill, translucent shell, label & stripes, shoulder & threaded neck.
                body.add_geom(
                    name=f"{name}_base_vis",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, -half_h + 0.003],
                    size=[radius + 0.0003, 0.003],
                    rgba=[0.20, 0.26, 0.33, 1.0],
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0.0,
                )
                body.add_geom(
                    name=f"{name}_water_vis",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, -0.010],
                    size=[radius - 0.003, half_h - 0.015],
                    rgba=[0.16, 0.58, 0.95, 0.78],
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0.0,
                )
                body.add_geom(
                    name=f"{name}_shell_vis",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, 0.0],
                    size=[radius, half_h],
                    rgba=[0.78, 0.92, 0.99, 0.42],
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0.0,
                )
                body.add_geom(
                    name=f"{name}_label_vis",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, 0.002],
                    size=[radius + 0.0004, 0.023],
                    rgba=[0.94, 0.97, 0.99, 0.96],
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0.0,
                )
                # Orientation stripes on the label so bottle rotation/stability is visually obvious.
                for s_idx, sx in enumerate((radius + 0.0002, -(radius + 0.0002))):
                    body.add_geom(
                        name=f"{name}_stripe_{s_idx}_vis",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[sx, 0.0, 0.002],
                        size=[0.0012, 0.0045, 0.021],
                        rgba=[0.07, 0.30, 0.64, 1.0],
                        contype=0,
                        conaffinity=0,
                        group=2,
                        mass=0.0,
                    )
                # Tapered shoulder + neck + visible thread ridges.
                for idx_r, (z_off, rad_r, hh_r, rgba_r) in enumerate(
                    (
                        (half_h + 0.0045, 0.028, 0.0045, [0.76, 0.90, 0.98, 0.56]),
                        (half_h + 0.011, 0.023, 0.0035, [0.78, 0.92, 0.99, 0.64]),
                        (half_h + 0.021, 0.0175, 0.009, [0.84, 0.94, 1.0, 0.78]),
                        (half_h + 0.0175, 0.0192, 0.0011, [0.54, 0.72, 0.86, 0.95]),
                        (half_h + 0.0215, 0.0192, 0.0011, [0.54, 0.72, 0.86, 0.95]),
                        (half_h + 0.0255, 0.0192, 0.0011, [0.54, 0.72, 0.86, 0.95]),
                    )
                ):
                    body.add_geom(
                        name=f"{name}_neck_vis_{idx_r}",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=[0.0, 0.0, z_off],
                        size=[rad_r, hh_r],
                        rgba=rgba_r,
                        contype=0,
                        conaffinity=0,
                        group=2,
                        mass=0.0,
                    )

                # Helical screw-thread anchor child body (drives seated bottle_cap via slide + hinge + weld).
                cap_entry = next(
                    (o for o in preset.objects if str(o.get("attached_to", "")) == name),
                    None,
                )
                if cap_entry is not None:
                    cap_name = str(cap_entry["name"])
                    cap_pos = obj_pos_by_name[cap_name]
                    rel_z = float(cap_pos[2]) - float(pos[2])
                    anchor = body.add_body(
                        name=f"{name}_thread_anchor",
                        pos=[0.0, 0.0, rel_z],
                    )
                    anchor.mass = 0.02
                    anchor.inertia = [1e-5, 1e-5, 1e-5]
                    anchor.add_joint(
                        name=f"{cap_name}_thread_slide",
                        type=mujoco.mjtJoint.mjJNT_SLIDE,
                        axis=[0.0, 0.0, 1.0],
                        range=[0.0, 0.026],
                        armature=0.005,
                        damping=0.05,
                    )
                    anchor.add_joint(
                        name=f"{cap_name}_thread_spin",
                        type=mujoco.mjtJoint.mjJNT_HINGE,
                        axis=[0.0, 0.0, 1.0],
                        range=[-0.12, 4.80],
                        armature=0.002,
                        damping=0.06,
                        frictionloss=0.055,
                    )
                    thread_couplings.append(
                        (
                            name,
                            cap_name,
                            float(cap_entry.get("thread_pitch_m_per_rad", 0.0045)),
                        )
                    )
                continue

            if kind == "bottle_cap":
                radius, half_h = float(obj["size"][0]), float(obj["size"][1])
                body.add_geom(
                    name=f"{name}_geom",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, 0.0],
                    size=[radius, half_h],
                    rgba=obj["rgba"],
                    mass=obj["mass"],
                    contype=1,
                    conaffinity=1,
                    group=2,
                    condim=4,
                    friction=[1.6, 0.025, 0.001],
                    solref=[0.005, 1.0],
                    solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                )
                # High-contrast top indicator bar + yellow pointer dot + knurled ribs to make cap rotation crystal clear.
                body.add_geom(
                    name=f"{name}_top_bar_vis",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0.0, 0.0, half_h + 0.0007],
                    size=[radius * 0.78, 0.0032, 0.0007],
                    rgba=[0.98, 0.98, 0.99, 1.0],
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0.0,
                )
                body.add_geom(
                    name=f"{name}_top_dot_vis",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[radius * 0.58, 0.0, half_h + 0.0011],
                    size=[0.0036, 0.0007],
                    rgba=[1.0, 0.92, 0.14, 1.0],
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0.0,
                )
                for rib_i in range(6):
                    ang = rib_i * (math.pi / 3.0)
                    rx = (radius + 0.0004) * math.cos(ang)
                    ry = (radius + 0.0004) * math.sin(ang)
                    body.add_geom(
                        name=f"{name}_rib_{rib_i}_vis",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=[rx, ry, 0.0],
                        size=[0.0014, half_h * 0.88],
                        rgba=[0.78, 0.24, 0.05, 1.0],
                        contype=0,
                        conaffinity=0,
                        group=2,
                        mass=0.0,
                    )
                continue

            if kind == "marker_pen":
                _add_marker_pen_geoms(body, name, obj)
                continue

            if kind == "spur_gear":
                _add_spur_gear_geoms(
                    body,
                    name,
                    num_teeth=int(obj.get("num_teeth", 8)),
                    tooth_phase_rad=float(obj.get("tooth_phase_rad", math.pi / 8.0)),
                    rgba=list(obj["rgba"]),
                    hub_rgba=[0.86, 0.34, 0.06, 1.0],
                    mass=float(obj["mass"]),
                    hollow_bore=True,
                    top_knob=False,
                )
                continue

            if kind == "rubiks_cube":
                _add_rubiks_cube_subtrees(body, name, obj)
                continue

            if kind == "pouring_cup":
                _add_pouring_cup_geoms(body, name, obj)
                continue

            if kind == "labeled_cuboid":
                _add_labeled_cuboid_geoms(body, name, obj)
                continue

            if kind == "insert_peg":
                _add_insert_peg_geoms(body, name, obj)
                continue

            shape = str(obj.get("shape", "box")).lower()
            if shape == "cylinder":
                geom_type = mujoco.mjtGeom.mjGEOM_CYLINDER
            elif shape == "sphere":
                geom_type = mujoco.mjtGeom.mjGEOM_SPHERE
            else:
                geom_type = mujoco.mjtGeom.mjGEOM_BOX
            body.add_geom(
                name=f"{name}_geom",
                type=geom_type,
                pos=[0.0, 0.0, 0.0],
                size=obj["size"],
                rgba=obj["rgba"],
                mass=obj["mass"],
                contype=1,
                conaffinity=1,
                condim=4,
                friction=[0.5, 0.004, 0.0002] if shape == "sphere" else [1.2, 0.008, 0.0002],
                solref=[0.025, 1.6] if shape == "sphere" else [0.005, 1.0],
                solimp=[0.85, 0.95, 0.002, 0.5, 2.0] if shape == "sphere" else [0.95, 0.99, 0.001, 0.5, 2.0],
            )

        for bottle_name, cap_name, pitch in thread_couplings:
            eq_helix = spec.add_equality(
                name=f"{cap_name}_thread_helix",
                type=mujoco.mjtEq.mjEQ_JOINT,
                name1=f"{cap_name}_thread_slide",
                name2=f"{cap_name}_thread_spin",
                solref=[0.008, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
            eq_helix.data[0] = 0.0
            eq_helix.data[1] = pitch
            eq_weld = spec.add_equality(
                name=f"{cap_name}_thread_weld",
                type=mujoco.mjtEq.mjEQ_WELD,
                objtype=mujoco.mjtObj.mjOBJ_BODY,
                name1=f"{bottle_name}_thread_anchor",
                name2=cap_name,
                solref=[0.008, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
            eq_weld.data[:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    return spec


def compile_xtrainer_model(
    task_preset: str = "pick_place_red_cube",
    *,
    use_cad_meshes: bool = True,
    scene_seed: int | None = None,
    randomize_xy_m: float = 0.0,
) -> tuple[mujoco.MjModel, TaskPresetSpec]:
    """Compile the MuJoCo model and return (MjModel, TaskPresetSpec)."""
    spec = build_xtrainer_spec(
        task_preset,
        use_cad_meshes=use_cad_meshes,
        scene_seed=scene_seed,
        randomize_xy_m=randomize_xy_m,
    )
    model = spec.compile()
    return model, TASK_PRESETS[task_preset]
