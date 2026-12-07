"""Procedural MjSpec scene builder for the dual-arm Dobot X-Trainer."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MESHES_DIR = ASSETS_DIR / "meshes"

NOVA2_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-6.28, 6.28),
    (-3.14, 3.14),
    (-2.79, 2.79),
    (-6.28, 6.28),
    (-6.28, 6.28),
    (-6.28, 6.28),
)

GRIPPER_HALF_STROKE_M = 0.0475
GRIPPER_MAX_OPENING_M = 2.0 * GRIPPER_HALF_STROKE_M  # 0.095 m per official baseline
NOMINAL_TCP_OFFSET_M = 0.197
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
CAMERA_FOVY_DEG = 58.0  # RealSense D405 vertical FOV (~58 deg at 640x480)

DEFAULT_LEFT_MOUNT = (-0.22, 0.34, 0.0)
DEFAULT_RIGHT_MOUNT = (-0.22, -0.34, 0.0)
# Initial posture solved offline with grippers pointing vertically down over the tabletop workspace.
DEFAULT_LEFT_HOME = (-0.82, -0.78, -1.78, -0.58, 1.5707963, -0.82)
DEFAULT_RIGHT_HOME = (0.82, -0.78, -1.78, -0.58, 1.5707963, 0.82)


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


TASK_PRESETS: dict[str, TaskPresetSpec] = {
    "pick_place_red_cube": TaskPresetSpec(
        name="pick_place_red_cube",
        target_object="red_cube",
        distractor_objects=("blue_cube",),
        target_zone_center_xy=(0.18, -0.02),
        target_zone_half_size_xy=(0.075, 0.075),
        object_half_height_m=0.025,
        default_instruction=(
            "Pick up the red cube on the left side of the tabletop and place it inside "
            "the green target square, then release it and withdraw the arm."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.18, 0.16, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.08,
            },
            {
                "name": "blue_cube",
                "pos": [0.22, -0.22, 0.024],
                "size": [0.024, 0.024, 0.024],
                "rgba": [0.14, 0.36, 0.88, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(
            {
                "name": "green_target_zone",
                "pos": [0.18, -0.02, 0.001],
                "size": [0.075, 0.075, 0.001],
                "rgba": [0.14, 0.72, 0.28, 1.0],
            },
        ),
    ),
    "dual_arm_sort": TaskPresetSpec(
        name="dual_arm_sort",
        target_object="red_cube",
        distractor_objects=("blue_cube",),
        target_zone_center_xy=(0.18, 0.0),
        target_zone_half_size_xy=(0.08, 0.08),
        object_half_height_m=0.025,
        default_instruction=(
            "Pick up the red cube on the left and place it inside the green target square "
            "at the center of the table, avoiding the blue cube."
        ),
        objects=(
            {
                "name": "red_cube",
                "pos": [0.18, 0.20, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.88, 0.14, 0.14, 1.0],
                "mass": 0.08,
            },
            {
                "name": "blue_cube",
                "pos": [0.18, -0.20, 0.025],
                "size": [0.025, 0.025, 0.025],
                "rgba": [0.14, 0.36, 0.88, 1.0],
                "mass": 0.08,
            },
        ),
        zones=(
            {
                "name": "green_target_zone",
                "pos": [0.18, 0.0, 0.001],
                "size": [0.08, 0.08, 0.001],
                "rgba": [0.14, 0.72, 0.28, 1.0],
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


def _add_nova2_arm_subtree(
    spec: mujoco.MjSpec,
    parent_frame: mujoco.MjsFrame,
    prefix: str,
    mesh_names: dict[str, str],
) -> dict[str, str]:
    """Build a single Dobot Nova 2 arm + parallel-jaw gripper directly on parent_frame."""
    # Exact ROS2 V4 / nova2.xml link tree.
    links_spec = [
        {
            "body": f"{prefix}base_link",
            "pos": [0.0, 0.0, 0.03],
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
            "range": list(NOVA2_JOINT_LIMITS[0]),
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
            "range": list(NOVA2_JOINT_LIMITS[1]),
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
            "range": list(NOVA2_JOINT_LIMITS[2]),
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
            "range": list(NOVA2_JOINT_LIMITS[3]),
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
            "range": list(NOVA2_JOINT_LIMITS[4]),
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
            "range": list(NOVA2_JOINT_LIMITS[5]),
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
            material="nova_gray",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
        # Collision proxy box (group 3, visible toggleable debug, owns link mass).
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

    # Link6 holds wrist camera and parallel-jaw gripper assembly.
    link6 = parent
    # Camera points toward grasp center along +Z with a slight tilt from wrist mount.
    cam_pos = np.array([0.0, -0.068, 0.045], dtype=np.float64)
    cam_target = np.array([0.0, 0.0, 0.22], dtype=np.float64)
    cam_quat = look_at_quat_wxyz(cam_pos, cam_target, up=np.array([0.0, -1.0, 0.0]))
    link6.add_camera(
        name=f"{prefix}wrist",
        pos=cam_pos.tolist(),
        quat=cam_quat,
        fovy=CAMERA_FOVY_DEG,
    )

    # Parallel-jaw gripper aligned with benchmark_v0 nominal 197mm TCP and 95mm stroke.
    mount = link6.add_body(name=f"{prefix}gripper_mount", pos=[0.0, 0.0, 0.0])
    mount.add_geom(
        name=f"{prefix}gripper_stem_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.07],
        size=[0.025, 0.058],
        material="gripper_dark",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    mount.add_geom(
        name=f"{prefix}gripper_stem_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.07],
        size=[0.024, 0.026, 0.055],
        rgba=[0.2, 0.7, 0.9, 0.25],
        contype=1,
        conaffinity=1,
        group=3,
        mass=0.20,
    )
    mount.add_geom(
        name=f"{prefix}gripper_palm_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.136],
        size=[0.062, 0.026, 0.010],
        material="gripper_dark",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    mount.add_geom(
        name=f"{prefix}gripper_palm_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.136],
        size=[0.062, 0.026, 0.010],
        rgba=[0.2, 0.7, 0.9, 0.25],
        contype=1,
        conaffinity=1,
        group=3,
        mass=0.15,
    )
    mount.add_site(
        name=f"{prefix}grasp_site",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, NOMINAL_TCP_OFFSET_M],
        size=[0.004],
        rgba=[0.1, 0.85, 0.2, 0.0],
    )

    finger_joints: list[str] = []
    for suffix, sign in (("a", 1.0), ("b", -1.0)):
        fbody = mount.add_body(
            name=f"{prefix}finger_{suffix}",
            pos=[sign * 0.006, 0.0, NOMINAL_TCP_OFFSET_M],
        )
        jname = f"{prefix}finger_{suffix}_slide"
        fjoint = fbody.add_joint(
            name=jname,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[sign, 0.0, 0.0],
            range=[0.0, GRIPPER_HALF_STROKE_M],
            damping=8.0,
            armature=0.01,
        )
        finger_joints.append(jname)
        fbody.add_geom(
            name=f"{prefix}finger_{suffix}_pad_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.006, 0.020, 0.026],
            material="finger_pad_mat",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
        fbody.add_geom(
            name=f"{prefix}finger_{suffix}_pad_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.006, 0.020, 0.026],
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
    # Link5 <-> gripper_mount can touch visually near flange neck; base <-> Link2/world exclude.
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


def build_xtrainer_spec(task_preset: str = "pick_place_red_cube") -> mujoco.MjSpec:
    """Construct the complete dual-arm Dobot X-Trainer MjSpec scene."""
    if task_preset not in TASK_PRESETS:
        raise ValueError(f"Unknown task_preset {task_preset!r}; choose from {list(TASK_PRESETS)}")
    preset = TASK_PRESETS[task_preset]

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
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.75, 0.75, 0.75]
    spec.visual.headlight.specular = [0.20, 0.20, 0.20]

    # Materials & Nova 2 meshes.
    spec.add_material(name="nova_gray", rgba=[0.81, 0.83, 0.91, 1.0], specular=0.35, shininess=0.4)
    spec.add_material(name="gripper_dark", rgba=[0.22, 0.25, 0.30, 1.0], specular=0.3, shininess=0.4)
    spec.add_material(name="finger_pad_mat", rgba=[0.90, 0.88, 0.82, 1.0], specular=0.1, shininess=0.2)
    spec.add_material(name="workbench_mat", rgba=[0.66, 0.65, 0.61, 1.0], specular=0.05, shininess=0.1)
    spec.add_material(name="floor_mat", rgba=[0.18, 0.19, 0.22, 1.0], specular=0.02, shininess=0.05)

    mesh_names: dict[str, str] = {}
    for link_name in ("base_link", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6"):
        mname = f"{link_name.lower()}_mesh"
        spec.add_mesh(name=mname, file=f"{link_name}.STL")
        mesh_names[link_name] = mname

    # Lighting.
    spec.worldbody.add_light(
        name="overhead_key",
        pos=[0.4, -0.2, 1.8],
        dir=[-0.2, 0.1, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.78, 0.78, 0.78],
        specular=[0.15, 0.15, 0.15],
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[-0.4, 0.3, 1.5],
        dir=[0.3, -0.2, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.35, 0.35, 0.35],
        specular=[0.05, 0.05, 0.05],
    )

    # Workbench & floor (top surface at z = 0.0).
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.75],
        size=[3.0, 3.0, 0.1],
        material="floor_mat",
        contype=1,
        conaffinity=1,
    )
    spec.worldbody.add_geom(
        name="workbench",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.05, 0.0, -0.02],
        size=[0.55, 0.65, 0.02],
        material="workbench_mat",
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[0.95, 0.005, 0.0001],
        solref=[0.006, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )

    # Target zone mat (visual + minimal height).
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

    # Overhead RealSense D405-style scene camera named "top".
    top_eye = np.array([0.52, 0.0, 0.72], dtype=np.float64)
    top_target = np.array([0.14, 0.0, 0.05], dtype=np.float64)
    spec.worldbody.add_camera(
        name="top",
        pos=top_eye.tolist(),
        quat=look_at_quat_wxyz(top_eye, top_target, up=np.array([-1.0, 0.0, 0.0])),
        fovy=CAMERA_FOVY_DEG,
    )

    # Mount left and right Nova 2 arms + grippers + wrist cameras.
    left_frame = spec.worldbody.add_frame(name="left_mount", pos=list(DEFAULT_LEFT_MOUNT))
    right_frame = spec.worldbody.add_frame(name="right_mount", pos=list(DEFAULT_RIGHT_MOUNT))
    _add_nova2_arm_subtree(spec, left_frame, "left_", mesh_names)
    _add_nova2_arm_subtree(spec, right_frame, "right_", mesh_names)

    # Manipulable tabletop objects (freejoints).
    for obj in preset.objects:
        body = spec.worldbody.add_body(name=obj["name"], pos=obj["pos"])
        body.add_freejoint(name=f"{obj['name']}_free")
        body.add_geom(
            name=f"{obj['name']}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.0],
            size=obj["size"],
            rgba=obj["rgba"],
            mass=obj["mass"],
            contype=1,
            conaffinity=1,
            condim=4,
            friction=[1.2, 0.008, 0.0002],
            solref=[0.005, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )

    return spec


def compile_xtrainer_model(task_preset: str = "pick_place_red_cube") -> tuple[mujoco.MjModel, TaskPresetSpec]:
    """Compile the MuJoCo model and return (MjModel, TaskPresetSpec)."""
    spec = build_xtrainer_spec(task_preset)
    model = spec.compile()
    return model, TASK_PRESETS[task_preset]
