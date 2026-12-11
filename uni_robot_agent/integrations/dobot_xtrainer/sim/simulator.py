"""Thread-safe MuJoCo dual-arm physics runtime, RGB-D rendering, and independent task evaluator."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from ..environment.calibration import XTrainerCalibrationManifest
from .kinematics import (
    ARMS,
    JOINTS_PER_ARM,
    XTrainerKinematics,
    camera_intrinsics,
    camera_world_from_optical,
    quat_wxyz_from_xmat,
)
from .scene import (
    CAMERA_FOVY_DEG,
    DEFAULT_LEFT_HOME,
    DEFAULT_RIGHT_HOME,
    GRIPPER_HALF_STROKE_M,
    GRIPPER_MAX_OPENING_M,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    RESET_LEFT_HOME,
    RESET_RIGHT_HOME,
    build_xtrainer_spec,
    resolve_scene_calibration,
)

CAMERA_NAMES = ("top", "left_wrist", "right_wrist")


@dataclass(frozen=True)
class CameraPerturbationConfig:
    """Optional camera calibration bias and depth noise for robustness testing."""

    extrinsic_pos_std_m: float = 0.0
    extrinsic_rot_std_deg: float = 0.0
    depth_noise_std_m: float = 0.0
    depth_bias_m: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("extrinsic_pos_std_m", "extrinsic_rot_std_deg", "depth_noise_std_m"):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{field_name} must be finite and >= 0, got {val!r}")
        if not math.isfinite(float(self.depth_bias_m)):
            raise ValueError(f"depth_bias_m must be finite, got {self.depth_bias_m!r}")

    @property
    def has_extrinsic_perturbation(self) -> bool:
        return self.extrinsic_pos_std_m > 0.0 or self.extrinsic_rot_std_deg > 0.0

    @property
    def has_depth_perturbation(self) -> bool:
        return self.depth_noise_std_m > 0.0 or self.depth_bias_m != 0.0

    @property
    def is_active(self) -> bool:
        return self.has_extrinsic_perturbation or self.has_depth_perturbation


def _rodrigues_matrix(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = rotvec / angle
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


class DobotXTrainerMuJoCoSimulator:
    """Single-worker-thread MuJoCo physics and OpenGL offscreen renderer."""

    def __init__(
        self,
        *,
        task_preset: str = "pick_place_red_cube",
        control_frequency_hz: float = 33.0,
        width: int = IMAGE_WIDTH,
        height: int = IMAGE_HEIGHT,
        scene_seed: int | None = None,
        randomize_xy_m: float = 0.0,
        camera_perturbation: CameraPerturbationConfig | None = None,
        calibration: XTrainerCalibrationManifest | Path | str | None = None,
        use_default_handeye_calibration: bool = True,
        init_pose: Literal["home", "reset"] = "reset",
    ) -> None:
        if init_pose not in ("home", "reset"):
            raise ValueError(f"init_pose must be 'home' or 'reset', got {init_pose!r}")
        self.task_preset = task_preset
        self.control_frequency_hz = float(control_frequency_hz)
        self.width = int(width)
        self.height = int(height)
        self.scene_seed = scene_seed
        self.randomize_xy_m = float(randomize_xy_m)
        self.camera_perturbation = camera_perturbation or CameraPerturbationConfig()
        self.init_pose = init_pose
        self.calibration_manifest = resolve_scene_calibration(
            calibration,
            use_default_handeye_calibration=use_default_handeye_calibration,
        )
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xtrainer-mujoco")
        self._closed = False

        self.spec = build_xtrainer_spec(
            task_preset,
            scene_seed=self.scene_seed,
            randomize_xy_m=self.randomize_xy_m,
            calibration=self.calibration_manifest,
            use_default_handeye_calibration=False,
        )
        from .scene import TASK_PRESETS

        self.preset = TASK_PRESETS[task_preset]
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)

        self.substeps_per_tick = max(1, int(round(1.0 / (self.control_frequency_hz * self.model.opt.timestep))))
        if self.init_pose == "reset":
            self.home_joints = {
                "left": np.asarray(RESET_LEFT_HOME, dtype=np.float64),
                "right": np.asarray(RESET_RIGHT_HOME, dtype=np.float64),
            }
        else:
            self.home_joints = {
                "left": np.asarray(DEFAULT_LEFT_HOME, dtype=np.float64),
                "right": np.asarray(DEFAULT_RIGHT_HOME, dtype=np.float64),
            }
        self.kin = XTrainerKinematics(self.model, home_joints=self.home_joints)

        self._arm_ctrl_idx: dict[str, list[int]] = {
            arm: [int(self.model.actuator(f"{arm}_{j}_servo").id) for j in JOINTS_PER_ARM]
            for arm in ARMS
        }
        self._finger_ctrl_idx: dict[str, list[int]] = {
            arm: [
                int(self.model.actuator(f"{arm}_finger_a_slide_servo").id),
                int(self.model.actuator(f"{arm}_finger_b_slide_servo").id),
            ]
            for arm in ARMS
        }
        self._arm_qpos_adr: dict[str, list[int]] = {
            arm: [int(self.model.joint(f"{arm}_{j}").qposadr[0]) for j in JOINTS_PER_ARM]
            for arm in ARMS
        }
        self._arm_dof_adr: list[int] = [
            int(self.model.joint(f"{arm}_{j}").dofadr[0])
            for arm in ARMS
            for j in JOINTS_PER_ARM
        ]
        self._finger_qpos_adr: dict[str, list[int]] = {
            arm: [
                int(self.model.joint(f"{arm}_finger_a_slide").qposadr[0]),
                int(self.model.joint(f"{arm}_finger_b_slide").qposadr[0]),
            ]
            for arm in ARMS
        }
        self._object_names: tuple[str, ...] = tuple(str(obj["name"]) for obj in self.preset.objects)
        self._object_geom_ids: dict[str, int] = {
            name: int(self.model.geom(f"{name}_geom").id) for name in self._object_names
        }
        # Map every collision geom belonging to an object body (or its child bodies, e.g. gears/Rubik's layers)
        # plus rotating fixture bodies like drive_gear so finger contact tracking is always complete.
        self._geom_id_to_object: dict[int, str] = {}
        tracked_roots = set(self._object_names)
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drive_gear") >= 0:
            tracked_roots.add("drive_gear")
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drawer_tray") >= 0:
            tracked_roots.add("drawer_tray")
        for gid in range(int(self.model.ngeom)):
            if int(self.model.geom_contype[gid]) == 0 and int(self.model.geom_conaffinity[gid]) == 0:
                continue
            bid = int(self.model.geom_bodyid[gid])
            while bid > 0:
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
                if bname in tracked_roots:
                    self._geom_id_to_object[gid] = str(bname)
                    break
                bid = int(self.model.body_parentid[bid])
        self._target_geom_id = self._object_geom_ids[self.preset.target_object]
        self._arm_finger_geom_ids: dict[str, set[int]] = {
            arm: {int(self.model.geom(f"{arm}_finger_{s}_pad_col").id) for s in ("a", "b")}
            for arm in ARMS
        }
        self._finger_geom_to_arm: dict[int, str] = {
            gid: arm for arm, gids in self._arm_finger_geom_ids.items() for gid in gids
        }
        self._finger_geom_ids = set(self._finger_geom_to_arm)

        self._extrinsic_deltas: dict[str, np.ndarray] = self._sample_extrinsic_deltas()
        self._depth_rng = np.random.default_rng(
            None if self.camera_perturbation.seed is None else int(self.camera_perturbation.seed) + 1009
        )

        self._renderer: mujoco.Renderer | None = None
        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[2] = 1  # Show visual meshes.
        self._scene_opt.geomgroup[3] = 0  # Hide collision debug proxies in RGB.

        self._commanded_joints: dict[str, np.ndarray] = {}
        self._commanded_grippers: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._initial_object_xyz: dict[str, np.ndarray] = {}
        self._object_lifted_max_z_m: dict[str, float] = {}
        self._object_contacted_arms: dict[str, set[str]] = {name: set() for name in tracked_roots}
        self._initial_target_xyz = np.zeros(3, dtype=np.float64)
        self._lifted_max_z_m = 0.0
        self._had_finger_contact = False
        self._thread_caps: dict[str, dict[str, Any]] = {}
        self._draw_tracker: dict[str, Any] | None = None
        self._gear_tracker: dict[str, Any] | None = None
        self._rubiks_tracker: dict[str, Any] | None = None
        self._drawer_tracker: dict[str, Any] | None = None
        for obj in self.preset.objects:
            kind_l = str(obj.get("kind", "")).lower()
            if kind_l == "bottle_cap" and obj.get("attached_to"):
                cname = str(obj["name"])
                spin_j = self.model.joint(f"{cname}_thread_spin")
                slide_j = self.model.joint(f"{cname}_thread_slide")
                weld_id = int(
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{cname}_thread_weld")
                )
                self._thread_caps[cname] = {
                    "spin_qpos_adr": int(spin_j.qposadr[0]),
                    "slide_qpos_adr": int(slide_j.qposadr[0]),
                    "weld_eq_id": weld_id,
                    "threshold_rad": float(obj.get("unscrew_threshold_rad", 2.95)),
                    "unscrewed": False,
                    "max_spin_rad": 0.0,
                }
            elif kind_l == "rubiks_cube":
                rname = str(obj["name"])
                self._rubiks_tracker = {
                    "object": rname,
                    "u_qpos_adr": int(self.model.joint(f"{rname}_u_spin").qposadr[0]),
                    "d_qpos_adr": int(self.model.joint(f"{rname}_d_spin").qposadr[0]),
                    "u_dof_adr": int(self.model.joint(f"{rname}_u_spin").dofadr[0]),
                    "d_dof_adr": int(self.model.joint(f"{rname}_d_spin").dofadr[0]),
                    "initial_u_spin_rad": float(obj.get("initial_u_spin_rad", math.pi / 2.0)),
                    "initial_d_spin_rad": float(obj.get("initial_d_spin_rad", -math.pi / 2.0)),
                }

        for fx in self.preset.fixtures:
            ftype = str(fx.get("type", "")).lower()
            if ftype == "whiteboard":
                ink_gids: list[int] = []
                for k in range(int(fx.get("ink_dot_count", 180))):
                    gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"ink_dot_{k}"))
                    if gid >= 0:
                        ink_gids.append(gid)
                pos = [float(v) for v in fx["pos"]]
                hs = [float(v) for v in fx["half_size"]]
                self._draw_tracker = {
                    "tip_site_id": int(self.model.site(f"{self.preset.target_object}_tip").id),
                    "board_center_xy": (pos[0], pos[1]),
                    "board_half_xy": (hs[0], hs[1]),
                    "board_top_z": pos[2] + hs[2],
                    "ink_gids": ink_gids,
                    "next_ink_idx": 0,
                    "points": [],
                    "total_ink_length_m": 0.0,
                }
            elif ftype == "gear_board":
                drive_j = self.model.joint("drive_gear_spin")
                self._gear_tracker = {
                    "object": self.preset.target_object,
                    "drive_qpos_adr": int(drive_j.qposadr[0]),
                    "target_shaft_xy": (float(fx["target_shaft_xy"][0]), float(fx["target_shaft_xy"][1])),
                    "board_top_z": float(fx.get("board_top_z", 0.012)),
                    "last_drive_rad": None,
                    "last_driven_yaw": None,
                    "drive_spin_while_seated_rad": 0.0,
                    "driven_spin_while_seated_rad": 0.0,
                    "drive_net_while_seated_rad": 0.0,
                    "driven_net_while_seated_rad": 0.0,
                    "ever_seated": False,
                }
            elif ftype == "drawer_cabinet":
                dj = self.model.joint("drawer_slide")
                self._drawer_tracker = {
                    "joint_name": "drawer_slide",
                    "body_name": "drawer_tray",
                    "qpos_adr": int(dj.qposadr[0]),
                    "max_open_m": 0.0,
                }

        self._worker.submit(self._init_on_worker).result()

    def _sample_extrinsic_deltas(self) -> dict[str, np.ndarray]:
        cfg = self.camera_perturbation
        if not cfg.has_extrinsic_perturbation:
            return {name: np.eye(4, dtype=np.float64) for name in CAMERA_NAMES}
        rng = np.random.default_rng(cfg.seed)
        deltas: dict[str, np.ndarray] = {}
        pos_std = float(cfg.extrinsic_pos_std_m)
        rot_std = math.radians(float(cfg.extrinsic_rot_std_deg))
        for name in CAMERA_NAMES:
            t_delta = np.eye(4, dtype=np.float64)
            if pos_std > 0.0:
                dt = np.clip(rng.normal(0.0, pos_std, size=3), -3.0 * pos_std, 3.0 * pos_std)
                t_delta[:3, 3] = dt
            if rot_std > 0.0:
                rv = np.clip(rng.normal(0.0, rot_std, size=3), -3.0 * rot_std, 3.0 * rot_std)
                t_delta[:3, :3] = _rodrigues_matrix(rv)
            deltas[name] = t_delta
        return deltas

    def _init_on_worker(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if self._rubiks_tracker is not None:
            self.data.qpos[self._rubiks_tracker["u_qpos_adr"]] = self._rubiks_tracker["initial_u_spin_rad"]
            self.data.qpos[self._rubiks_tracker["d_qpos_adr"]] = self._rubiks_tracker["initial_d_spin_rad"]
        self._solve_clean_home_if_needed()
        for arm in ARMS:
            q = self.home_joints[arm]
            for adr, cidx, val in zip(self._arm_qpos_adr[arm], self._arm_ctrl_idx[arm], q, strict=True):
                self.data.qpos[adr] = float(val)
                self.data.ctrl[cidx] = float(val)
            for adr, cidx in zip(self._finger_qpos_adr[arm], self._finger_ctrl_idx[arm], strict=True):
                self.data.qpos[adr] = GRIPPER_HALF_STROKE_M
                self.data.ctrl[cidx] = GRIPPER_HALF_STROKE_M
            self._commanded_joints[arm] = q.copy()
            self._commanded_grippers[arm] = 1.0

        # Let tabletop objects settle cleanly under gravity.
        for _ in range(60):
            mujoco.mj_step1(self.model, self.data)
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self._arm_dof_adr] = self.data.qfrc_bias[self._arm_dof_adr]
            mujoco.mj_step2(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        for name in self._object_names:
            pos = np.asarray(self.data.body(name).xpos, dtype=np.float64).copy()
            self._initial_object_xyz[name] = pos
            self._object_lifted_max_z_m[name] = float(pos[2])
            self._object_contacted_arms[name] = set()
        for info in self._thread_caps.values():
            info["unscrewed"] = False
            info["max_spin_rad"] = float(self.data.qpos[info["spin_qpos_adr"]])
        self._initial_target_xyz = self._initial_object_xyz[self.preset.target_object].copy()
        self._lifted_max_z_m = float(self._initial_target_xyz[2])
        self._had_finger_contact = False

        # Create persistent offscreen GL context on the worker thread.
        self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

    def _solve_clean_home_if_needed(self) -> None:
        """Ensure home joints keep grippers straight down with both wrist D405 cameras facing inward."""
        if self.init_pose == "reset":
            self.kin.home_joints = {arm: q.copy() for arm, q in self.home_joints.items()}
            return
        home_targets = (
            ("left", [0.04, 0.22, 0.23], np.diag([1.0, -1.0, -1.0])),
            ("right", [0.04, -0.22, 0.23], np.diag([-1.0, 1.0, -1.0])),
        )
        for arm, pos, target_r in home_targets:
            q_target = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(q_target, target_r.reshape(-1))
            res = self.kin.solve_ik(
                arm,
                pos,
                q_target.tolist(),
                self.home_joints[arm],
                mode="native",
                max_joint_delta_rad=3.14,
            )
            if res["accepted"]:
                self.home_joints[arm] = res["joints"].copy()
        self.kin.home_joints = {arm: q.copy() for arm, q in self.home_joints.items()}

    def _run(self, fn):
        if self._closed:
            raise RuntimeError("MuJoCo simulator has been closed")
        return self._worker.submit(fn).result()

    def read_state_snapshot(self) -> dict[str, Any]:
        return self._run(self._read_state_locked)

    def _read_state_locked(self) -> dict[str, Any]:
        arms: dict[str, dict[str, Any]] = {}
        for arm in ARMS:
            q = [float(self.data.qpos[adr]) for adr in self._arm_qpos_adr[arm]]
            site = self.data.site(f"{arm}_grasp_site")
            fa = float(self.data.qpos[self._finger_qpos_adr[arm][0]])
            fb = float(self.data.qpos[self._finger_qpos_adr[arm][1]])
            opening_m = max(0.0, fa + fb)
            normalized = float(np.clip(opening_m / GRIPPER_MAX_OPENING_M, 0.0, 1.0))
            applied_cmd = float(
                np.clip(
                    (self.data.ctrl[self._finger_ctrl_idx[arm][0]] + self.data.ctrl[self._finger_ctrl_idx[arm][1]])
                    / GRIPPER_MAX_OPENING_M,
                    0.0,
                    1.0,
                )
            )
            cmd = float(self._commanded_grippers[arm])
            arms[arm] = {
                "control_pose": {
                    "position": np.asarray(site.xpos, dtype=np.float64).tolist(),
                    "quaternion": quat_wxyz_from_xmat(site.xmat),
                },
                "joints": q,
                "gripper": normalized,
                "gripper_command": cmd,
                "metadata": {
                    "gripper_opening_m": opening_m,
                    "gripper_target_opening_m": cmd * GRIPPER_MAX_OPENING_M,
                    "gripper_applied_command": applied_cmd,
                    "gripper_applied_target_opening_m": applied_cmd * GRIPPER_MAX_OPENING_M,
                    "gripper_opening_measured": True,
                },
            }
        return {"arms": arms}

    def check_collision(self, q_left: np.ndarray | list[float], q_right: np.ndarray | list[float]) -> tuple[bool, list[str]]:
        return self._run(lambda: self.kin.check_collision(q_left, q_right, self.data))

    def solve_ik_pose(
        self,
        arm: str,
        target_pos: list[float],
        target_quat_wxyz: list[float],
        *,
        mode: str = "native",
        max_joint_delta_rad: float = 0.55,
    ) -> dict[str, Any]:
        def _solve():
            q_init = np.array([self.data.qpos[adr] for adr in self._arm_qpos_adr[arm]], dtype=np.float64)
            return self.kin.solve_ik(
                arm,
                target_pos,
                target_quat_wxyz,
                q_init,
                mode=mode,
                max_joint_delta_rad=max_joint_delta_rad,
            )

        return self._run(_solve)

    def solve_goal_region(
        self,
        arm: str,
        goal_pos: list[float],
        goal_quat_wxyz: list[float],
        pos_tol_m: float,
        rot_tol_rad: float,
    ) -> dict[str, Any]:
        def _solve():
            q_init = np.array([self.data.qpos[adr] for adr in self._arm_qpos_adr[arm]], dtype=np.float64)
            return self.kin.solve_goal_region(
                arm,
                q_init,
                goal_pos,
                goal_quat_wxyz,
                pos_tol_m,
                rot_tol_rad,
                self.data,
            )

        return self._run(_solve)

    def preview_joints(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        def _preview():
            trajectory = []
            for idx, arms in enumerate(rows):
                item: dict[str, Any] = {"index": idx}
                for arm in ARMS:
                    target = arms[arm]
                    fk = self.kin.fk(arm, target["joints"])
                    item[arm] = {
                        **fk,
                        "gripper_opening": float(target["gripper"]),
                        "gripper_closed": bool(target["gripper"] < 0.5),
                    }
                trajectory.append(item)
            return {
                "trajectory": trajectory,
                "physical_steps": 0,
                "frame": "world",
                "control_frames": {arm: f"{arm}_grasp_site" for arm in ARMS},
                "interpretation": "kinematic_targets_not_object_future",
            }

        return self._run(_preview)

    def step_targets(self, targets: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Advance physics toward per-arm joint & gripper targets across one control tick."""

        def _step():
            start_ctrl = self.data.ctrl.copy()
            goal_ctrl = self.data.ctrl.copy()
            for arm in ARMS:
                joints = np.asarray(targets[arm]["joints"], dtype=np.float64)
                grip_norm = float(np.clip(targets[arm]["gripper"], 0.0, 1.0))
                self._commanded_joints[arm] = joints.copy()
                self._commanded_grippers[arm] = grip_norm
                for cidx, val in zip(self._arm_ctrl_idx[arm], joints, strict=True):
                    goal_ctrl[cidx] = float(val)
                slide_m = grip_norm * GRIPPER_HALF_STROKE_M
                for cidx in self._finger_ctrl_idx[arm]:
                    goal_ctrl[cidx] = slide_m

            ramp_steps = max(1, int(round(0.35 * self.substeps_per_tick)))
            for sub in range(1, self.substeps_per_tick + 1):
                alpha = min(1.0, float(sub) / float(ramp_steps))
                self.data.ctrl[:] = (1.0 - alpha) * start_ctrl + alpha * goal_ctrl
                mujoco.mj_step1(self.model, self.data)
                self.data.qfrc_applied[:] = 0.0
                self.data.qfrc_applied[self._arm_dof_adr] = self.data.qfrc_bias[self._arm_dof_adr]
                if self._rubiks_tracker is not None:
                    # Realistic 4-fold magnetic speedcube detent snapping U/D layers at 0/±90/±180 deg.
                    rt = self._rubiks_tracker
                    self.data.qfrc_applied[rt["u_dof_adr"]] = -0.025 * math.sin(4.0 * float(self.data.qpos[rt["u_qpos_adr"]]))
                    self.data.qfrc_applied[rt["d_dof_adr"]] = -0.025 * math.sin(4.0 * float(self.data.qpos[rt["d_qpos_adr"]]))
                mujoco.mj_step2(self.model, self.data)
                self._record_private_physics_events()

            self.data.qfrc_applied[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            return self._read_state_locked()

        return self._run(_step)

    def _record_private_physics_events(self) -> None:
        for info in self._thread_caps.values():
            if not info["unscrewed"]:
                spin_rad = float(self.data.qpos[info["spin_qpos_adr"]])
                if math.isfinite(spin_rad):
                    info["max_spin_rad"] = max(float(info["max_spin_rad"]), spin_rad)
                    if spin_rad >= float(info["threshold_rad"]):
                        self.data.eq_active[info["weld_eq_id"]] = 0
                        info["unscrewed"] = True
        if self._drawer_tracker is not None:
            dq = float(self.data.qpos[self._drawer_tracker["qpos_adr"]])
            if math.isfinite(dq):
                self._drawer_tracker["max_open_m"] = max(float(self._drawer_tracker["max_open_m"]), dq)
        for name in self._object_names:
            obj_pos = np.asarray(self.data.body(name).xpos, dtype=np.float64)
            if np.isfinite(obj_pos).all():
                self._object_lifted_max_z_m[name] = max(self._object_lifted_max_z_m[name], float(obj_pos[2]))
        self._lifted_max_z_m = self._object_lifted_max_z_m[self.preset.target_object]
        for idx in range(int(self.data.ncon)):
            c = self.data.contact[idx]
            g1, g2 = int(c.geom1), int(c.geom2)
            obj_name = self._geom_id_to_object.get(g1)
            arm_name = self._finger_geom_to_arm.get(g2)
            if obj_name is None or arm_name is None:
                obj_name = self._geom_id_to_object.get(g2)
                arm_name = self._finger_geom_to_arm.get(g1)
            if obj_name is not None and arm_name is not None:
                self._object_contacted_arms[obj_name].add(arm_name)
                if obj_name == self.preset.target_object:
                    self._had_finger_contact = True

        # Live ink stamping for draw_with_pen when the grasped marker tip touches the whiteboard.
        if self._draw_tracker is not None and self._had_finger_contact:
            dt = self._draw_tracker
            tip = np.asarray(self.data.site_xpos[dt["tip_site_id"]], dtype=np.float64)
            bx, by = dt["board_center_xy"]
            hx, hy = dt["board_half_xy"]
            tz = float(dt["board_top_z"])
            if (
                np.isfinite(tip).all()
                and abs(float(tip[0]) - bx) <= hx
                and abs(float(tip[1]) - by) <= hy
                and (tz - 0.005) <= float(tip[2]) <= (tz + 0.009)
            ):
                pts = dt["points"]
                pt_xy = (float(tip[0]), float(tip[1]))
                if not pts:
                    pts.append(pt_xy)
                    if dt["next_ink_idx"] < len(dt["ink_gids"]):
                        gid = dt["ink_gids"][dt["next_ink_idx"]]
                        self.model.geom_pos[gid] = [pt_xy[0], pt_xy[1], tz + 0.0005]
                        dt["next_ink_idx"] += 1
                else:
                    dist = math.hypot(pt_xy[0] - pts[-1][0], pt_xy[1] - pts[-1][1])
                    if dist >= 0.003:
                        if dist <= 0.035:
                            dt["total_ink_length_m"] += dist
                        pts.append(pt_xy)
                        if dt["next_ink_idx"] < len(dt["ink_gids"]):
                            gid = dt["ink_gids"][dt["next_ink_idx"]]
                            self.model.geom_pos[gid] = [pt_xy[0], pt_xy[1], tz + 0.0005]
                            dt["next_ink_idx"] += 1

        # Live gear seating & coupled mesh rotation tracking for fit_gears.
        if self._gear_tracker is not None:
            gt = self._gear_tracker
            g_pos = np.asarray(self.data.body(gt["object"]).xpos, dtype=np.float64)
            g_xmat = np.asarray(self.data.body(gt["object"]).xmat, dtype=np.float64).reshape(3, 3)
            g_up_z = float(g_xmat[2, 2])
            sx, sy = gt["target_shaft_xy"]
            seat_xy = math.hypot(float(g_pos[0]) - sx, float(g_pos[1]) - sy)
            tz = float(gt["board_top_z"])
            seated_now = seat_xy <= 0.011 and g_up_z >= 0.94 and (tz + 0.004) <= float(g_pos[2]) <= (tz + 0.016)
            drive_ang = float(self.data.qpos[gt["drive_qpos_adr"]])
            driven_yaw = float(math.atan2(g_xmat[1, 0], g_xmat[0, 0]))
            if seated_now:
                gt["ever_seated"] = True
                if gt["last_drive_rad"] is not None and gt["last_driven_yaw"] is not None:
                    d_drive = drive_ang - float(gt["last_drive_rad"])
                    d_driven = math.atan2(
                        math.sin(driven_yaw - float(gt["last_driven_yaw"])),
                        math.cos(driven_yaw - float(gt["last_driven_yaw"])),
                    )
                    if abs(d_drive) < 0.5 and abs(d_driven) < 0.5:
                        gt["drive_spin_while_seated_rad"] += abs(d_drive)
                        gt["driven_spin_while_seated_rad"] += abs(d_driven)
                        gt["drive_net_while_seated_rad"] += d_drive
                        gt["driven_net_while_seated_rad"] += d_driven
                gt["last_drive_rad"] = drive_ang
                gt["last_driven_yaw"] = driven_yaw
            else:
                gt["last_drive_rad"] = None
                gt["last_driven_yaw"] = None

    def render_cameras(
        self,
        cameras: list[str],
        *,
        include_depth: bool = True,
        include_calibration: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Render RGB (+ optional metric depth & camera calibration) from one frozen state."""

        def _render():
            assert self._renderer is not None
            mujoco.mj_forward(self.model, self.data)
            cfg = self.camera_perturbation
            out: dict[str, dict[str, Any]] = {}
            for name in cameras:
                self._renderer.disable_depth_rendering()
                self._renderer.update_scene(self.data, camera=name, scene_option=self._scene_opt)
                rgb = self._renderer.render().copy()

                depth_m = None
                if include_depth:
                    self._renderer.enable_depth_rendering()
                    self._renderer.update_scene(self.data, camera=name, scene_option=self._scene_opt)
                    depth_m = self._renderer.render().astype(np.float32).copy()
                    self._renderer.disable_depth_rendering()
                    if cfg.has_depth_perturbation:
                        valid = np.isfinite(depth_m) & (depth_m > 0.01) & (depth_m < 10.0)
                        noise = (
                            self._depth_rng.normal(0.0, float(cfg.depth_noise_std_m), size=depth_m.shape).astype(np.float32)
                            if cfg.depth_noise_std_m > 0.0
                            else np.float32(0.0)
                        )
                        perturbed = np.clip(depth_m + np.float32(cfg.depth_bias_m) + noise, np.float32(0.01), np.float32(10.0))
                        depth_m = np.where(valid, perturbed, depth_m)

                intrinsic = (
                    camera_intrinsics(self.model, name, width=self.width, height=self.height)
                    if include_calibration
                    else None
                )
                extrinsic = camera_world_from_optical(self.data, name) if include_calibration else None
                if extrinsic is not None and cfg.has_extrinsic_perturbation:
                    extrinsic = extrinsic @ self._extrinsic_deltas[name]
                cal_source = (
                    "mujoco_pinhole_perturbed"
                    if cfg.has_extrinsic_perturbation
                    else "mujoco_pinhole_exact"
                )
                cal_meta = (
                    {
                        "status": "valid",
                        "source": cal_source,
                        "fovy_deg": float(self.model.cam(name).fovy[0]),
                        "pixel_coordinates": "row_col_center",
                    }
                    if include_calibration
                    else {"status": "disabled", "reason": "Camera calibration disabled"}
                )
                out[name] = {
                    "rgb": rgb,
                    "depth_m": depth_m,
                    "intrinsic_K": intrinsic,
                    "T_world_from_optical": extrinsic,
                    "calibration": cal_meta,
                }
            return out

        return self._run(_render)

    def object_world_pose(self, object_name: str) -> list[float]:
        """Private ground-truth helper for external tests and final evaluator (never model-visible)."""

        def _read():
            mujoco.mj_forward(self.model, self.data)
            return np.asarray(self.data.body(object_name).xpos, dtype=np.float64).tolist()

        return self._run(_read)

    def target_object_world_pose(self) -> list[float]:
        """Private ground-truth helper for external tests and final evaluator (never model-visible)."""
        return self.object_world_pose(self.preset.target_object)

    def thread_status(self) -> dict[str, dict[str, Any]]:
        """Private ground-truth helper returning threaded cap spin/disengagement state."""

        def _read():
            out: dict[str, dict[str, Any]] = {}
            for cname, info in self._thread_caps.items():
                out[cname] = {
                    "spin_rad": round(float(self.data.qpos[info["spin_qpos_adr"]]), 5),
                    "spin_deg": round(math.degrees(float(self.data.qpos[info["spin_qpos_adr"]])), 2),
                    "slide_m": round(float(self.data.qpos[info["slide_qpos_adr"]]), 5),
                    "max_spin_rad": round(float(info["max_spin_rad"]), 5),
                    "threshold_rad": float(info["threshold_rad"]),
                    "unscrewed": bool(info["unscrewed"]),
                    "weld_active": bool(self.data.eq_active[info["weld_eq_id"]]),
                }
            return out

        return self._run(_read)

    def _effective_goals(self) -> tuple[dict[str, Any], ...]:
        if self.preset.goals:
            return self.preset.goals
        return (
            {
                "type": "zone",
                "object": self.preset.target_object,
                "zone_center_xy": self.preset.target_zone_center_xy,
                "zone_half_size_xy": self.preset.target_zone_half_size_xy,
                "object_half_height_m": self.preset.object_half_height_m,
            },
        )

    def _evaluate_single_goal(
        self,
        goal: dict[str, Any],
        left_site: np.ndarray,
        right_site: np.ndarray,
        state_now: dict[str, Any],
    ) -> dict[str, Any]:
        obj_name = str(goal["object"])
        obj_pos = np.asarray(self.data.body(obj_name).xpos, dtype=np.float64)
        obj_vel = np.asarray(self.data.joint(f"{obj_name}_free").qvel[:3], dtype=np.float64)
        speed_mps = float(np.linalg.norm(obj_vel))
        min_arm_dist = float(min(np.linalg.norm(left_site - obj_pos), np.linalg.norm(right_site - obj_pos)))
        released = min_arm_dist > 0.065 or all(state_now["arms"][a]["gripper"] >= 0.45 for a in ARMS)

        init_xyz = self._initial_object_xyz[obj_name]
        lifted_max_z = float(self._object_lifted_max_z_m[obj_name])
        lifted = lifted_max_z >= float(init_xyz[2]) + 0.020
        contacted = sorted(self._object_contacted_arms[obj_name])
        had_contact = len(contacted) > 0
        required_arms = tuple(goal.get("require_arms", ()))
        arms_satisfied = set(required_arms) <= set(contacted)

        gtype = str(goal.get("type", "zone"))
        if gtype == "draw_shape":
            dt = self._draw_tracker or {"points": [], "total_ink_length_m": 0.0, "next_ink_idx": 0}
            pts = list(dt["points"])
            verts = [[float(v[0]), float(v[1])] for v in goal["vertices_xy"]]
            v_tol = float(goal.get("vertex_tolerance_m", 0.016))
            e_tol = float(goal.get("edge_tolerance_m", 0.016))
            min_cov = float(goal.get("min_edge_coverage", 0.72))
            min_len = float(goal.get("min_ink_length_m", 0.20))

            verts_visited: list[bool] = []
            for vx, vy in verts:
                hit = any(math.hypot(px - vx, py - vy) <= v_tol for px, py in pts)
                verts_visited.append(hit)

            edge_coverages: list[float] = []
            n_bins = 12
            for vi in range(len(verts)):
                x0, y0 = verts[vi]
                x1, y1 = verts[(vi + 1) % len(verts)]
                covered = 0
                for bi in range(n_bins):
                    t = (bi + 0.5) / n_bins
                    sx = x0 + t * (x1 - x0)
                    sy = y0 + t * (y1 - y0)
                    if any(math.hypot(px - sx, py - sy) <= e_tol for px, py in pts):
                        covered += 1
                edge_coverages.append(covered / float(n_bins))

            total_len = float(dt["total_ink_length_m"])
            all_verts = bool(verts_visited and all(verts_visited))
            edges_ok = bool(edge_coverages and min(edge_coverages) >= min_cov)
            len_ok = total_len >= min_len
            lifted_ok = lifted_max_z >= float(init_xyz[2]) + 0.020
            settled = speed_mps < 0.10
            success = bool(had_contact and lifted_ok and all_verts and edges_ok and len_ok and released and settled)
            return {
                "type": "draw_shape",
                "object": obj_name,
                "success": success,
                "ink_point_count": len(pts),
                "ink_dots_rendered": int(dt["next_ink_idx"]),
                "total_ink_length_m": round(total_len, 4),
                "vertices_visited": verts_visited,
                "all_vertices_visited": all_verts,
                "edge_coverages": [round(c, 3) for c in edge_coverages],
                "min_edge_coverage": round(min(edge_coverages) if edge_coverages else 0.0, 3),
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "distance_to_target_xy_m": 0.0 if all_verts else 1.0,
                "in_target_zone": bool(all_verts and edges_ok),
                "resting_on_table": bool(float(obj_pos[2]) <= 0.14),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted_ok),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": list(required_arms),
                "required_arms_satisfied": bool(arms_satisfied),
            }

        if gtype == "fit_and_mesh_gears":
            gt = self._gear_tracker or {}
            sx, sy = [float(v) for v in goal["target_shaft_xy"]]
            board_top_z = float(goal.get("board_top_z_m", 0.012))
            gear_hh = float(goal.get("gear_half_height_m", 0.008))
            seat_xy_tol = float(goal.get("seat_xy_tolerance_m", 0.008))
            seat_z_tol = float(goal.get("seat_z_tolerance_m", 0.007))
            min_drive_spin = float(goal.get("min_drive_spin_rad", 0.60))
            min_driven_spin = float(goal.get("min_driven_spin_rad", 0.42))

            dist_xy = float(math.hypot(float(obj_pos[0]) - sx, float(obj_pos[1]) - sy))
            xmat = np.asarray(self.data.body(obj_name).xmat, dtype=np.float64).reshape(3, 3)
            gear_up_z = float(xmat[2, 2])
            seated_xy = dist_xy <= seat_xy_tol
            seated_z = abs(float(obj_pos[2]) - (board_top_z + gear_hh)) <= seat_z_tol
            gear_upright = gear_up_z >= 0.95
            gear_seated = bool(seated_xy and seated_z and gear_upright)

            drive_spin = float(gt.get("drive_spin_while_seated_rad", 0.0))
            driven_spin = float(gt.get("driven_spin_while_seated_rad", 0.0))
            drive_net = float(gt.get("drive_net_while_seated_rad", 0.0))
            driven_net = float(gt.get("driven_net_while_seated_rad", 0.0))
            counter_rotated = (drive_net * driven_net) < -(0.12 * 0.12)
            drive_arms = sorted(self._object_contacted_arms.get("drive_gear", set()))
            drive_contacted = len(drive_arms) >= 1
            mesh_verified = bool(
                drive_contacted
                and drive_spin >= min_drive_spin
                and driven_spin >= min_driven_spin
                and counter_rotated
            )
            settled = speed_mps < 0.08
            lifted_ok = lifted_max_z >= float(init_xyz[2]) + 0.025
            success = bool(had_contact and lifted_ok and gear_seated and mesh_verified and released and settled)
            return {
                "type": "fit_and_mesh_gears",
                "object": obj_name,
                "success": success,
                "gear_seated": gear_seated,
                "seated_xy": seated_xy,
                "seated_z": seated_z,
                "gear_upright": gear_upright,
                "gear_up_z": round(gear_up_z, 5),
                "drive_gear_contacted_arms": drive_arms,
                "drive_spin_while_seated_deg": round(math.degrees(drive_spin), 2),
                "driven_spin_while_seated_deg": round(math.degrees(driven_spin), 2),
                "drive_net_deg": round(math.degrees(drive_net), 2),
                "driven_net_deg": round(math.degrees(driven_net), 2),
                "counter_rotated": bool(counter_rotated),
                "mesh_verified": mesh_verified,
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "distance_to_target_xy_m": round(dist_xy, 5),
                "in_target_zone": gear_seated,
                "resting_on_table": bool(seated_z),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted_ok),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": list(required_arms),
                "required_arms_satisfied": bool(arms_satisfied),
            }

        if gtype == "solve_rubiks_cube":
            rt = self._rubiks_tracker or {}
            tol_rad = float(goal.get("angle_tolerance_rad", 0.22))
            obj_hh = float(goal.get("object_half_height_m", 0.030))
            pad_top_z = float(goal.get("pad_top_z_m", 0.0))
            u_rad = float(self.data.qpos[rt["u_qpos_adr"]]) if "u_qpos_adr" in rt else math.pi
            d_rad = float(self.data.qpos[rt["d_qpos_adr"]]) if "d_qpos_adr" in rt else math.pi
            u_err = abs(math.atan2(math.sin(u_rad), math.cos(u_rad)))
            d_err = abs(math.atan2(math.sin(d_rad), math.cos(d_rad)))
            u_solved = u_err <= tol_rad
            d_solved = d_err <= tol_rad
            xmat = np.asarray(self.data.body(obj_name).xmat, dtype=np.float64).reshape(3, 3)
            # Cube may finish resting flat on any of its 6 faces on the pedestal or workbench.
            cube_up_z = float(xmat[2, 2])
            cube_flat = float(np.max(np.abs(xmat[2, :]))) >= 0.94
            resting_on_table = 0.018 <= float(obj_pos[2]) <= (pad_top_z + obj_hh + 0.015)
            settled = speed_mps < 0.08
            bimanual_contact = len(set(contacted)) >= 2
            success = bool(u_solved and d_solved and cube_flat and resting_on_table and settled and released and bimanual_contact)
            return {
                "type": "solve_rubiks_cube",
                "object": obj_name,
                "success": success,
                "u_layer_angle_deg": round(math.degrees(u_rad), 2),
                "d_layer_angle_deg": round(math.degrees(d_rad), 2),
                "u_layer_error_deg": round(math.degrees(u_err), 2),
                "d_layer_error_deg": round(math.degrees(d_err), 2),
                "u_layer_solved": bool(u_solved),
                "d_layer_solved": bool(d_solved),
                "cube_up_z": round(cube_up_z, 5),
                "cube_flat": bool(cube_flat),
                "bimanual_contact": bool(bimanual_contact),
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "distance_to_target_xy_m": round(float(math.hypot(float(obj_pos[0]) - 0.04, float(obj_pos[1]))), 5),
                "in_target_zone": bool(u_solved and d_solved),
                "resting_on_table": bool(resting_on_table),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted_max_z >= float(init_xyz[2]) + 0.015),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": ["left", "right"],
                "required_arms_satisfied": bool(bimanual_contact),
            }

        if gtype == "unscrew_cap":
            bottle_name = str(goal["bottle_object"])
            bottle_pos = np.asarray(self.data.body(bottle_name).xpos, dtype=np.float64)
            bottle_xmat = np.asarray(self.data.body(bottle_name).xmat, dtype=np.float64).reshape(3, 3)
            bottle_up_z = float(bottle_xmat[2, 2])
            bottle_vel = np.asarray(self.data.joint(f"{bottle_name}_free").qvel[:3], dtype=np.float64)
            bottle_speed = float(np.linalg.norm(bottle_vel))
            bottle_upright = bottle_up_z >= 0.92 and 0.050 <= float(bottle_pos[2]) <= 0.088 and bottle_speed < 0.08

            thread_info = self._thread_caps.get(obj_name, {})
            cap_unscrewed = bool(thread_info.get("unscrewed", False))
            max_spin_rad = float(thread_info.get("max_spin_rad", 0.0))
            threshold_rad = float(goal.get("unscrew_threshold_rad", thread_info.get("threshold_rad", 2.95)))

            zx, zy = goal["zone_center_xy"]
            hx, hy = goal["zone_half_size_xy"]
            obj_hh = float(goal.get("object_half_height_m", 0.013))
            dx = abs(float(obj_pos[0]) - float(zx))
            dy = abs(float(obj_pos[1]) - float(zy))
            dist_xy = float(math.hypot(dx, dy))
            in_target_zone = dx <= float(hx) and dy <= float(hy)
            resting_on_table = 0.005 <= float(obj_pos[2]) <= (obj_hh + 0.025)
            settled = speed_mps < 0.08
            cap_detached = float(math.hypot(float(obj_pos[0] - bottle_pos[0]), float(obj_pos[1] - bottle_pos[1]))) >= 0.075

            bottle_arms = sorted(self._object_contacted_arms.get(bottle_name, set()))
            bimanual_contact = bool(
                len(bottle_arms) >= 1 and len(contacted) >= 1 and len(set(bottle_arms) | set(contacted)) >= 2
            )
            lifted_off = lifted_max_z >= float(init_xyz[2]) + 0.015
            success = bool(
                cap_unscrewed
                and cap_detached
                and in_target_zone
                and resting_on_table
                and settled
                and bottle_upright
                and released
                and lifted_off
                and bimanual_contact
            )
            return {
                "type": "unscrew_cap",
                "object": obj_name,
                "bottle_object": bottle_name,
                "success": success,
                "cap_unscrewed": cap_unscrewed,
                "cap_detached": cap_detached,
                "max_thread_spin_rad": round(max_spin_rad, 5),
                "max_thread_spin_deg": round(math.degrees(max_spin_rad), 2),
                "unscrew_threshold_rad": threshold_rad,
                "bottle_upright": bottle_upright,
                "bottle_up_z": round(bottle_up_z, 5),
                "bottle_final_xyz": np.round(bottle_pos, 5).tolist(),
                "bottle_contacted_arms": bottle_arms,
                "bimanual_contact": bimanual_contact,
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "target_zone_center_xy": [float(zx), float(zy)],
                "target_zone_half_size_xy": [float(hx), float(hy)],
                "distance_to_target_xy_m": round(dist_xy, 5),
                "in_target_zone": bool(in_target_zone),
                "resting_on_table": bool(resting_on_table),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted_off),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": list(required_arms),
                "required_arms_satisfied": bool(bimanual_contact),
            }

        if gtype == "stack":
            base_name = str(goal["base_object"])
            base_pos = np.asarray(self.data.body(base_name).xpos, dtype=np.float64)
            base_vel = np.asarray(self.data.joint(f"{base_name}_free").qvel[:3], dtype=np.float64)
            base_speed = float(np.linalg.norm(base_vel))
            obj_hh = float(goal.get("object_half_height_m", 0.025))
            base_hh = float(goal.get("base_half_height_m", 0.025))
            xy_tol = float(goal.get("xy_tolerance_m", 0.032))
            z_tol = float(goal.get("z_tolerance_m", 0.015))
            dist_xy = float(math.hypot(float(obj_pos[0] - base_pos[0]), float(obj_pos[1] - base_pos[1])))
            expected_dz = base_hh + obj_hh
            actual_dz = float(obj_pos[2] - base_pos[2])
            base_resting = 0.015 <= float(base_pos[2]) <= (base_hh + 0.025)
            aligned_xy = dist_xy <= xy_tol
            stacked_z = abs(actual_dz - expected_dz) <= z_tol
            settled = speed_mps < 0.08 and base_speed < 0.08
            success = bool(
                base_resting
                and aligned_xy
                and stacked_z
                and settled
                and released
                and lifted
                and had_contact
                and arms_satisfied
            )
            return {
                "type": "stack",
                "object": obj_name,
                "base_object": base_name,
                "success": success,
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "base_final_xyz": np.round(base_pos, 5).tolist(),
                "distance_to_target_xy_m": round(dist_xy, 5),
                "in_target_zone": bool(aligned_xy and stacked_z),
                "aligned_xy": bool(aligned_xy),
                "stacked_z": bool(stacked_z),
                "actual_dz_m": round(actual_dz, 5),
                "expected_dz_m": round(expected_dz, 5),
                "resting_on_table": bool(base_resting),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": list(required_arms),
                "required_arms_satisfied": bool(arms_satisfied),
            }

        if gtype == "pour_into_bowl":
            bx, by = [float(v) for v in goal["bowl_center_xy"]]
            inner_r = float(goal.get("bowl_inner_radius_m", 0.062))
            bead_names = tuple(str(b) for b in goal["bead_objects"])
            min_beads = int(goal.get("min_beads_in_bowl", max(1, len(bead_names) - 1)))
            beads_in_bowl: list[str] = []
            bead_positions: dict[str, list[float]] = {}
            for bname in bead_names:
                bpos = np.asarray(self.data.body(bname).xpos, dtype=np.float64)
                bead_positions[bname] = np.round(bpos, 5).tolist()
                dist_b = math.hypot(float(bpos[0]) - bx, float(bpos[1]) - by)
                if dist_b <= inner_r and 0.005 <= float(bpos[2]) <= 0.060:
                    beads_in_bowl.append(bname)
            cup_xmat = np.asarray(self.data.body(obj_name).xmat, dtype=np.float64).reshape(3, 3)
            cup_up_z = float(cup_xmat[2, 2])
            cup_upright = cup_up_z >= float(goal.get("cup_upright_min_z", 0.88))
            resting_on_table = 0.020 <= float(obj_pos[2]) <= 0.068
            settled = speed_mps < 0.08
            lifted_ok = lifted_max_z >= float(init_xyz[2]) + 0.055
            beads_ok = len(beads_in_bowl) >= min_beads
            success = bool(
                beads_ok
                and cup_upright
                and resting_on_table
                and settled
                and released
                and lifted_ok
                and had_contact
                and arms_satisfied
            )
            return {
                "type": "pour_into_bowl",
                "object": obj_name,
                "success": success,
                "beads_in_bowl": beads_in_bowl,
                "beads_in_bowl_count": len(beads_in_bowl),
                "total_beads": len(bead_names),
                "min_beads_required": min_beads,
                "bead_positions": bead_positions,
                "cup_upright": bool(cup_upright),
                "cup_up_z": round(cup_up_z, 5),
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "distance_to_target_xy_m": round(float(math.hypot(float(obj_pos[0]) - bx, float(obj_pos[1]) - by)), 5),
                "in_target_zone": bool(beads_ok),
                "resting_on_table": bool(resting_on_table),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted_ok),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": list(required_arms),
                "required_arms_satisfied": bool(arms_satisfied),
            }

        if gtype == "drawer_store":
            dt = self._drawer_tracker or {}
            drawer_body = str(goal.get("drawer_body", "drawer_tray"))
            tray_pos = np.asarray(self.data.body(drawer_body).xpos, dtype=np.float64)
            drawer_q = float(self.data.qpos[dt["qpos_adr"]]) if "qpos_adr" in dt else 0.0
            max_open = float(dt.get("max_open_m", drawer_q))
            min_open = float(goal.get("min_open_m", 0.070))
            max_closed = float(goal.get("max_closed_m", 0.035))
            hx, hy = [float(v) for v in goal.get("cavity_half_xy", (0.056, 0.054))]
            dx_local = abs(float(obj_pos[0] - tray_pos[0]))
            dy_local = abs(float(obj_pos[1] - tray_pos[1]))
            in_drawer = dx_local <= hx and dy_local <= hy and 0.012 <= float(obj_pos[2]) <= 0.068
            opened_enough = max_open >= min_open
            closed_enough = drawer_q <= max_closed
            drawer_arms = sorted(self._object_contacted_arms.get(drawer_body, set()))
            settled = speed_mps < 0.08
            success = bool(
                opened_enough
                and closed_enough
                and in_drawer
                and settled
                and released
                and lifted
                and had_contact
                and len(drawer_arms) >= 1
                and arms_satisfied
            )
            return {
                "type": "drawer_store",
                "object": obj_name,
                "success": success,
                "drawer_final_open_m": round(drawer_q, 5),
                "drawer_max_open_m": round(max_open, 5),
                "opened_enough": bool(opened_enough),
                "closed_enough": bool(closed_enough),
                "in_drawer_cavity": bool(in_drawer),
                "drawer_contacted_arms": drawer_arms,
                "tray_final_xyz": np.round(tray_pos, 5).tolist(),
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "distance_to_target_xy_m": round(float(math.hypot(dx_local, dy_local)), 5),
                "in_target_zone": bool(in_drawer and closed_enough),
                "resting_on_table": bool(0.012 <= float(obj_pos[2]) <= 0.068),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": list(required_arms),
                "required_arms_satisfied": bool(arms_satisfied),
            }

        if gtype == "peg_in_hole":
            sx, sy = [float(v) for v in goal["socket_center_xy"]]
            floor_z = float(goal.get("socket_floor_z_m", 0.008))
            peg_hh = float(goal.get("peg_half_height_m", 0.036))
            xy_tol = float(goal.get("xy_tolerance_m", 0.009))
            z_tol = float(goal.get("z_tolerance_m", 0.009))
            min_up_z = float(goal.get("min_up_z", 0.95))
            dist_xy = float(math.hypot(float(obj_pos[0]) - sx, float(obj_pos[1]) - sy))
            expected_z = floor_z + peg_hh
            z_err = abs(float(obj_pos[2]) - expected_z)
            peg_xmat = np.asarray(self.data.body(obj_name).xmat, dtype=np.float64).reshape(3, 3)
            peg_up_z = abs(float(peg_xmat[2, 2]))
            aligned_xy = dist_xy <= xy_tol
            seated_z = z_err <= z_tol
            upright = peg_up_z >= min_up_z
            settled = speed_mps < 0.06
            lifted_ok = lifted_max_z >= float(init_xyz[2]) + 0.050
            success = bool(
                aligned_xy
                and seated_z
                and upright
                and settled
                and released
                and lifted_ok
                and had_contact
                and arms_satisfied
            )
            return {
                "type": "peg_in_hole",
                "object": obj_name,
                "success": success,
                "aligned_xy": bool(aligned_xy),
                "seated_z": bool(seated_z),
                "peg_upright": bool(upright),
                "peg_up_z": round(peg_up_z, 5),
                "expected_seated_z_m": round(expected_z, 5),
                "z_error_m": round(z_err, 5),
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(init_xyz, 5).tolist(),
                "distance_to_target_xy_m": round(dist_xy, 5),
                "in_target_zone": bool(aligned_xy and seated_z),
                "resting_on_table": bool(seated_z),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted_ok),
                "lifted_max_z_m": round(lifted_max_z, 5),
                "had_finger_contact": bool(had_contact),
                "contacted_arms": contacted,
                "required_arms": list(required_arms),
                "required_arms_satisfied": bool(arms_satisfied),
            }

        zx, zy = goal["zone_center_xy"]
        hx, hy = goal["zone_half_size_xy"]
        obj_hh = float(goal.get("object_half_height_m", self.preset.object_half_height_m))
        floor_z = float(goal.get("floor_z_m", 0.0))
        min_lift_z = goal.get("min_lift_z_m")
        lifted_ok = (
            lifted_max_z >= float(min_lift_z)
            if min_lift_z is not None
            else lifted
        )
        dx = abs(float(obj_pos[0]) - float(zx))
        dy = abs(float(obj_pos[1]) - float(zy))
        dist_xy = float(math.hypot(dx, dy))
        in_target_zone = dx <= float(hx) and dy <= float(hy)
        resting_on_table = (floor_z + 0.010) <= float(obj_pos[2]) <= (floor_z + obj_hh + 0.032)
        settled = speed_mps < 0.08
        success = bool(
            in_target_zone
            and resting_on_table
            and settled
            and released
            and lifted_ok
            and had_contact
            and arms_satisfied
        )
        return {
            "type": "zone",
            "object": obj_name,
            "success": success,
            "object_final_xyz": np.round(obj_pos, 5).tolist(),
            "object_initial_xyz": np.round(init_xyz, 5).tolist(),
            "target_zone_center_xy": [float(zx), float(zy)],
            "target_zone_half_size_xy": [float(hx), float(hy)],
            "distance_to_target_xy_m": round(dist_xy, 5),
            "in_target_zone": bool(in_target_zone),
            "resting_on_table": bool(resting_on_table),
            "settled": bool(settled),
            "object_speed_mps": round(speed_mps, 5),
            "released": bool(released),
            "min_arm_distance_m": round(min_arm_dist, 5),
            "lifted": bool(lifted_ok),
            "lifted_max_z_m": round(lifted_max_z, 5),
            "had_finger_contact": bool(had_contact),
            "contacted_arms": contacted,
            "required_arms": list(required_arms),
            "required_arms_satisfied": bool(arms_satisfied),
        }

    def evaluate_task(self) -> dict[str, Any]:
        """Independent physical verification executed only at finish()."""

        def _eval():
            mujoco.mj_forward(self.model, self.data)
            left_site = np.asarray(self.data.site("left_grasp_site").xpos, dtype=np.float64)
            right_site = np.asarray(self.data.site("right_grasp_site").xpos, dtype=np.float64)
            state_now = self._read_state_locked()
            all_finite = bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())

            goal_reports = [
                self._evaluate_single_goal(goal, left_site, right_site, state_now)
                for goal in self._effective_goals()
            ]
            primary = goal_reports[0]
            success = bool(all_finite and all(item["success"] for item in goal_reports))
            zx, zy = self.preset.target_zone_center_xy
            hx, hy = self.preset.target_zone_half_size_xy
            return {
                "task_success": success,
                "task_preset": self.task_preset,
                "target_object": primary["object"],
                "object_final_xyz": primary["object_final_xyz"],
                "object_initial_xyz": primary["object_initial_xyz"],
                "target_zone_center_xy": [float(zx), float(zy)],
                "target_zone_half_size_xy": [float(hx), float(hy)],
                "distance_to_target_xy_m": primary["distance_to_target_xy_m"],
                "in_target_zone": primary["in_target_zone"],
                "resting_on_table": primary["resting_on_table"],
                "settled": primary["settled"],
                "object_speed_mps": primary["object_speed_mps"],
                "released": primary["released"],
                "min_arm_distance_m": primary["min_arm_distance_m"],
                "lifted": primary["lifted"],
                "lifted_max_z_m": primary["lifted_max_z_m"],
                "had_finger_contact": primary["had_finger_contact"],
                "contacted_arms": {name: sorted(arms) for name, arms in self._object_contacted_arms.items()},
                "goals": goal_reports,
                "finite_state": all_finite,
            }

        return self._run(_eval)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        def _cleanup():
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:
                    pass
                self._renderer = None

        try:
            self._worker.submit(_cleanup).result(timeout=5.0)
        except Exception:
            pass
        finally:
            self._worker.shutdown(wait=True)
