"""Thread-safe MuJoCo dual-arm physics runtime, RGB-D rendering, and independent task evaluator."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import mujoco
import numpy as np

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
    build_xtrainer_spec,
)

CAMERA_NAMES = ("top", "left_wrist", "right_wrist")


class DobotXTrainerMuJoCoSimulator:
    """Single-worker-thread MuJoCo physics and OpenGL offscreen renderer."""

    def __init__(
        self,
        *,
        task_preset: str = "pick_place_red_cube",
        control_frequency_hz: float = 25.0,
        width: int = IMAGE_WIDTH,
        height: int = IMAGE_HEIGHT,
    ) -> None:
        self.task_preset = task_preset
        self.control_frequency_hz = float(control_frequency_hz)
        self.width = int(width)
        self.height = int(height)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xtrainer-mujoco")
        self._closed = False

        self.spec = build_xtrainer_spec(task_preset)
        from .scene import TASK_PRESETS

        self.preset = TASK_PRESETS[task_preset]
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)

        self.substeps_per_tick = max(1, int(round(1.0 / (self.control_frequency_hz * self.model.opt.timestep))))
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
        self._target_geom_id = int(self.model.geom(f"{self.preset.target_object}_geom").id)
        self._finger_geom_ids = {
            int(self.model.geom(f"{arm}_finger_{s}_pad_col").id)
            for arm in ARMS
            for s in ("a", "b")
        }

        self._renderer: mujoco.Renderer | None = None
        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[2] = 1  # Show visual meshes.
        self._scene_opt.geomgroup[3] = 0  # Hide collision debug proxies in RGB.

        self._commanded_joints: dict[str, np.ndarray] = {}
        self._commanded_grippers: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._initial_target_xyz = np.zeros(3, dtype=np.float64)
        self._lifted_max_z_m = 0.0
        self._had_finger_contact = False

        self._worker.submit(self._init_on_worker).result()

    def _init_on_worker(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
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

        self._initial_target_xyz = np.asarray(self.data.body(self.preset.target_object).xpos, dtype=np.float64).copy()
        self._lifted_max_z_m = float(self._initial_target_xyz[2])
        self._had_finger_contact = False

        # Create persistent offscreen GL context on the worker thread.
        self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

    def _solve_clean_home_if_needed(self) -> None:
        """Ensure home joints keep grippers straight down with both wrist D405 cameras facing inward."""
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
                mujoco.mj_step2(self.model, self.data)
                self._record_private_physics_events()

            self.data.qfrc_applied[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            return self._read_state_locked()

        return self._run(_step)

    def _record_private_physics_events(self) -> None:
        obj_pos = np.asarray(self.data.body(self.preset.target_object).xpos, dtype=np.float64)
        if np.isfinite(obj_pos).all():
            self._lifted_max_z_m = max(self._lifted_max_z_m, float(obj_pos[2]))
        for idx in range(int(self.data.ncon)):
            c = self.data.contact[idx]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self._target_geom_id and g2 in self._finger_geom_ids) or (
                g2 == self._target_geom_id and g1 in self._finger_geom_ids
            ):
                self._had_finger_contact = True
                break

    def render_cameras(
        self,
        cameras: list[str],
        *,
        include_depth: bool = True,
        include_calibration: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Render RGB (+ optional metric depth & exact camera calibration) from one frozen state."""

        def _render():
            assert self._renderer is not None
            mujoco.mj_forward(self.model, self.data)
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

                intrinsic = (
                    camera_intrinsics(self.model, name, width=self.width, height=self.height)
                    if include_calibration
                    else None
                )
                extrinsic = camera_world_from_optical(self.data, name) if include_calibration else None
                cal_meta = (
                    {
                        "status": "valid",
                        "source": "mujoco_pinhole_exact",
                        "fovy_deg": CAMERA_FOVY_DEG,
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

    def target_object_world_pose(self) -> list[float]:
        """Private ground-truth helper for external tests and final evaluator (never model-visible)."""

        def _read():
            mujoco.mj_forward(self.model, self.data)
            return np.asarray(self.data.body(self.preset.target_object).xpos, dtype=np.float64).tolist()

        return self._run(_read)

    def evaluate_task(self) -> dict[str, Any]:
        """Independent physical verification executed only at finish()."""

        def _eval():
            # Allow a brief settle check? Read current physical state directly without altering user stop state.
            mujoco.mj_forward(self.model, self.data)
            obj_name = self.preset.target_object
            obj_pos = np.asarray(self.data.body(obj_name).xpos, dtype=np.float64)
            # Freejoint translational velocity is stored at joint qvel[0:3].
            obj_vel = np.asarray(self.data.joint(f"{obj_name}_free").qvel[:3], dtype=np.float64)
            speed_mps = float(np.linalg.norm(obj_vel))

            zx, zy = self.preset.target_zone_center_xy
            hx, hy = self.preset.target_zone_half_size_xy
            dx = abs(float(obj_pos[0]) - zx)
            dy = abs(float(obj_pos[1]) - zy)
            dist_xy = float(math.hypot(dx, dy))
            in_target_zone = dx <= hx and dy <= hy
            resting_on_table = 0.015 <= float(obj_pos[2]) <= (self.preset.object_half_height_m + 0.025)
            settled = speed_mps < 0.08

            left_site = np.asarray(self.data.site("left_grasp_site").xpos, dtype=np.float64)
            right_site = np.asarray(self.data.site("right_grasp_site").xpos, dtype=np.float64)
            min_arm_dist = float(min(np.linalg.norm(left_site - obj_pos), np.linalg.norm(right_site - obj_pos)))
            state_now = self._read_state_locked()
            released = min_arm_dist > 0.065 or all(
                state_now["arms"][a]["gripper"] >= 0.45 for a in ARMS
            )
            lifted = self._lifted_max_z_m >= float(self._initial_target_xyz[2]) + 0.020
            all_finite = bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())

            success = bool(
                all_finite
                and in_target_zone
                and resting_on_table
                and settled
                and released
                and lifted
                and self._had_finger_contact
            )
            return {
                "task_success": success,
                "task_preset": self.task_preset,
                "target_object": obj_name,
                "object_final_xyz": np.round(obj_pos, 5).tolist(),
                "object_initial_xyz": np.round(self._initial_target_xyz, 5).tolist(),
                "target_zone_center_xy": [zx, zy],
                "target_zone_half_size_xy": [hx, hy],
                "distance_to_target_xy_m": round(dist_xy, 5),
                "in_target_zone": bool(in_target_zone),
                "resting_on_table": bool(resting_on_table),
                "settled": bool(settled),
                "object_speed_mps": round(speed_mps, 5),
                "released": bool(released),
                "min_arm_distance_m": round(min_arm_dist, 5),
                "lifted": bool(lifted),
                "lifted_max_z_m": round(self._lifted_max_z_m, 5),
                "had_finger_contact": bool(self._had_finger_contact),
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
