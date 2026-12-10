"""MuJoCo kinematics, damped least-squares IK, collision preflight, and pinhole camera math."""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from .scene import IMAGE_HEIGHT, IMAGE_WIDTH, XTRAINER_ARM_JOINT_LIMITS

ARMS = ("left", "right")
JOINTS_PER_ARM = tuple(f"j{i}" for i in range(1, 7))
FORBIDDEN_COLLISION_PENETRATION_M = 0.0025
_ARM_JOINT_LIMITS = {arm: np.asarray(XTRAINER_ARM_JOINT_LIMITS[arm], dtype=np.float64) for arm in ARMS}


def quat_wxyz_from_xmat(xmat: np.ndarray) -> list[float]:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(xmat, dtype=np.float64).reshape(9))
    return quat.tolist()


def rotation_error_world(target_quat_wxyz: np.ndarray, current_quat_wxyz: np.ndarray) -> np.ndarray:
    """Return 3D axis-angle vector in world coordinates from current to target orientation."""
    q_t = np.asarray(target_quat_wxyz, dtype=np.float64)
    q_t = q_t / np.linalg.norm(q_t)
    q_c = np.asarray(current_quat_wxyz, dtype=np.float64)
    q_c = q_c / np.linalg.norm(q_c)
    if float(np.dot(q_t, q_c)) < 0.0:
        q_t = -q_t
    q_c_conj = np.array([q_c[0], -q_c[1], -q_c[2], -q_c[3]], dtype=np.float64)
    q_err = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(q_err, q_t, q_c_conj)
    rotvec = np.zeros(3, dtype=np.float64)
    mujoco.mju_quat2Vel(rotvec, q_err, 1.0)
    return rotvec


def orientation_distance_rad(q_a_wxyz: np.ndarray, q_b_wxyz: np.ndarray) -> float:
    qa = np.asarray(q_a_wxyz, dtype=np.float64)
    qb = np.asarray(q_b_wxyz, dtype=np.float64)
    qa /= np.linalg.norm(qa)
    qb /= np.linalg.norm(qb)
    return 2.0 * math.acos(float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0)))


def camera_intrinsics(model: mujoco.MjModel, camera_name: str, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> np.ndarray:
    """Compute exact 3x3 OpenCV pinhole matrix K from MuJoCo camera intrinsics or vertical FOV."""
    cam_id = int(model.cam(camera_name).id)
    sensorsize = np.asarray(model.cam_sensorsize[cam_id], dtype=np.float64)
    intrinsic = np.asarray(model.cam_intrinsic[cam_id], dtype=np.float64)
    if (
        float(sensorsize[0]) > 0.0
        and float(sensorsize[1]) > 0.0
        and float(intrinsic[0]) > 0.0
        and float(intrinsic[1]) > 0.0
    ):
        fx = float(intrinsic[0]) * float(width) / float(sensorsize[0])
        fy = float(intrinsic[1]) * float(height) / float(sensorsize[1])
        cx = 0.5 * (float(width) - 1.0) - float(intrinsic[2]) * float(width) / float(sensorsize[0])
        cy = 0.5 * (float(height) - 1.0) - float(intrinsic[3]) * float(height) / float(sensorsize[1])
    else:
        fovy_deg = float(model.cam(camera_name).fovy[0])
        fovy_rad = math.radians(fovy_deg)
        fy = 0.5 * float(height) / math.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * (float(width) - 1.0)
        cy = 0.5 * (float(height) - 1.0)
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def camera_world_from_optical(data: mujoco.MjData, camera_name: str) -> np.ndarray:
    """Compute 4x4 T_world_from_optical (OpenCV +Z forward, +X right, +Y down) from MuJoCo cam state."""
    cam = data.cam(camera_name)
    r_mj = np.asarray(cam.xmat, dtype=np.float64).reshape(3, 3)
    # MuJoCo cam axes: +X right, +Y up, -Z forward -> OpenCV: +X right, -Y down, +Z forward.
    r_cv = r_mj @ np.diag([1.0, -1.0, -1.0])
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = r_cv
    t[:3, 3] = np.asarray(cam.xpos, dtype=np.float64)
    return t


class XTrainerKinematics:
    """Pure MuJoCo FK, DLS IK, goal-region search, and collision preflight using a scratch MjData."""

    def __init__(self, model: mujoco.MjModel, *, home_joints: dict[str, np.ndarray] | None = None) -> None:
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.home_joints = {
            arm: np.asarray((home_joints or {}).get(arm, np.zeros(6)), dtype=np.float64)
            for arm in ARMS
        }

        self._qpos_adr: dict[str, list[int]] = {}
        self._dof_adr: dict[str, list[int]] = {}
        self._site_id: dict[str, int] = {}
        self._finger_qpos_adr: dict[str, list[int]] = {}
        self._geom_prefix: dict[int, str] = {}
        self._geom_name: dict[int, str] = {}
        self._body_name_of_geom: dict[int, str] = {}

        for arm in ARMS:
            self._qpos_adr[arm] = [int(model.joint(f"{arm}_{j}").qposadr[0]) for j in JOINTS_PER_ARM]
            self._dof_adr[arm] = [int(model.joint(f"{arm}_{j}").dofadr[0]) for j in JOINTS_PER_ARM]
            self._site_id[arm] = int(model.site(f"{arm}_grasp_site").id)
            self._finger_qpos_adr[arm] = [
                int(model.joint(f"{arm}_finger_a_slide").qposadr[0]),
                int(model.joint(f"{arm}_finger_b_slide").qposadr[0]),
            ]

        for geom_idx in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_idx) or f"geom_{geom_idx}"
            body_idx = int(model.geom_bodyid[geom_idx])
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_idx) or ""
            self._geom_name[geom_idx] = name
            self._body_name_of_geom[geom_idx] = bname
            if name.startswith("left_"):
                self._geom_prefix[geom_idx] = "left"
            elif name.startswith("right_"):
                self._geom_prefix[geom_idx] = "right"
            else:
                self._geom_prefix[geom_idx] = "scene"

    def _set_arm_qpos(self, d: mujoco.MjData, arm: str, q: np.ndarray) -> None:
        for adr, val in zip(self._qpos_adr[arm], q, strict=True):
            d.qpos[adr] = float(val)

    def fk(self, arm: str, q: np.ndarray | list[float]) -> dict[str, list[float]]:
        """Forward kinematics to <arm>_grasp_site in world frame (metres, wxyz)."""
        qv = np.asarray(q, dtype=np.float64)
        if qv.shape != (6,) or not np.isfinite(qv).all():
            raise ValueError(f"Expected 6 finite joint values for {arm}")
        self._set_arm_qpos(self.scratch, arm, qv)
        mujoco.mj_kinematics(self.model, self.scratch)
        site = self.scratch.site(f"{arm}_grasp_site")
        return {
            "position": np.asarray(site.xpos, dtype=np.float64).tolist(),
            "quaternion_wxyz": quat_wxyz_from_xmat(site.xmat),
        }

    def solve_ik(
        self,
        arm: str,
        target_pos: np.ndarray | list[float],
        target_quat_wxyz: np.ndarray | list[float],
        q_init: np.ndarray | list[float],
        *,
        mode: str = "native",
        max_joint_delta_rad: float = 0.55,
        pos_tol_m: float = 5e-4,
        rot_tol_rad: float = 5e-3,
    ) -> dict[str, Any]:
        """Solve 6-DOF IK using MuJoCo mj_jacSite damped least squares."""
        t_pos = np.asarray(target_pos, dtype=np.float64)
        t_quat = np.asarray(target_quat_wxyz, dtype=np.float64)
        t_quat = t_quat / np.linalg.norm(t_quat)
        q0 = np.asarray(q_init, dtype=np.float64).copy()
        q = q0.copy()

        cols = self._dof_adr[arm]
        limits = _ARM_JOINT_LIMITS[arm]
        site_id = self._site_id[arm]
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        if mode == "dls":
            self._set_arm_qpos(self.scratch, arm, q)
            mujoco.mj_kinematics(self.model, self.scratch)
            mujoco.mj_comPos(self.model, self.scratch)
            site = self.scratch.site(f"{arm}_grasp_site")
            c_pos = np.asarray(site.xpos, dtype=np.float64)
            c_quat = np.asarray(quat_wxyz_from_xmat(site.xmat), dtype=np.float64)
            e_pos = t_pos - c_pos
            e_rot = rotation_error_world(t_quat, c_quat)
            pos_norm = float(np.linalg.norm(e_pos))
            rot_norm = float(np.linalg.norm(e_rot))
            if pos_norm > 0.04:
                e_pos = e_pos * (0.04 / pos_norm)
            if rot_norm > 0.20:
                e_rot = e_rot * (0.20 / rot_norm)
            err = np.r_[e_pos, e_rot]
            mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, site_id)
            j_mat = np.vstack([jacp[:, cols], jacr[:, cols]])
            dq = j_mat.T @ np.linalg.solve(j_mat @ j_mat.T + (0.05 ** 2) * np.eye(6), err)
            dq = np.clip(dq, -0.15, 0.15)
            q_next = np.clip(q + dq, limits[:, 0], limits[:, 1])
            return {
                "accepted": True,
                "joints": q_next,
                "position_error_m": pos_norm,
                "rotation_error_rad": rot_norm,
                "max_joint_delta_rad": float(np.max(np.abs(q_next - q0))),
                "method": "mujoco_dls_bounded",
            }

        # Multi-iteration DLS for exact waypoint solving ("native" mode).
        q_home = self.home_joints[arm]
        damping = 0.035
        last_pos_err = float("inf")
        last_rot_err = float("inf")
        for it in range(50):
            self._set_arm_qpos(self.scratch, arm, q)
            mujoco.mj_kinematics(self.model, self.scratch)
            mujoco.mj_comPos(self.model, self.scratch)
            site = self.scratch.site(f"{arm}_grasp_site")
            c_pos = np.asarray(site.xpos, dtype=np.float64)
            c_quat = np.asarray(quat_wxyz_from_xmat(site.xmat), dtype=np.float64)
            e_pos = t_pos - c_pos
            e_rot = rotation_error_world(t_quat, c_quat)
            last_pos_err = float(np.linalg.norm(e_pos))
            last_rot_err = float(np.linalg.norm(e_rot))
            if last_pos_err <= pos_tol_m and last_rot_err <= rot_tol_rad:
                break

            pos_scale = min(1.0, 0.05 / max(last_pos_err, 1e-12))
            rot_scale = min(1.0, 0.25 / max(last_rot_err, 1e-12))
            err = np.r_[e_pos * pos_scale, e_rot * rot_scale]

            mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, site_id)
            j_mat = np.vstack([jacp[:, cols], jacr[:, cols]])
            j_pinv = j_mat.T @ np.linalg.solve(j_mat @ j_mat.T + (damping ** 2) * np.eye(6), np.eye(6))
            null_proj = np.eye(6) - j_pinv @ j_mat
            dq = j_pinv @ err + 0.02 * (null_proj @ (q_home - q))
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.25:
                dq = dq * (0.25 / max_step)
            q = np.clip(q + dq, limits[:, 0], limits[:, 1])

        self._set_arm_qpos(self.scratch, arm, q)
        mujoco.mj_kinematics(self.model, self.scratch)
        site = self.scratch.site(f"{arm}_grasp_site")
        last_pos_err = float(np.linalg.norm(t_pos - site.xpos))
        last_rot_err = orientation_distance_rad(t_quat, quat_wxyz_from_xmat(site.xmat))
        max_delta = float(np.max(np.abs(q - q0)))

        if last_pos_err > 0.015 or last_rot_err > 0.08:
            return {
                "accepted": False,
                "reason": "ik_failed",
                "joints": q0,
                "position_error_m": last_pos_err,
                "rotation_error_rad": last_rot_err,
                "max_joint_delta_rad": max_delta,
                "message": (
                    f"{arm} IK did not converge within 15 mm / 0.08 rad "
                    f"(pos_err={last_pos_err:.4f} m, rot_err={last_rot_err:.4f} rad)"
                ),
            }
        if max_delta > max_joint_delta_rad + 1e-9:
            return {
                "accepted": False,
                "reason": "joint_jump_rejected",
                "joints": q0,
                "position_error_m": last_pos_err,
                "rotation_error_rad": last_rot_err,
                "max_joint_delta_rad": max_delta,
                "message": f"{arm} IK step jump {max_delta:.3f} rad exceeds limit {max_joint_delta_rad:.3f} rad",
            }
        return {
            "accepted": True,
            "joints": q,
            "position_error_m": last_pos_err,
            "rotation_error_rad": last_rot_err,
            "max_joint_delta_rad": max_delta,
            "method": "mujoco_jacsite_dls",
        }

    def check_collision(
        self,
        q_left: np.ndarray | list[float],
        q_right: np.ndarray | list[float],
        live_data: mujoco.MjData,
    ) -> tuple[bool, list[str]]:
        """Check whether candidate joint targets cause arm-table, self, or inter-arm penetration."""
        self.scratch.qpos[:] = live_data.qpos[:]
        self._set_arm_qpos(self.scratch, "left", np.asarray(q_left, dtype=np.float64))
        self._set_arm_qpos(self.scratch, "right", np.asarray(q_right, dtype=np.float64))
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_collision(self.model, self.scratch)

        violations: list[str] = []
        for idx in range(int(self.scratch.ncon)):
            contact = self.scratch.contact[idx]
            penetration = -float(contact.dist)
            if penetration <= FORBIDDEN_COLLISION_PENETRATION_M:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            p1, p2 = self._geom_prefix[g1], self._geom_prefix[g2]
            n1, n2 = self._geom_name[g1], self._geom_name[g2]
            # Finger pads and gripper mount are allowed to contact manipulable objects (not workbench/arms).
            is_tool_1 = ("finger_" in n1) or ("gripper_" in n1)
            is_tool_2 = ("finger_" in n2) or ("gripper_" in n2)
            is_static_world_1 = n1 in {"workbench", "floor", "master_arms_col"} or n1.startswith(
                ("gantry_col_", "control_box_col", "obstacle_col_")
            )
            is_static_world_2 = n2 in {"workbench", "floor", "master_arms_col"} or n2.startswith(
                ("gantry_col_", "control_box_col", "obstacle_col_")
            )

            if {p1, p2} <= {"left", "right"}:
                if p1 == p2:
                    violations.append(f"self_collision:{n1}<->{n2}(pen={penetration:.4f}m)")
                else:
                    violations.append(f"inter_arm_collision:{n1}<->{n2}(pen={penetration:.4f}m)")
            elif ("left" in (p1, p2) or "right" in (p1, p2)) and (is_static_world_1 or is_static_world_2):
                violations.append(f"environment_collision:{n1}<->{n2}(pen={penetration:.4f}m)")
            elif (not is_tool_1 and not is_tool_2) and (p1 in {"left", "right"} or p2 in {"left", "right"}):
                if penetration > 0.008:
                    violations.append(f"link_object_penetration:{n1}<->{n2}(pen={penetration:.4f}m)")

        return (len(violations) == 0), violations

    def solve_goal_region(
        self,
        arm: str,
        q_init: np.ndarray | list[float],
        goal_pos: list[float],
        goal_quat_wxyz: list[float],
        pos_tol_m: float,
        rot_tol_rad: float,
        live_data: mujoco.MjData,
    ) -> dict[str, Any]:
        """Try small candidate offsets within goal position and orientation tolerances to find a collision-free pose."""
        q0 = np.asarray(q_init, dtype=np.float64)
        other = "right" if arm == "left" else "left"
        q_other = np.array([live_data.qpos[adr] for adr in self._qpos_adr[other]], dtype=np.float64)

        pos_limit_m = 0.98 * max(0.0, float(pos_tol_m))
        rot_limit_rad = 0.98 * max(0.0, float(rot_tol_rad))
        radius = 0.75 * max(0.0, float(pos_tol_m))
        offsets = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, radius]),
            np.array([radius, 0.0, 0.0]),
            np.array([-radius, 0.0, 0.0]),
            np.array([0.0, radius, 0.0]),
            np.array([0.0, -radius, 0.0]),
        ]
        base_pos = np.asarray(goal_pos, dtype=np.float64)
        base_quat = np.asarray(goal_quat_wxyz, dtype=np.float64)
        for off in offsets:
            cand_pos = base_pos + off
            res = self.solve_ik(arm, cand_pos, goal_quat_wxyz, q0, mode="native", max_joint_delta_rad=1.0)
            if not res["accepted"]:
                continue
            fk_pose = self.fk(arm, res["joints"])
            pos_err_m = float(np.linalg.norm(np.asarray(fk_pose["position"], dtype=np.float64) - base_pos))
            rot_err_rad = float(
                orientation_distance_rad(np.asarray(fk_pose["quaternion_wxyz"], dtype=np.float64), base_quat)
            )
            if pos_err_m > pos_limit_m or rot_err_rad > rot_limit_rad:
                continue
            q_left = res["joints"] if arm == "left" else q_other
            q_right = res["joints"] if arm == "right" else q_other
            ok, _ = self.check_collision(q_left, q_right, live_data)
            if ok:
                return {
                    "found": True,
                    "pose": {"position": fk_pose["position"], "quaternion": fk_pose["quaternion_wxyz"]},
                    "diagnostics": {
                        "offset_m": off.tolist(),
                        "position_error_m": pos_err_m,
                        "orientation_error_rad": rot_err_rad,
                    },
                }
        return {"found": False, "pose": None, "diagnostics": {"reason": "no_collision_free_candidate"}}
