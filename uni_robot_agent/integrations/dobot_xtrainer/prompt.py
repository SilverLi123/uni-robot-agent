"""Prompt builder for the Dobot X-Trainer dual-arm integration (hardware and MuJoCo sim)."""
from __future__ import annotations

from uni_robot_agent.context.prompt import Prompt, PromptContext, register_prompt_builder
from uni_robot_agent.services.environment.contracts import EpisodeInfo

DEVICE_SYSTEM_RULES = """Hardware and observation layout:
- You are connected to a 14-DOF dual-arm Dobot X-Trainer setup: left_arm (6 rad joints), left_gripper (normalized [0, 1]), right_arm (6 rad joints), right_gripper (normalized [0, 1]), and three RGB cameras (top, left_wrist, right_wrist).
- Camera views provide RGB observations without depth or metric localization.

Tool usage:
- In readonly profile, only observation and skill tools are exposed; do not attempt motion.
- In hybrid profile, use actor_act with active_groups from ["dual_arm", "left", "right"] to run bounded Pi0.5 joint+gripper chunks from fresh observations. Inactive arms remain latched at their measured state.
- Inspect returned observations and executed counts carefully; action completion does not prove task success.
- If an action stops or fails with a replan report requiring observation, call capture_scene before planning the next step.

Completion:
- Verify the workspace from current RGB observations, then call finish with status="success", "failure", or "give_up" and concise evidence."""

SIM_SYSTEM_RULES = """{env_header}
- Dual Dobot Nova 2 arms ('left' mounted at y>0, 'right' mounted at y<0) over a flat tabletop work surface at z = 0.0 m.
- Each arm's control_pose is the registered center between inner parallel-jaw finger pads (<arm>_grasp_site, {tcp_offset_m:.3f} m from Link6 flange).
- Local +Z points toward the fingertips (left home top-down orientation [roll=3.1416, pitch=0, yaw=0] / quat_wxyz=[0, 1, 0, 0]; right home top-down orientation [roll=3.1416, pitch=0, yaw=3.1416] / quat_wxyz=[0, 0, 1, 0], keeping both wrist D405 cameras facing inward), and jaws close along +/-X; calibrated pad opening spans [0.0, 0.095] m (normalized [0, 1]).
- Wrist cable protection: external wrist RealSense D405 USB and gripper servo cables restrict J6 to +/-110 deg (+/-1.92 rad) around XTRAINER_RESET_POSE (left j6 in [-0.35, +3.49] rad, right j6 in [-3.49, +0.35] rad). Never command continuous single-shot wrist rotations past ~90-100 deg; for multi-turn rotations (e.g. unscrewing a cap), use human-like re-grasp cycles (twist ~85-90 deg, release, unwind wrist back to neutral, re-grasp, and twist again).
- {camera_summary}

Localization & Manipulation Workflow:
1. Call capture_scene first to obtain fresh snapshot_id and camera images.
2. Read dobot_xtrainer/index.md (via read_skill) early for verified camera-to-world axis mappings, dual-arm wrist-camera/Link5 clearance rules, and Direct step-budget guidance.
3. {locate_guidance}
4. Choose the nearer arm (y > 0 -> left; y < 0 -> right). Move first to a safe pre-grasp height (~z = 0.12 m above the cube center) with gripper open (0.095 m or 1.0), then descend linearly to grasp height (~z = 0.028..0.034 m for a 5 cm tabletop cube resting on z = 0.0), call grasp (which closes the jaws onto the cube), verify grasp in observations, lift cleanly (~z = 0.14 m), transport over the target zone center, lower carefully (~z = 0.032..0.036 m), call release, and withdraw upward.
5. For hybrid_direct, actor_act dispatches 14-DOF joint+gripper chunks on active_groups from ["left", "right"].
6. If an action reports a replan requirement (reason='replan_required' or execution stopped), call capture_scene to re-observe the current state before planning the next move.
7. Verify object placement visually before calling finish with status='success'."""


@register_prompt_builder("dobot_xtrainer")
def build(context: PromptContext) -> Prompt:
    episode = context.episode
    instruction = context.task or (episode.instruction if episode else "")
    robot_id = episode.description.environment.metadata.get("robot_id", "dobot-xtrainer") if episode else "dobot-xtrainer"

    is_episode = episode is not None and isinstance(episode.description, EpisodeInfo)
    if is_episode:
        env = episode.description.environment
        arms = env.arms
        tcp_offset_m = float(arms[0].rotation_radius_m) if arms and arms[0].rotation_radius_m else 0.187
        is_physical = bool(env.metadata.get("physical_hardware", False))
        env_header = (
            "Physical Dobot X-Trainer Direct environment layout:"
            if is_physical
            else "Simulated Dobot X-Trainer MuJoCo environment layout:"
        )
        has_depth = any(cam.has_depth for cam in env.cameras)
        has_cal = any(cam.has_calibration for cam in env.cameras)
        if has_depth and has_cal:
            camera_summary = (
                "Three calibrated RGB-D cameras ('top', 'left_wrist', 'right_wrist') provide aligned RGB, "
                "metric depth, intrinsic_K, and T_world_from_optical."
            )
            locate_guidance = (
                "Call locate (method='segment' when SAM3 is available, method='pixels' on calibrated RGB-D views, "
                "or method='triangulate' across two calibrated views) to measure 3D world [x, y, z] coordinates of "
                "the target object and placement zone instead of guessing from 2D pixels alone."
            )
        elif has_cal:
            camera_summary = (
                "Three calibrated RGB cameras ('top', 'left_wrist', 'right_wrist') provide RGB, "
                "intrinsic_K, and T_world_from_optical (no metric depth; use multi-view triangulation)."
            )
            locate_guidance = (
                "Depth is disabled; call locate with method='triangulate' across two calibrated RGB views "
                "(e.g. 'top' + 'left_wrist' or 'top' + 'right_wrist'; do NOT call method='pixels') to measure "
                "3D world [x, y, z] coordinates of the target object and placement zone."
            )
        else:
            camera_summary = (
                "Three uncalibrated RGB cameras ('top', 'left_wrist', 'right_wrist') provide RGB observations "
                "without depth or metric localization."
            )
            locate_guidance = (
                "Use visual observations across 'top' and wrist views to align the gripper iteratively."
            )
        tactile_cameras = [cam.name for cam in env.cameras if cam.role == "tactile"]
        if tactile_cameras:
            tactile_csv = ", ".join(repr(c) for c in tactile_cameras)
            camera_summary = (
                f"{camera_summary} Additional fingertip GelSight Mini tactile RGB camera(s) "
                f"({tactile_csv}, uncalibrated, no depth) show elastomer surface indentation; never pass tactile cameras to locate(). "
                "After grasp/release/move on a tactile arm, verify grip using both the tactile image and "
                "state.arms.<arm>.metadata.tactile (contact_detected, contact_area_ratio, contact_centroid_uv, slip_delta, "
                "motion: method, frame/total_disp_xy_px, frame/total_disp_mm, frame/total_rotation_rad, frame_divergence, moved_fraction) "
                "before lifting or declaring grasp success."
            )
        rules = SIM_SYSTEM_RULES.format(
            env_header=env_header,
            tcp_offset_m=tcp_offset_m,
            camera_summary=camera_summary,
            locate_guidance=locate_guidance,
        )
    else:
        rules = DEVICE_SYSTEM_RULES
    profile_label = context.tool_profile

    prompt = Prompt(
        user=instruction,
        system=f"You are controlling/observing Dobot X-Trainer ({robot_id}) in {profile_label!r} profile.\n\n{rules}",
        sources=("integrations/dobot_xtrainer/prompt.py",),
    )
    if episode is not None:
        prompt = prompt.append(
            system="Environment description:\n" + episode.description.environment.model_dump_json(),
            user="Initial measured state:\n" + episode.state.model_dump_json(),
        )
    return prompt
