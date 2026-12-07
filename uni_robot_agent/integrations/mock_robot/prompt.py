"""Prompt builder for the simulated dual-arm mock_robot integration."""
from __future__ import annotations

import json

from uni_robot_agent.context.prompt import Prompt, PromptContext, register_prompt_builder

SYSTEM_RULES = """Coordinates and workspace:
- A move target is an ABSOLUTE world grasp-site pose [x, y, z, roll, pitch, yaw] in metres and fixed-axis XYZ radians, R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
- State arms[arm].control_pose uses wxyz quaternions at the registered grasp site; arms[arm].metadata.control_pose_rpy gives the same measured pose in move form.
- Respect workspace bounds in environment metadata (workspace_limits_m) and keep both arms separated by at least min_arm_separation_m (0.06 m). Out-of-bounds or colliding targets are rejected before execution (no_execution=true).
- Unlisted arms hold their current pose; omitted gripper preserves the previous command. Use grasp or release for gripper-only changes.

Execution and replanning:
- This integration uses replanning execution mode:
  - A failed call with no_execution=true did not move the robot; inspect the error, fix arguments, and plan a valid action.
  - If an action fails after partial motion and returns replan with phase="observation_required", call capture_scene first to obtain a fresh snapshot (phase="ready_to_replan"), then plan a new action from the measured state.
  - When tool_return_mode is background, read each physical action's terminal result with wait_for_tool or get_tool_result before submitting the next action.

Completion:
- Call capture_scene (or inspect returned images/state) to verify every requirement from measured observations, then call finish with status="success", "failure", or "give_up" and a concise evidence summary."""


def _robot_summary(episode) -> str:
    if episode is None:
        return "You control a simulated dual-arm robot (left and right arms with grippers) and calibrated synthetic RGB cameras."
    environment = episode.description.environment
    arms = ", ".join(f"{arm.name} ({len(arm.joint_names)} joints)" for arm in environment.arms)
    cameras = ", ".join(cam.name for cam in environment.cameras)
    limits = environment.metadata.get("workspace_limits_m")
    limits_line = f" Workspace limits: {json.dumps(limits)}." if limits else ""
    return (
        f"You control simulated robot {environment.metadata.get('robot_id', 'mock-dual-arm')} with arms: {arms}, "
        f"one normalized gripper per arm (0=closed, 1=open), and calibrated RGB-only cameras: {cameras}.{limits_line}"
    )


@register_prompt_builder("mock_robot")
def build(context: PromptContext) -> Prompt:
    episode = context.episode
    instruction = context.task or (episode.instruction if episode else "")
    prompt = Prompt(
        user=instruction,
        system=_robot_summary(episode) + "\n\n" + SYSTEM_RULES,
        sources=("integrations/mock_robot/prompt.py",),
    )
    if episode is not None:
        prompt = prompt.append(
            system="Environment description:\n" + episode.description.environment.model_dump_json(),
            user=None if context.tool_profile == "clean" else "Initial measured state:\n" + episode.state.model_dump_json(),
        )
    return prompt
