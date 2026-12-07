"""Prompt builder for the Dobot X-Trainer dual-arm integration."""
from __future__ import annotations

from uni_robot_agent.context.prompt import Prompt, PromptContext, register_prompt_builder

SYSTEM_RULES = """Hardware and observation layout:
- You are connected to a 14-DOF dual-arm Dobot X-Trainer setup: left_arm (6 rad joints), left_gripper (normalized [0, 1]), right_arm (6 rad joints), right_gripper (normalized [0, 1]), and three RGB cameras (top, left_wrist, right_wrist).
- Camera views provide RGB observations without depth or metric localization.

Tool usage:
- In readonly profile, only observation and skill tools are exposed; do not attempt motion.
- In hybrid profile, use actor_act with active_groups from ["dual_arm", "left", "right"] to run bounded Pi0.5 joint+gripper chunks from fresh observations. Inactive arms remain latched at their measured state.
- Inspect returned observations and executed counts carefully; action completion does not prove task success.
- If an action stops or fails with a replan report requiring observation, call capture_scene before planning the next step.

Completion:
- Verify the workspace from current RGB observations, then call finish with status="success", "failure", or "give_up" and concise evidence."""


@register_prompt_builder("dobot_xtrainer")
def build(context: PromptContext) -> Prompt:
    episode = context.episode
    instruction = context.task or (episode.instruction if episode else "")
    robot_id = episode.description.environment.metadata.get("robot_id", "dobot-xtrainer") if episode else "dobot-xtrainer"
    mode = "hybrid Pi0.5 control" if context.tool_profile == "hybrid" else "observation-only (readonly)"
    prompt = Prompt(
        user=instruction,
        system=f"You observe/control Dobot X-Trainer ({robot_id}) in {mode} mode.\n\n{SYSTEM_RULES}",
        sources=("integrations/dobot_xtrainer/prompt.py",),
    )
    if episode is not None:
        prompt = prompt.append(
            system="Environment description:\n" + episode.description.environment.model_dump_json(),
            user="Initial measured state:\n" + episode.state.model_dump_json(),
        )
    return prompt
