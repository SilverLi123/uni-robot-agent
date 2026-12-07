"""Independent dual-arm simulated mock_robot integration using shared GripperTools."""
from __future__ import annotations

from dataclasses import replace
from typing import Any


def validate_cli(args: Any) -> None:
    """Validate CLI and Python options without starting environment services."""
    from uni_robot_agent.integrations.gripper import validate_gripper_cli

    if args.action_profile != "direct" or args.action_model_url:
        raise ValueError("mock_robot supports Direct and Clean profiles only; no actor binding is registered")
    validate_gripper_cli(args)


def get_integration_spec():
    """Return the IntegrationSpec for mock_robot with lazy imports."""
    from uni_robot_agent.integrations.gripper import CLEAN_TOOLS, DIRECT_TOOLS, build_gripper_spec

    from . import prompt  # noqa: F401 - register the mock_robot prompt builder.
    from .session import create_session

    spec = build_gripper_spec(
        name="mock_robot",
        create_session=create_session,
        validate_cli=validate_cli,
        tool_profiles={"direct": DIRECT_TOOLS, "clean": CLEAN_TOOLS},
    )
    return replace(spec, execution_mode="replanning", allow_automatic_retry=False, debug_modules=())
