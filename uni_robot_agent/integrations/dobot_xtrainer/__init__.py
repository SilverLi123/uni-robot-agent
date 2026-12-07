"""Dobot X-Trainer dual-arm integration supporting hardware/fake DeviceEpisodeInfo and MuJoCo EpisodeInfo."""
from __future__ import annotations

import argparse
from typing import Any
from urllib.parse import urlsplit

from uni_robot_agent.integrations.base import IntegrationSpec
from uni_robot_agent.integrations.hybrid import HybridOptions, add_hybrid_cli_args, validate_hybrid_cli


class DobotXTrainerOptions(HybridOptions):
    robot_id: str
    task: str | None = None
    run_id: str | None = None


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Dobot X-Trainer")
    group.add_argument(
        "--robot-id",
        required=True,
        help="Expected Dobot X-Trainer robot identity; verified against the environment service",
    )
    group.add_argument("--task", help="Optional expected task identity")
    group.add_argument("--run-id", help="Optional expected episode identity")
    add_hybrid_cli_args(parser)


def validate_cli(args: Any) -> None:
    if "scene" in args.tool_modules and not args.no_sam3 and not args.sam3_url:
        raise ValueError("Set --sam3-url or explicitly use --no-sam3")
    if args.sam3_url:
        address = urlsplit(args.sam3_url)
        if address.scheme not in {"http", "https"} or not address.hostname or address.query or address.fragment:
            raise ValueError("Perception endpoint must be an absolute HTTP(S) base URL")
    if "hybrid" in args.tool_modules:
        validate_hybrid_cli(args)
        if args.action_model_binding not in (None, "dobot_xtrainer_joint"):
            raise ValueError("Dobot X-Trainer hybrid mode requires dobot_xtrainer_joint")
    else:
        if args.action_model_url or getattr(args, "action_model_binding", None) or getattr(args, "vla_review", None):
            raise ValueError("Actor model options require --tool-profile hybrid or hybrid_direct")


def get_integration_spec() -> IntegrationSpec:
    from uni_robot_agent.integrations.episode_tools import EPISODE_MODULE, SCENE_MODULE, SKILLS_MODULE
    from uni_robot_agent.integrations.gripper import CLEAN_TOOLS, DIRECT_TOOLS, HYBRID_TOOLS
    from uni_robot_agent.integrations.hybrid import HYBRID_MODULE

    from . import prompt  # noqa: F401 - register the dobot_xtrainer prompt builder.
    from .session import create_session

    return IntegrationSpec(
        name="dobot_xtrainer",
        create_session=create_session,
        add_cli_args=add_cli_args,
        validate_cli=validate_cli,
        tool_profiles={
            "readonly": (SKILLS_MODULE, SCENE_MODULE, EPISODE_MODULE),
            "direct": DIRECT_TOOLS,
            "clean": CLEAN_TOOLS,
            "hybrid": (SKILLS_MODULE, SCENE_MODULE, HYBRID_MODULE, EPISODE_MODULE),
            "hybrid_direct": HYBRID_TOOLS,
        },
        default_tool_profile="readonly",
        execution_mode="replanning",
        allow_automatic_retry=False,
        debug_modules=(HYBRID_MODULE,),
        config_model=DobotXTrainerOptions,
    )
