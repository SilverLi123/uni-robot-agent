"""Offline configuration for the external Antigravity CLI (`agy`) backend."""
from __future__ import annotations

from uni_robot_agent.config import _nonnegative

AGY_EFFORT_CHOICES = ("low", "medium", "high", "xhigh", "max")


class AgyCliConfig:
    """Configuration contract for running external `agy` CLI processes over MCP."""

    # `agy_cli` uses native `agy` CLI authentication directly without a harness model gateway.
    model_protocol: str | None = None

    @classmethod
    def add_cli_arguments(cls, parser) -> None:
        group = parser.add_argument_group("Antigravity CLI (`agy_cli`)")
        group.add_argument(
            "--agy-binary",
            default="agy",
            help="Path or executable name for the Antigravity CLI binary",
        )
        group.add_argument(
            "--agy-print-timeout-s",
            type=_nonnegative,
            default=0,
            help="Optional per-turn timeout passed to `agy --print-timeout`; 0 inherits episode timeout",
        )
        group.add_argument(
            "--agy-effort",
            choices=AGY_EFFORT_CHOICES,
            default=None,
            help="Optional reasoning effort passed to `agy --effort`",
        )

    @classmethod
    def resolve_defaults(cls, args) -> None:
        if getattr(args, "agy_binary", None) is None:
            args.agy_binary = "agy"
        if getattr(args, "agy_print_timeout_s", None) is None:
            args.agy_print_timeout_s = 0

    @classmethod
    def validate_config(cls, args, explicit: set[str]) -> None:
        if getattr(args, "interaction_mode", "tool_calling") != "tool_calling":
            raise ValueError("agy_cli currently supports tool_calling interaction only")
        if getattr(args, "provider_url", None) or "--provider-url" in explicit or "--provider-profile" in explicit:
            raise ValueError(
                "agy_cli uses native agy CLI authentication and does not accept --provider-url or --provider-profile"
            )
        if getattr(args, "context_policy", "identity") != "identity":
            raise ValueError("agy_cli currently supports identity context policy only")
        if not str(getattr(args, "agy_binary", "") or "").strip():
            raise ValueError("--agy-binary must be a nonempty executable name or path")
        if int(getattr(args, "agy_print_timeout_s", 0)) < 0:
            raise ValueError("--agy-print-timeout-s must be nonnegative")
        effort = getattr(args, "agy_effort", None) or getattr(args, "reasoning_effort", None)
        if effort is not None and effort not in AGY_EFFORT_CHOICES:
            raise ValueError(
                f"agy_cli effort must be one of {', '.join(AGY_EFFORT_CHOICES)}, got {effort!r}"
            )

    @classmethod
    def config_options(cls, args) -> dict:
        return {
            "binary": args.agy_binary,
            "print_timeout_s": int(args.agy_print_timeout_s),
            "effort": getattr(args, "agy_effort", None) or getattr(args, "reasoning_effort", None),
        }
