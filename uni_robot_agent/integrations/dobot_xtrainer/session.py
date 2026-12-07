"""Prepared episode session for Dobot X-Trainer (hardware DeviceEpisodeInfo or MuJoCo EpisodeInfo)."""
from __future__ import annotations

from uni_robot_agent.integrations.base import EpisodeOutcome
from uni_robot_agent.integrations.prepared_episode import PreparedEpisodeSession
from uni_robot_agent.services.environment.contracts import EpisodeInfo
from uni_robot_agent.services.environment.device_contracts import DeviceEpisodeInfo

STOPPED = {"confirmed_idle", "not_required"}


def validate_episode(session: PreparedEpisodeSession) -> None:
    info = session.episode.description
    if not isinstance(info, (DeviceEpisodeInfo, EpisodeInfo)) or info.integration != "dobot_xtrainer":
        raise ValueError("Environment service is bound to another integration; expected dobot_xtrainer")
    if info.environment.metadata.get("robot_id") != session.context.args.robot_id:
        raise ValueError("Dobot X-Trainer robot_id does not match the connected environment service")
    profile = session.context.args.tool_profile
    if isinstance(info, DeviceEpisodeInfo) and profile in {"direct", "clean", "hybrid_direct"}:
        raise ValueError(
            f"Tool profile {profile!r} requires a kinematics/pose EpisodeInfo environment (such as MuJoCo), "
            "not a joint-only DeviceEpisodeInfo server"
        )
    if profile != "readonly" and not info.environment.metadata.get("execute"):
        raise ValueError("An observation-only Dobot X-Trainer environment requires --tool-profile readonly")


class DobotXTrainerSession(PreparedEpisodeSession):
    """Own Dobot X-Trainer connections and report hardware vs MuJoCo physics evaluation."""

    def finalize(self, *, agent_result, error):
        outcome = super().finalize(agent_result=agent_result, error=error)
        if isinstance(self.episode.description, DeviceEpisodeInfo):
            stop = outcome.metadata.get("stop", {})
            uncertain = outcome.metadata.get("execution_uncertain") or stop.get("status") not in STOPPED
            self.result = EpisodeOutcome(
                success=None,
                accepted=not uncertain,
                retryable=False,
                failure_category="execution_uncertain" if uncertain else None,
                metadata={**outcome.metadata, "requires_external_task_assessment": True},
            )
            return self.result
        self.result = outcome
        return self.result


def create_session(context) -> DobotXTrainerSession:
    from .action_binding import create_binding

    return DobotXTrainerSession(
        context,
        binding_factory=create_binding,
        validate_episode=validate_episode,
    )
