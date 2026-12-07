"""Prepared episode session for the simulated mock_robot integration."""
from __future__ import annotations

from uni_robot_agent.integrations.prepared_episode import PreparedEpisodeSession


class MockRobotSession(PreparedEpisodeSession):
    """Session wrapper verifying integration identity against the connected service."""

    def start(self) -> None:
        super().start()
        if self.episode.description.integration != "mock_robot":
            self.close()
            raise ValueError("mock_robot requires a mock_robot environment")

    def finalize(self, *, agent_result, error):
        return super().finalize(agent_result=agent_result, error=error)


def create_session(context) -> MockRobotSession:
    return MockRobotSession(context)
