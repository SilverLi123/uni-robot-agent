"""HTTP EnvironmentService host for the simulated mock_robot integration."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

from uni_robot_agent.artifacts.run import write_json_atomic
from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.services.environment.contracts import EpisodeInfo
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.environment.snapshots import SnapshotStore
from uni_robot_agent.services.hosting import HttpServer, create_app, serve

from .adapter import MockRobotAdapter, MockRobotConfig


def build_service(
    output_dir: Path | str,
    *,
    episode_id: str,
    instruction: str,
    config: MockRobotConfig | None = None,
) -> EnvironmentService:
    """Create and initialize an EnvironmentService backed by MockRobotAdapter."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    adapter = MockRobotAdapter(episode_id=episode_id, config=config)
    try:
        info = EpisodeInfo(
            episode_id=episode_id,
            task=instruction,
            integration="mock_robot",
            environment=adapter.description,
            metadata={"instruction": instruction, "skill_namespace": "mock_robot"},
            capabilities=["pose", "published_observations"],
        )
        artifacts = ArtifactStore(root)
        service = EnvironmentService(adapter, info, artifacts, SnapshotStore(artifacts))
        service.initialize()
        return service
    except BaseException:
        adapter.close()
        raise


@contextmanager
def running_mock_server(
    output_dir: Path | str,
    *,
    episode_id: str = "mock-episode",
    instruction: str = "Mock dual-arm task",
    config: MockRobotConfig | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
):
    """Run the mock EnvironmentService on a background HTTP server for tests and demos."""
    root = Path(output_dir).resolve()
    service = build_service(root, episode_id=episode_id, instruction=instruction, config=config)
    app = create_app(build_router(service), on_close=service.close)
    server = HttpServer(app, host=host, port=port)
    server.start_background()
    try:
        yield server.url, service
    finally:
        try:
            outcome = service.backend.finish("server_shutdown")
            write_json_atomic(root / "environment-outcome.json", outcome, allow_nan=False)
        finally:
            server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="mock-run-1")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument("--max-episode-steps", type=int, default=100)
    parser.add_argument("--motion-execution", choices=("wholepath", "stepwise"), default="wholepath")
    parser.add_argument("--fault-on-move-call", type=int, action="append", default=[])
    args = parser.parse_args()

    config = MockRobotConfig(
        max_episode_steps=args.max_episode_steps,
        motion_execution=args.motion_execution,
        fault_on_move_calls=tuple(args.fault_on_move_call),
    )
    service = build_service(
        args.output_dir,
        episode_id=args.run_id,
        instruction=args.instruction,
        config=config,
    )
    app = create_app(build_router(service), on_close=service.close)
    try:
        serve(app, host=args.host, port=args.port)
    finally:
        outcome = service.backend.finish("server_shutdown")
        write_json_atomic(Path(args.output_dir).resolve() / "environment-outcome.json", outcome, allow_nan=False)


if __name__ == "__main__":
    main()
