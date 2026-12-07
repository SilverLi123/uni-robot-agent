"""ActorBackend implementation forwarding exclusive requests to X-Trainer's WebSocket server."""
from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence

import numpy as np

from uni_robot_agent.services.actor.backend import ActorWork
from uni_robot_agent.services.actor.contracts import ActorInfo, NumericChunk
from uni_robot_agent.services.actor.images import decode_image
from uni_robot_agent.services.errors import ServiceError

from .config import XTrainerActorConfig
from .wire import PROTOCOL_VERSION, XTrainerProtocolError, XTrainerWebSocketClient, preprocess_top_image


class XTrainerActorBackend:
    """Bridge one exclusive X-Trainer WebSocket policy server through ActorService."""

    def __init__(self, config: XTrainerActorConfig) -> None:
        self.config = config
        profile = config.resolved_profile()
        self.info = ActorInfo(
            model=config.model,
            runtime="xtrainer_ws",
            model_id=hashlib.sha256(json.dumps(config.identity(), sort_keys=True).encode()).hexdigest(),
            checkpoint_sha256=config.checkpoint_sha256,
            model_config_name=config.model_config_name,
            profile=profile,
        )
        self._lock = threading.Lock()
        self._active: XTrainerWebSocketClient | None = None
        self._failed = False
        self._closed = False

    def create_session(self) -> XTrainerWebSocketClient:
        with self._lock:
            if self._closed or self._failed or self._active is not None:
                raise ServiceError(
                    "upstream_unavailable",
                    "X-Trainer actor requires an exclusive healthy upstream session",
                    status=409,
                    details={"accepted": False},
                )
            client = XTrainerWebSocketClient(
                self.config.upstream_url,
                timeout_s=self.config.request_timeout_s,
                image_jpeg_quality=self.config.image_jpeg_quality,
            )
            try:
                metadata = client.connect()
                self._validate_server_metadata(metadata)
                client.reset()
            except Exception:
                self._failed = True
                client.close()
                raise
            self._active = client
            return client

    def _validate_server_metadata(self, metadata: dict) -> None:
        if metadata.get("protocol") != "xtrainer.websocket.msgpack":
            raise XTrainerProtocolError(f"Unexpected X-Trainer protocol: {metadata.get('protocol')!r}")
        if metadata.get("protocol_version") != PROTOCOL_VERSION:
            raise XTrainerProtocolError(f"Unexpected protocol_version: {metadata.get('protocol_version')!r}")
        policy = metadata.get("policy")
        if not isinstance(policy, dict):
            raise XTrainerProtocolError("Server metadata is missing policy description")
        if policy.get("state_dim") != 14 or policy.get("action_dim") != 14:
            raise XTrainerProtocolError(
                f"Expected 14-DOF state/action policy, got state_dim={policy.get('state_dim')}, "
                f"action_dim={policy.get('action_dim')}"
            )
        chunk_size = policy.get("chunk_size")
        horizon = self.info.profile.action_horizon
        if isinstance(chunk_size, int) and chunk_size < horizon:
            raise XTrainerProtocolError(
                f"Upstream chunk_size ({chunk_size}) is smaller than configured action_horizon ({horizon})"
            )

    def predict_batch(self, requests: Sequence[ActorWork]) -> list[NumericChunk | Exception]:
        if len(requests) != 1:
            raise ValueError("X-Trainer actor backend supports max_batch_size=1")
        work = requests[0]
        with self._lock:
            if self._closed or self._failed or self._active is None or work.state is not self._active:
                return [RuntimeError("X-Trainer actor session is not available")]
            try:
                state = np.asarray(work.observation.state, dtype=np.float32)
                if state.shape != (14,) or not np.all(np.isfinite(state)):
                    raise ValueError("Expected finite 14-D observation state")
                images: dict[str, np.ndarray] = {}
                for cam_name in self.info.profile.cameras:
                    rgb = decode_image(work.observation.images[cam_name])
                    if cam_name == "top" and self.config.preprocess_top_camera:
                        rgb = preprocess_top_image(rgb)
                    images[cam_name] = rgb
                payload = {
                    "state": state,
                    "images": images,
                    "task": work.observation.instruction,
                }
                response = self._active.infer(payload)
                actions = np.asarray(response.get("action"), dtype=np.float64)
                if actions.ndim == 1:
                    actions = actions[None, :]
                horizon = self.info.profile.action_horizon
                if actions.ndim != 2 or actions.shape[1] != 14 or actions.shape[0] < horizon:
                    raise XTrainerProtocolError(
                        f"Expected action shape (>={horizon}, 14), got {actions.shape}"
                    )
                if not np.all(np.isfinite(actions[:horizon])):
                    raise XTrainerProtocolError("Upstream policy returned non-finite actions")
                return [NumericChunk(actions=actions[:horizon].tolist())]
            except Exception as error:  # noqa: BLE001 - propagate through actor receipt without replay.
                self._failed = True
                return [error]

    def close_session(self, state: object) -> None:
        with self._lock:
            if state is None or state is not self._active:
                return
            self._active = None
            state.close()  # type: ignore[attr-defined]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            active = self._active
        self.close_session(active)
