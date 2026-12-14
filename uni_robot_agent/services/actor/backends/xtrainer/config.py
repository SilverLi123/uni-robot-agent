"""Configuration and canonical 14-DOF profile for the X-Trainer WebSocket actor backend."""
from __future__ import annotations

from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from uni_robot_agent.services.actor.contracts import ActorField, ActorProfile

CAMERAS = ["top", "left_wrist", "right_wrist"]
IMAGE_CONVENTION = "RGB HWC; top camera arrives upright from the environment and is cropped 20% by the xtrainer actor backend"


def default_xtrainer_profile(*, action_horizon: int = 50, control_frequency_hz: float = 33.0) -> ActorProfile:
    """Build the canonical 14-DOF dual-arm joint+gripper profile matching X-Trainer-Pi05-Lerobot."""
    def _build_fields() -> list[ActorField]:
        fields: list[ActorField] = []
        for side in ("left", "right"):
            for idx in range(1, 7):
                fields.append(
                    ActorField(
                        name=f"{side}_joint_{idx}",
                        unit="rad",
                        semantics="joint_position",
                        control_point=f"{side}_arm",
                    )
                )
            fields.append(
                ActorField(
                    name=f"{side}_gripper",
                    unit="normalized",
                    semantics="normalized_gripper_opening",
                    control_point=f"{side}_gripper",
                    minimum=0.0,
                    maximum=1.0,
                )
            )
        return fields

    return ActorProfile(
        name="dobot_xtrainer_joint",
        cameras=list(CAMERAS),
        observation_fields=_build_fields(),
        action_fields=_build_fields(),
        action_horizon=action_horizon,
        control_frequency_hz=control_frequency_hz,
        image_convention=IMAGE_CONVENTION,
    )


class XTrainerActorConfig(BaseModel):
    """Settings bridging ActorService to an X-Trainer WebSocket policy server."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    upstream_url: str
    model: str = Field(default="xtrainer_pi05", min_length=1)
    model_config_name: str = Field(default="pi05_xtrainer", min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    action_horizon: int = Field(default=50, ge=1, le=128)
    control_frequency_hz: float = Field(default=33.0, gt=0, le=50.0)
    image_jpeg_quality: int = Field(default=85, ge=0, le=100)
    preprocess_top_camera: bool = True
    request_timeout_s: float = Field(default=30.0, gt=0, le=300.0)
    profile: ActorProfile | None = None

    @model_validator(mode="after")
    def validate_config(self) -> XTrainerActorConfig:
        parsed = urlsplit(self.upstream_url)
        if (
            parsed.scheme not in {"ws", "http"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("upstream_url must be a credential-free ws:// or http:// URL")
        resolved = self.resolved_profile()
        if resolved.cameras != CAMERAS:
            raise ValueError(f"X-Trainer profile requires cameras {CAMERAS}")
        if len(resolved.observation_fields) != 14 or len(resolved.action_fields) != 14:
            raise ValueError("X-Trainer profile requires 14 observation and 14 action fields")
        return self

    def resolved_profile(self) -> ActorProfile:
        return self.profile or default_xtrainer_profile(
            action_horizon=self.action_horizon,
            control_frequency_hz=self.control_frequency_hz,
        )

    def identity(self) -> dict:
        return self.model_dump(mode="json", exclude={"upstream_url", "request_timeout_s"}) | {
            "profile": self.resolved_profile().model_dump(mode="json"),
        }


def resolve_config(settings: dict) -> XTrainerActorConfig:
    return XTrainerActorConfig.model_validate(settings)


def service_limits(_config: XTrainerActorConfig) -> dict[str, int]:
    return {"max_batch_size": 1, "max_sessions": 1}
