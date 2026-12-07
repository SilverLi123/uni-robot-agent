"""Bind X-Trainer 14-DOF Pi0.5 predictions to CoordinatedDeviceStep or EpisodeInfo JointCommand."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from uni_robot_agent.services.actor.backends.xtrainer.config import CAMERAS, default_xtrainer_profile
from uni_robot_agent.services.actor.contracts import ActorObservation, NumericChunk, validate_vector
from uni_robot_agent.services.actor.images import encode_image
from uni_robot_agent.services.environment.contracts import EpisodeInfo
from uni_robot_agent.services.environment.device_contracts import (
    CoordinatedDeviceStep,
    DeviceEpisodeInfo,
    DeviceRequest,
)
from uni_robot_agent.tools.hybrid.adapters.arm_gripper import ArmActionLayout, ArmGripperBinding
from uni_robot_agent.tools.hybrid.contracts import HybridCapabilities, Proposal, StepOutcome
from uni_robot_agent.tools.hybrid.decisions import validate_decision

COMPONENTS = ("left_arm", "left_gripper", "right_arm", "right_gripper")
GROUPS = ("dual_arm", "left", "right")
ARM_JOINTS = tuple(f"j{i}" for i in range(1, 7))


class DobotXTrainerBinding:
    """Semantic binding between 14-DOF X-Trainer Pi0.5 chunks and DeviceEpisodeInfo."""

    name = "dobot_xtrainer_joint"
    reviewer_supported = True
    reviewer_prompt = Path(__file__).resolve().parents[2] / "resources/prompts/actor/hybrid_decision.md"

    def __init__(self, description: DeviceEpisodeInfo, actor_info) -> None:
        if not isinstance(description, DeviceEpisodeInfo) or description.integration != "dobot_xtrainer":
            raise ValueError("DobotXTrainerBinding requires a prepared dobot_xtrainer device episode")
        self.description = description
        self.profile = actor_info.profile
        expected_profile = default_xtrainer_profile(
            action_horizon=self.profile.action_horizon,
            control_frequency_hz=self.profile.control_frequency_hz,
        )
        if (
            self.profile.cameras != expected_profile.cameras
            or self.profile.observation_fields != expected_profile.observation_fields
            or self.profile.action_fields != expected_profile.action_fields
        ):
            raise ValueError("Actor profile does not match the 14-DOF Dobot X-Trainer joint+gripper layout")

        self.devices = {item.name: item for item in description.environment.devices}
        if set(self.devices) != {"robot", *COMPONENTS}:
            raise ValueError("Dobot X-Trainer requires robot assembly, left_arm, left_gripper, right_arm, right_gripper")
        assembly = self.devices["robot"]
        if assembly.kind != "assembly" or "coordinated_step" not in assembly.capabilities:
            raise ValueError("Dobot X-Trainer requires a coordinated robot assembly")
        for arm_name in ("left_arm", "right_arm"):
            arm = self.devices[arm_name]
            limits = np.asarray(arm.joint_limits, dtype=float)
            if len(arm.joint_names) != 6 or limits.shape != (6, 2) or not np.isfinite(limits).all():
                raise ValueError(f"{arm_name} requires 6 finite joint limits")
        for grip_name in ("left_gripper", "right_gripper"):
            grip = self.devices[grip_name]
            if grip.joint_names != ["opening"] or grip.joint_limits != [(0.0, 1.0)]:
                raise ValueError(f"{grip_name} requires normalized ['opening'] in [0.0, 1.0]")
        if not set(CAMERAS) <= {cam.name for cam in description.environment.cameras}:
            raise ValueError("Dobot X-Trainer requires top, left_wrist, and right_wrist cameras")

        horizon = self.profile.action_horizon
        self.capabilities = HybridCapabilities(
            groups=GROUPS,
            constraint_schema={"type": "object", "properties": {}, "additionalProperties": False},
            default_actions=min(32, horizon),
            max_actions=min(50, horizon),
            default_max_chunks=4,
        )

    @property
    def action_horizon(self) -> int:
        return self.profile.action_horizon

    def validate_scope(self, active_groups: list[str], constraints: dict) -> dict:
        if (
            not isinstance(active_groups, list)
            or not active_groups
            or len(set(active_groups)) != len(active_groups)
            or not set(active_groups) <= set(GROUPS)
        ):
            raise ValueError(f"active_groups must be a nonempty subset of {list(GROUPS)}")
        if not isinstance(constraints, dict) or constraints:
            raise ValueError("Dobot X-Trainer currently requires empty constraints")
        active_sides = {"left", "right"} if "dual_arm" in active_groups else set(active_groups)
        return {"active_groups": list(active_groups), "active_sides": sorted(active_sides)}

    def _measured_vector(self, manifest: dict) -> tuple[list[float], dict[str, list[float]]]:
        devices = manifest["state"]["devices"]
        per_component: dict[str, list[float]] = {}
        vector: list[float] = []
        for comp in COMPONENTS:
            device = self.devices[comp]
            raw = devices[comp]["joint_positions"]
            if set(raw) != set(device.joint_names):
                raise ValueError(f"Measured state for {comp} does not match declared joints")
            vals = [float(raw[name]) for name in device.joint_names]
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"Non-finite measured values in {comp}")
            per_component[comp] = vals
            vector.extend(vals)
        return vector, per_component

    def encode_observation(self, inputs, instruction: str) -> ActorObservation:
        state_vec, _ = self._measured_vector(inputs.manifest)
        validate_vector(state_vec, self.profile.observation_fields, "observation")
        encoded = {}
        for cam_name in CAMERAS:
            with Image.open(inputs.images[cam_name]) as img:
                encoded[cam_name] = encode_image(np.asarray(img.convert("RGB"), dtype=np.uint8))
        return ActorObservation(instruction=instruction, state=state_vec, images=encoded)

    def decode_prediction(self, prediction, manifest: dict, images: dict[str, str], scope: dict) -> Proposal:
        if not isinstance(prediction, NumericChunk):
            raise ValueError("Dobot X-Trainer requires numeric actor predictions")
        raw = np.asarray(prediction.actions, dtype=float)
        if raw.shape != (self.action_horizon, 14) or not np.isfinite(raw).all():
            raise ValueError(f"Expected finite ({self.action_horizon}, 14) X-Trainer action chunk, got {raw.shape}")

        _, measured = self._measured_vector(manifest)
        active_sides = set(scope["active_sides"])
        scoped = raw.copy()
        rows = []
        clipped = 0
        slices = {
            "left_arm": (0, 6, "left"),
            "left_gripper": (6, 7, "left"),
            "right_arm": (7, 13, "right"),
            "right_gripper": (13, 14, "right"),
        }

        for values in scoped:
            joints: dict[str, dict[str, float]] = {}
            for comp, (start, stop, side) in slices.items():
                device = self.devices[comp]
                limits = np.asarray(device.joint_limits, dtype=float)
                if side not in active_sides:
                    values[start:stop] = measured[comp]
                requested = values[start:stop].copy()
                applied = np.clip(requested, limits[:, 0], limits[:, 1])
                clipped += int(np.count_nonzero(requested != applied))
                values[start:stop] = applied
                joints[comp] = {
                    name: float(val)
                    for name, val in zip(device.joint_names, applied.tolist(), strict=True)
                }
            validate_vector(values.tolist(), self.profile.action_fields, "action")
            command = CoordinatedDeviceStep(device="robot", joints=joints)
            rows.append(command.model_dump(mode="json"))

        return Proposal(
            rows=rows,
            state_version=manifest["state"]["state_version"],
            current_state=manifest["state"]["devices"],
            images=images,
            raw_actions=raw,
            scoped_actions=scoped,
            metadata={
                "episode_started": manifest["state"]["completed_commands"] > 0,
                "clipped_values": clipped,
                "action_kind": "14dof_absolute_joints_and_grippers",
                "active_sides": sorted(active_sides),
            },
        )

    def preview(self, proposal: Proposal, environment) -> dict:
        del environment
        return {
            "trajectory": proposal.rows,
            "interpretation": "14-DOF absolute joint and normalized gripper targets; not predicted contact or clearance.",
        }

    def review_context(self, proposal: Proposal, scope: dict) -> dict:
        return {
            "current_state": proposal.current_state,
            "preview": proposal.preview,
            "scope": scope,
            "episode_started": proposal.metadata["episode_started"],
            "device_descriptions": [item.model_dump(mode="json") for item in self.devices.values()],
        }

    def validate_decision(self, decision: dict, context: dict, actions_per_chunk: int) -> dict:
        return validate_decision(decision, context, actions_per_chunk)

    def plan(self, proposal: Proposal, decision: dict, scope: dict) -> list[dict]:
        del scope
        if decision["mode"] == "stop":
            return []
        if (
            decision["mode"] != "student"
            or type(decision["steps"]) is not int
            or not 1 <= decision["steps"] <= len(proposal.rows)
        ):
            raise ValueError("Dobot X-Trainer supports a bounded student prefix or stop")
        return proposal.rows[: decision["steps"]]

    def compile_row(self, row: dict, state) -> CoordinatedDeviceStep:
        del state
        return CoordinatedDeviceStep.model_validate(row)

    def dispatch(self, environment, command: CoordinatedDeviceStep, expected_state_version: int):
        return environment.device_step(DeviceRequest(command=command, expected_state_version=expected_state_version))

    def outcome(self, reply, command: CoordinatedDeviceStep) -> StepOutcome:
        del command
        feedback = reply.feedback
        status = reply.execution_status
        count = feedback["steps_executed"]
        if type(count) is not int or count not in (0, 1) or (status == "completed" and count != 1):
            raise ValueError("Dobot X-Trainer receipt must establish at most one native step")
        return StepOutcome(
            status=status,
            completed_samples=int(status == "completed"),
            execution_started=count > 0,
            duration_s=feedback["duration_s"],
            stop_reason="native_terminal" if reply.state_after.ended else feedback.get("stop_reason"),
            feedback=feedback,
        )


class DobotXTrainerSimBinding(ArmGripperBinding):
    """Semantic binding for MuJoCo dual-arm Dobot X-Trainer episodes using standard EpisodeInfo."""

    def __init__(self, description: EpisodeInfo, actor_info) -> None:
        if not isinstance(description, EpisodeInfo) or description.integration != "dobot_xtrainer":
            raise ValueError("DobotXTrainerSimBinding requires a dobot_xtrainer EpisodeInfo environment")
        environment = description.environment
        if tuple(arm.name for arm in environment.arms) != ("left", "right"):
            raise ValueError("Dobot X-Trainer simulation requires ('left', 'right') arms")
        for arm in environment.arms:
            if tuple(arm.joint_names) != ARM_JOINTS or arm.control is None or set(arm.control.commands) != {"joints", "pose"}:
                raise ValueError("Dobot X-Trainer simulation must publish 6 Nova 2 joints and pose+joints control")

        expected_profile = default_xtrainer_profile(
            action_horizon=actor_info.profile.action_horizon,
            control_frequency_hz=actor_info.profile.control_frequency_hz,
        )
        if (
            actor_info.profile.cameras != expected_profile.cameras
            or actor_info.profile.observation_fields != expected_profile.observation_fields
            or actor_info.profile.action_fields != expected_profile.action_fields
        ):
            raise ValueError("Actor profile does not match the 14-DOF Dobot X-Trainer joint+gripper layout")

        layout = {
            arm: ArmActionLayout(
                joints=tuple(f"{arm}_joint_{i}" for i in range(1, 7)),
                gripper=f"{arm}_gripper",
            )
            for arm in ("left", "right")
        }
        super().__init__(
            name="dobot_xtrainer_joint",
            description=description,
            actor_info=actor_info,
            action_layout=layout,
            observation_encoder=lambda state: [
                number
                for arm in ("left", "right")
                for number in (*state["arms"][arm]["joints"], state["arms"][arm]["gripper"])
            ],
            camera_map={cam: cam for cam in CAMERAS},
            clip_grippers=True,
            default_actions=min(25, actor_info.profile.action_horizon),
            max_actions=min(40, actor_info.profile.action_horizon),
            default_max_chunks=4,
        )


def create_binding(name: str | None, args, description: DeviceEpisodeInfo | EpisodeInfo, actor_info):
    del args
    if name not in (None, DobotXTrainerBinding.name):
        raise ValueError("Select dobot_xtrainer_joint for this actor")
    if isinstance(description, DeviceEpisodeInfo):
        return DobotXTrainerBinding(description, actor_info)
    if isinstance(description, EpisodeInfo):
        return DobotXTrainerSimBinding(description, actor_info)
    raise ValueError(f"Unsupported episode description type: {type(description).__name__}")
