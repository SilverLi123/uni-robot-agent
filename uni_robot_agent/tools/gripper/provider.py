"""Model-facing arm-pose and scalar-gripper operations."""
from __future__ import annotations

from uni_robot_agent.context.prompt import PromptContribution
from uni_robot_agent.execution.scheduler import ToolExecutionPolicy
from uni_robot_agent.services.environment.contracts import EpisodeInfo, RequestRejected
from uni_robot_agent.tools.toolkit import ActionOutcome, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema
from uni_robot_agent.tools.gripper.contracts import MOTION_PROFILES, GripperRequest, HoldRequest, MoveRequest, motion_profiles
from uni_robot_agent.tools.gripper.opening import native_opening, normalized_opening_tolerance
from uni_robot_agent.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor, motion_execution
from uni_robot_agent.tools.presentation import round_physical, state_for_model
from uni_robot_agent.tools.scene.perception import snapshot_images, snapshot_metadata

POSE6 = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6,
         "description": "Absolute world grasp-site [x,y,z,roll,pitch,yaw]; metres and fixed-axis XYZ radians, R=Rz(yaw)@Ry(pitch)@Rx(roll)."}
OPENING = {"type": "number", "minimum": 0, "maximum": 1, "description": "Normalized opening: 0=closed, 1=open."}
NAMES = ("move", "grasp", "release", "hold")
# Motion stops after which the requested action did not finish as planned.
INCOMPLETE_STOPS = frozenset({"planning_rejected", "unsafe_motion", "tracking_interrupted", "native_end",
                              "operator_recovery_required",
                              # A whole path that ran only its verified reachable part.
                              "reachable_prefix"})
# The step receipt's recovery facts (StepReceipt) that decide how a failed action may continue.
RECOVERY_FACTS = ("execution_outcome", "stop_confirmed", "requires_operator_recovery")


def tool_policies():
    return {name: ToolExecutionPolicy(resource_key="episode", return_mode="background",
            concurrency="exclusive", mutates_world=True) for name in NAMES}


def tool_specs(arms, *, opening_models=None, profiles=MOTION_PROFILES, normalized_opening_tolerance=None,
               execution="stepwise", has_tactile=False):
    opening_models = opening_models or {}
    wholepath = execution == "wholepath"
    when = "once after the path" if wholepath else "within the same max_steps budget"
    # Without a metric model, a declared tolerance checks the measured 0-1 opening instead.
    tracking = (f"A calibrated explicit opening is tracked {when};"
                if opening_models or normalized_opening_tolerance is None else
                f"An explicit opening is checked against the measured 0-1 opening within "
                f"{normalized_opening_tolerance:g} (opening_basis=measured_normalized_opening), {when}; "
                "a reading the environment does not mark as measured stays unknown;")
    after_arrival = (" a blocked or slipping gripper reports opening_status=not_reached." if wholepath else
                     " after pose arrival the arm holds while the opening continues.")
    # Stepwise waypoint behaviour that one preflighted path does not have.
    waypoint_recovery = ("" if wholepath else
        "On supported backends, a rejected waypoint may trigger one search for a temporary execution goal within 80% "
        "of those tolerances. Native waypoint IK remains strict; arrival still uses measured error from the original "
        "goal. There is no automatic return to the exact center or coarse-to-fine phase. Inspect goal_recovery and "
        "per-arm execution_target_position/execution_target_quaternion when recovery occurs. ")
    rotation_budget = "" if wholepath else "Rotation consumes displacement budget. "
    path = (" One move is one preflighted path: the environment checks the whole path before dispatch, runs it "
            "without intermediate stops and arrival is checked once. The profile increment is a path segment, not "
            "a speed, and increment times max_steps bounds travel. A distant or blocked target may stop at "
            "reachable_prefix, which is not the original goal." if wholepath else "")
    holding = ("holding every arm joint at its measured angle in one command; steps sets its duration in control "
               "periods. An arm resting outside the end-effector workspace is reported in hold_reports and does not "
               "stop the gripper command" if wholepath else "holding fresh arm poses")
    if opening_models and set(opening_models) != set(arms):
        raise ValueError("Opening calibration must cover all tool arms")
    opening_key = "gripper_opening_m" if opening_models else "gripper"
    opening = ({"type": "number", "minimum": 0,
                "maximum": max(m["max_opening_m"] for m in opening_models.values()),
                "description": "Full inward pad gap in metres; 0 requests native preload closure. Omit to retain the drive target."}
               if opening_models else OPENING)
    arm = {"type": "string", "enum": list(arms)}

    def targets(properties=None, required=()):
        return {"type": "array", "minItems": 1, "maxItems": len(arms),
                "items": schema({"arm": arm, **(properties or {})}, ("arm", *required))}

    budget = {"type": "integer", "minimum": 1, "maximum": 24, "default": 24}
    position_tolerance = {"type": "number", "minimum": .001, "maximum": .1}
    orientation_tolerance = {"type": "number", "minimum": .02, "maximum": .5}
    profiles = "; ".join(
        f"{name}: {limits.max_step_m:g}m increments/{limits.position_tolerance_m:g}m position/{limits.orientation_tolerance_rad:g}rad orientation tolerance"
        for name, limits in profiles.items()
    )
    move_targets_schema = targets({"pose": POSE6, opening_key: opening}, ("pose",))
    arm_cameras_desc = "participating arms' wrists and tactile cameras" if has_tactile else "participating arms' wrists"
    specs = [
        ToolSpec("move",
            "Move coordinated arms to absolute world grasp-site poses [x,y,z,roll,pitch,yaw], in metres and fixed-axis XYZ radians (R=Rz(yaw)@Ry(pitch)@Rx(roll)). All six values are required; both position and orientation are checked against the original goal and its tolerances. Copy the measured orientation to translate without reorienting, or the measured position to rotate in place. Omitted gripper preserves the previous command; a supplied opening applies during motion, not after arrival. "
            "Supply either `targets` (single stage) OR `waypoints` (1..6 sequential target stages executed in order in one call, stopping immediately if any stage does not finish cleanly; mutually exclusive with `targets`). "
            f"Profiles: {profiles}. Profiles add no offset. Tolerances define final arrival around the original goal. {waypoint_recovery}Position and orientation interpolate together; one goal does not express 'move then rotate'. Use separate calls and inspect completed feedback before dependent actions. {rotation_budget}These are target bounds, not collision guarantees. Unlisted arms hold; target list order is not a sequence. Inspect feedback.pose_reached, targets_reached, per-arm opening_reached, steps_executed and stop_reason. {tracking}{after_arrival} opening_stalled/opening_unavailable are not target completion or contact evidence. Omitted opening retains the complete drive intent without requiring a held object to close to zero. Pose arrival is not object contact. Returns state, feedback, snapshot_id and final RGB images from the first scene camera and {arm_cameras_desc} when available." + path,
            schema({"profile": {"type": "string", "enum": list(MOTION_PROFILES), "default": "standard"},
                    "targets": move_targets_schema,
                    "waypoints": {"type": "array", "minItems": 1, "maxItems": 6, "items": move_targets_schema,
                                  "description": "Ordered sequence of 1-6 target lists to execute sequentially in one call (e.g. pre-grasp then descend). Mutually exclusive with targets."},
                    "max_steps": budget, "position_tolerance_m": position_tolerance,
                    "orientation_tolerance_rad": orientation_tolerance}, ())),
        *[ToolSpec(name,
            f"{verb} selected grippers while {holding}. Reports executed control steps and measured opening; object attachment or release must be verified from observations. Returns snapshot_id and final RGB images from the first scene camera and {arm_cameras_desc} when available; inspect the object effect. Shared control-step budget 1..12; unlisted arms hold.",
            schema({"targets": targets({"opening_m": opening} if opening_models and name == "release" else {}), "steps": {"type": "integer", "minimum": 1, "maximum": 12, "default": 6}}, ("targets",)))
          for name, verb in (("grasp", "Close"), ("release", "Open"))],
        ToolSpec("hold",
            ("Hold every arm joint at its measured angle and existing gripper commands, in one command lasting steps "
             "control periods. steps=1..40; native" if wholepath else
             "Advance physics holding measured arm poses and existing gripper commands. steps=1..40; native")
            + " termination stops early. Returns snapshot_id and the first scene camera RGB image when available. Inspect completed feedback and images; this consumes action steps.",
            schema({"steps": {"type": "integer", "minimum": 1, "maximum": 40, "default": 1}})),
    ]
    if opening_models:
        from dataclasses import replace
        notes = {
            "move": " gripper_opening_m is a full pad gap in metres; omit to retain the drive target.",
            "release": " Optional opening_m per target requests a partial opening in metres; omission opens fully.",
        }
        specs = [replace(spec, description=spec.description.replace("gripper_targets", "gripper_openings_m")
                         + notes.get(spec.name, "")) for spec in specs]
    return specs


class GripperTools(ToolProvider):
    provider_id = "gripper"

    def __init__(self, episode, *, names=NAMES):
        if not names or len(set(names)) != len(names) or not set(names) <= set(NAMES):
            raise ValueError("Select distinct supported gripper tools")
        self.names = tuple(names)
        self.episode = episode
        self.opening_models = episode.description.environment.metadata.get("gripper_opening_models", {})

    @property
    def prompt_contributions(self):
        names = self.names
        return (PromptContribution(system=(
            "Gripper operation labels (not fixed callable names): " + ", ".join(names) + ". "
            "Tool schemas define parameters, defaults, limits and returned evidence. "
            "Read each arm's control_frame and grasp_site_description in the environment description. "
            "call_ok reports call validity, not motion or object success. "
            "Direct feedback reports the whole call: steps_executed counts accepted control commands; executed_native_steps counts environment steps. "
            "Read state.native_steps, state.ended and remaining_steps for episode progress. "
            "Environment state uses arms[arm].control_pose, joints, gripper (normalized measured opening) and gripper_command (complete normalized drive intent, retained across accepted actions). "
            "When metric calibration is available, arm metadata.gripper_opening_m is the actual signed pad gap in metres; gripper_target_opening_m describes the retained intent, and gripper_applied_target_opening_m describes the native slew-limited target. "
            "To preserve grip, omit the gripper argument; copying measured opening changes the command. "
            "control_pose and feedback.actual_position measure the registered grasp site. State control_pose keeps its position and wxyz quaternion; move inputs and feedback.arms[arm].target_pose/actual_pose use six values in metres and XYZ radians. Grasp-site arrival does not establish object attachment. "
            "Direct action snapshot_id identifies the returned RGB observation. camera_calibration contains same-frame intrinsic_K and T_world_from_optical for calibrated cameras; disabled or unsupported cameras have no metric calibration. An artifact_error means observation delivery failed, not that acknowledged motion failed; do not repeat an action to recover its images."
        ), source="tools/gripper"),)

    def get_tools(self):
        return self._bind_tools()

    def get_declared_tools(self):
        return self._bind_tools()

    def _bind_tools(self):
        metadata = self.episode.description.environment.metadata
        cameras = self.episode.description.environment.cameras
        specs = tool_specs([arm.name for arm in self.episode.description.environment.arms],
                           opening_models=self.opening_models,
                           profiles=motion_profiles(metadata.get("motion_profiles")),
                           normalized_opening_tolerance=normalized_opening_tolerance(metadata),
                           execution=motion_execution(metadata),
                           has_tactile=any(camera.role == "tactile" for camera in cameras))
        return bind_tools([spec for spec in specs if spec.name in self.names], provider_id=self.provider_id,
                          handlers={name: getattr(self, name) for name in self.names}, invoke=self.invoke)

    def invoke(self, handler, **arguments):
        before = self.episode.state.state_version
        output = self.episode.invoke(handler, **arguments)
        if output.action is None and not output.success:
            # A program that failed after acknowledged steps did move, whatever its error says.
            uncertain = output.extra.get("execution_uncertain") is True
            if uncertain or self.episode.state.state_version != before:
                executed = "unknown" if uncertain else "some"
                output.action = ActionOutcome(complete=False, executed=executed, stopped=self._stopped(executed))
        return output

    def _stopped(self, executed, facts=None):
        # A stepped simulation does not advance between requests, so a known result leaves it at rest.
        # Physical and device environments confirm the stop in the step receipt (stop_confirmed).
        if executed == "unknown":
            return None
        description = self.episode.description
        simulated = (isinstance(description, EpisodeInfo)
                     and not description.environment.metadata.get("physical_hardware"))
        if simulated:
            return True
        facts = facts or {}
        confirmed = facts.get("stop_confirmed") is True and not facts.get("requires_operator_recovery")
        return True if confirmed else None

    def action_outcome(self, feedback, *, uncertain=False, facts=None) -> ActionOutcome:
        """What the action did, for the replanning execution mode (execution/replanning.py).

        ``facts`` are the last primitive receipt's recovery facts (``StepReceipt``):
        ``execution_outcome`` (``none``, ``partial`` or ``unknown``) says what a refused or
        interrupted command ran, ``stop_confirmed`` lets a physical environment resume by
        replanning, and ``requires_operator_recovery`` leaves recovery to the operator.
        """
        facts = facts or {}
        reason = feedback.get("stop_reason")
        outcome = facts.get("execution_outcome")
        uncertain = uncertain or outcome == "unknown"
        # unsafe_motion is detected on an accepted step, and a refused step may still have run in part:
        # the world moved even when no step was counted.
        executed = ("unknown" if uncertain else "some" if reason == "unsafe_motion" or outcome == "partial"
                    else "none" if feedback.get("no_execution") else "some")
        # A release or explicit opening that missed its target is incomplete; a grasp that stops
        # closing on an object is not.
        missed_opening = feedback.get("action") != "grasp" and any(
            arm.get("opening_reached") is False for arm in (feedback.get("arms") or {}).values())
        complete = (not uncertain and feedback.get("targets_reached") is not False
                    and reason not in INCOMPLETE_STOPS and not missed_opening)
        return ActionOutcome(complete=complete, executed=executed, stopped=self._stopped(executed, facts),
                             operator_required=bool(facts.get("requires_operator_recovery")))

    def action_output(self, reply, *, cameras=None, facts=None):
        self.episode.publish(reply)
        image_error = None
        image_metadata = {}
        snapshot = reply.snapshot
        try:
            if cameras != [] and self.episode.description.environment.cameras:
                snapshot = self.episode.observation(cameras)
            images = [] if snapshot is None or cameras == [] else snapshot_images(
                self.episode.env, snapshot, cameras, mirror=self.episode.artifact_mirror
            )
            if images:
                image_metadata = snapshot_metadata(snapshot, [image.name for image in images],
                                                   mirror=self.episode.artifact_mirror)
        except Exception as error:  # noqa: BLE001 - image transport must not replay acknowledged physical work.
            images = []
            image_error = f"{type(error).__name__}: {error}"
        return ToolOutput(extra={"state": state_for_model(self.episode.state.model_dump(mode="json")),
            "remaining_steps": self.episode.remaining_steps, "feedback": round_physical(reply.feedback),
            **({"artifact_error": error} if (error := reply.artifact_error or image_error) else {}),
            "snapshot_id": None if snapshot is None else snapshot["snapshot_id"],
            **image_metadata, "image_cameras": [image.name for image in images]}, images=images,
            action=self.action_outcome(reply.feedback, facts=facts))

    def _run_motion_program(self, request, method, *, cameras=None, opening_feedback=None):
        """Run a model-level action by composing primitive service requests.

        ``EnvironmentClient.step`` is the canonical path: the tool program
        owns waypoint generation and stopping policy, while the service only
        executes one physical command at a time.
        """
        self.episode.require_active()
        start_state = self.episode.state.model_copy(deep=True)
        backend = ClientPrimitiveBackend(self.episode.env, start_state, on_reply=self.episode.accept_primitive)
        feedback = getattr(MotionExecutor(backend), method)(request)
        if opening_feedback:
            feedback["opening_requests"] = opening_feedback
        reply = backend.last_reply
        if reply is None:
            raise RequestRejected("The motion program did not execute a primitive step")
        # The final receipt's recovery facts decide how the executor may continue.
        facts = {key: reply.feedback.get(key) for key in RECOVERY_FACTS}
        # Several primitive receipts form one model tool result.  Publish only
        # the final receipt once and attach the aggregate tool feedback.
        reply = reply.model_copy(update={
            "state_before": start_state,
            "feedback": feedback,
        })
        return self.action_output(reply, cameras=cameras, facts=facts)

    def _metric_targets(self, targets, *, key="gripper_opening_m"):
        converted, feedback = [], {}
        for target in targets:
            row = dict(target)
            if self.opening_models and "gripper" in row:
                raise RequestRejected("Use gripper_opening_m in metres; native gripper is not a tool parameter")
            if key in row:
                model = self.opening_models.get(row["arm"])
                if model is None:
                    raise RequestRejected("This arm has no metric opening calibration")
                row["gripper"], feedback[row["arm"]] = native_opening(row.pop(key), model)
            converted.append(row)
        return converted, feedback

    def move(self, targets=None, waypoints=None, profile="standard", max_steps=24,
                position_tolerance_m=None, orientation_tolerance_rad=None):
        has_targets = targets is not None
        has_waypoints = waypoints is not None
        if has_targets == has_waypoints:
            raise RequestRejected("Specify either targets or waypoints, not both")
        if has_targets:
            converted_targets, opening_feedback = self._metric_targets(targets)
            request = MoveRequest(profile=profile, targets=converted_targets, max_steps=max_steps,
                                  position_tolerance_m=position_tolerance_m,
                                  orientation_tolerance_rad=orientation_tolerance_rad)
            assert request.targets is not None
            arms = [target.arm for target in request.targets]
        else:
            assert waypoints is not None
            converted_stages = []
            opening_feedback = {}
            for stage in waypoints:
                stage_targets, stage_opening = self._metric_targets(stage)
                converted_stages.append(stage_targets)
                opening_feedback.update(stage_opening)
            request = MoveRequest(profile=profile, waypoints=converted_stages, max_steps=max_steps,
                                  position_tolerance_m=position_tolerance_m,
                                  orientation_tolerance_rad=orientation_tolerance_rad)
            assert request.waypoints is not None
            arms = list(dict.fromkeys(target.arm for stage in request.waypoints for target in stage))
        return self._run_motion_program(request, "move",
                                        cameras=self._action_cameras(arms),
                                        opening_feedback=opening_feedback)

    def _action_cameras(self, arms):
        cameras = self.episode.description.environment.cameras
        scene = [camera.name for camera in cameras if camera.role == "scene"]
        attached = [camera.name for camera in cameras
                    if camera.role in ("wrist", "tactile")
                    and (len(self.episode.description.environment.arms) == 1
                         or any(arm in camera.name for arm in arms))]
        return scene[:1] + attached or [camera.name for camera in cameras[:1]]

    def _gripper(self, targets, action, steps):
        if action == "grasp" and any(set(target) != {"arm"} for target in targets):
            raise RequestRejected("grasp takes arm names only and preserves the closing preload")
        targets, opening_feedback = self._metric_targets(targets, key="opening_m")
        request = GripperRequest(arms=[target["arm"] for target in targets], action=action, steps=steps,
                                 openings={target["arm"]: target["gripper"] for target in targets if "gripper" in target})
        return self._run_motion_program(request, "gripper", cameras=self._action_cameras(request.arms),
                                        opening_feedback=opening_feedback)

    def grasp(self, targets, steps=6):
        return self._gripper(targets, "grasp", steps)

    def release(self, targets, steps=6):
        return self._gripper(targets, "release", steps)

    def hold(self, steps=1):
        cameras = [camera.name for camera in self.episode.description.environment.cameras if camera.role == "scene"]
        request = HoldRequest(steps=steps)
        return self._run_motion_program(request, "hold", cameras=cameras[:1] or None)
