---
name: dobot-xtrainer-robot-reference
description: Dobot X-Trainer dual-arm geometry, wrist D405 and Link5 collision clearance, bimanual coordination rules, step budgets, and Direct gripper control.
---

# Dobot X-Trainer robot & bimanual control reference

## Frames, reset posture, and Link5 height

- At `XTRAINER_RESET_POSE`, grasp sites sit near `[-0.067, +0.185, 0.189] m` (`left`) and `[-0.067, -0.185, 0.189] m` (`right`).
- Top-down home orientations keep the wrist D405 cameras facing inward:
  - `left`: `[roll=3.1416, pitch=0.0, yaw=0.0]` (`quat_wxyz=[0, 1, 0, 0]`)
  - `right`: `[roll=3.1416, pitch=0.0, yaw=3.1416]` (`quat_wxyz=[0, 0, 1, 0]`)
- `<arm>_Link5` sits ~27.5 cm directly above `<arm>_grasp_site` in top-down posture (`z ≈ 0.464 m` at reset). Check both wrist cameras **and** overhead Link5 vertical height when planning close bimanual passes.

## Wrist D405 & Link5 collision clearance

- Both wrist D405 cameras protrude ~6.8 cm **inward** toward `y = 0` at ~14 cm above `<arm>_grasp_site`.
- Opposing top-down arms (`left yaw=0`, `right yaw=pi`) point their wrist cameras directly at each other. Keeping both grasp sites closer than ~18–20 cm along Y at similar heights triggers preflight `inter_arm_collision` (`left_wrist_cam_col <-> right_wrist_cam_col` or `Link5 <-> wrist_cam_col`).
- **Single-arm central work**: before moving one arm near `y ≈ 0`, park the idle arm outward (e.g., `|y| >= 0.24 m, z >= 0.21 m`) so its wrist camera stays clear of central transit paths.

## Bimanual container-hold & aerial insertion / handover

When one arm suspends a bin/container while the other arm inserts or drops an object inside:

1. **Grasp the outboard rim**: Have the holding arm grasp the container's **outer rim closest to its own side** (`+Y` edge for `left`, `-Y` edge for `right`) so the open interior faces the other arm and the holding Link5/D405 remain outboard rather than blocking the cavity.
2. **Hold the container low**: Suspend the container **3–6 cm above the table** (grasp site typically `z ≈ 0.08–0.11 m` rather than `>= 0.14 m`) so the holding arm's Link5 stays low and leaves high overhead space clear.
3. **Move one arm at a time in the shared center**: Position the holding arm first, then transit the inserting arm from the opposite side at high clearance (`z >= 0.24 m`) over the open cavity, descend vertically, `release`, and withdraw vertically before moving the container arm.

## Motion budgets (`max_steps`), J6 limits, and Direct grippers

- **Step budgets**: Long cross-table moves or simultaneous translation + `90–180 deg` yaw rotations regularly exceed a single `max_steps=24` stage. Use `max_steps=24` per stage and chain long multi-segment moves with `move(waypoints=[...])` (or split large yaw rotations and translations near obstacles).
- **Cable-safe wrist limit**: J6 is limited to `±110 deg` (`±1.92 rad`) around `XTRAINER_RESET_POSE` (`left j6 in [-0.35, +3.49]`, `right j6 in [-3.49, +0.35]`). Use re-grasp cycles for multi-turn rotations.
- **Direct grippers**: Full-stroke `grasp` and `release` succeed in a **single call** (`max_gripper_delta=1.0`, `0.1/tick` physical ramping, preload preserved automatically during transport). Do not chain artificial partial `release` steps just to close or open.
- **Return to reset**: Read the initial posture from `view_env_state(step=0)` (or `XTRAINER_RESET_POSE`), lift vertically clear of objects/bins before returning, and explicitly reset **both** arms when requested.

## Fast low-turn execution

- **Chain obstacle-free multi-stage trajectories**: Use `move(waypoints=[stage1, stage2, ...])` to execute up to 6 sequential stages in a single tool call—for example `[pre-grasp, descend]`, `[lift, transit-over-bin, lower]`, or `[lift-clear, both-arms-reset]`. Each stage shares `profile` and `max_steps` (up to `24`), stops early on any blocked/unreached stage, and saves an entire LLM round-trip per merged move.
- **Move both arms together when paths stay clear**: Combine simultaneous non-crossing arm motions into one `move(targets=[left, right])` call instead of two serial calls.
- **Avoid redundant `capture_scene` calls**: Every `move`, `grasp`, and `release` already returns fresh `snapshot_id`, `top`, and active wrist images; call `capture_scene` only when you need an uninvolved camera or a fresh pose before planning.
