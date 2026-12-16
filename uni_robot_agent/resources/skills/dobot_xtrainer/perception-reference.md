---
name: dobot-xtrainer-perception-reference
description: Dobot X-Trainer world frame, top and wrist camera image-to-world axis mappings, and pure RGB triangulation workflow.
---

# Dobot X-Trainer camera & perception reference

Use this reference to translate pixels across `top`, `left_wrist`, and
`right_wrist` into world coordinates without wasting early turns deriving camera
orientations from scratch.

## World coordinate frame

- Work surface: flat tabletop at `z = 0.0 m`.
- Arm mounts: `left` arm mounted at `y = +0.53 m` (`y > 0`), `right` arm mounted at `y = -0.53 m` (`y < 0`).
- Horizontal axes: `+X` points toward the robot base / operator side (top of `top` view); `-X` points across the table away from the bases (bottom of `top` view). `+Y` points toward the `left` arm base (left side of `top` view); `-Y` points toward the `right` arm base (right side of `top` view).

## Verified camera-to-world axis mappings

From the station hand-eye calibration at `XTRAINER_RESET_POSE`:

- **`top` camera** (gantry overhead near `[-0.45, +0.06, +0.91] m`, tilted ~26.5 deg forward looking down):
  - **`+col` (image right) ≈ world `-Y`**: the `left` arm appears on the **left** side of `top`; the `right` arm appears on the **right** side.
  - **`+row` (image down) ≈ world `-X`**: top of `top` is closer to the robot bases (`+X`); bottom of `top` is farther across the table (`-X`).
- **`left_wrist` at reset (`yaw = 0`)**:
  - Camera origin sits ~6.8 cm inward toward `-Y` and ~14.4 cm above `left_grasp_site`.
  - `+col` ≈ world `-X`; `+row` ≈ world `+Y`.
- **`right_wrist` at reset (`yaw = pi`)**:
  - Camera origin sits ~6.7 cm inward toward `+Y` and ~14.0 cm above `right_grasp_site`.
  - `+col` ≈ world `+X`; `+row` ≈ world `-Y`.

## Pure RGB localization (`has_depth=false`)

- `locate(method="triangulate")` takes `[row, col]` zero-based integer coordinates matching `snapshot_id` (`row` first, `col` second); pinhole projection yields `(u, v) = (col, row)`. Do **not** call `locate(method="pixels")` when `has_depth=false`.
- Pair `top` with the nearer wrist camera on distinct, high-contrast features (e.g., object corners, rim edges, or center marks) visible in both views of the same snapshot.
- If `geometry.valid=false` (e.g., `reprojection_errors_px > 3.0`), inspect the returned `triangulate_*` overlay markers to see which view is slightly off, refine the pixel correspondence—or move the wrist camera closer for a cleaner angle/baseline—and retry. Do not immediately give up after one mismatch.
- Never call `finish(status="success")` unless the task physically succeeded and was verified in current observations; use `status="failure"` or `status="give_up"` if the task cannot be completed.

## Fingertip tactile sensing (when role="tactile" is present)

- `left_tactile` / `right_tactile` are uncalibrated fingertip GelSight Mini elastomer RGB views (`has_calibration=false`, `has_depth=false`). Never pass them to `locate(method="triangulate")` or `locate(method="pixels")`.
- Use both the tactile RGB image and `state.arms.<arm>.metadata.tactile`:
  - `contact_detected` (`bool`) and `contact_area_ratio` confirm physical contact after `grasp` or clear separation after `release`.
  - `contact_centroid_uv` (`[u, v]` in `[0, 1]`, `None` when not contacting) shows whether contact sits centered near `[0.5, 0.5]` or is grazing a pad edge.
  - During transport/lift, a sharp rise in `slip_delta` paired with falling `contact_area_ratio` indicates slip or loss of grip—stop and re-grasp rather than lifting blindly.
  - `motion` estimates how the elastomer surface moved between the last two tactile frames (`method` is `markers` when dark marker dots are tracked, otherwise `optical_flow`):
    - `frame_disp_xy_px` / `frame_disp_mm`: mean gel translation per frame (mm uses the GelSight Mini 320x240 scale, ~0.0634 mm/px).
    - `frame_rotation_rad` / `total_rotation_rad`: rigid rotation of the tracked gel points (rad); `frame_divergence` is the area change ratio of the pattern (positive = spreading, negative = compressing).
    - `moved_fraction`: fraction of tracked markers / flow points moving at least ~1 px / 0.4 px in the last frame. A near-zero `moved_fraction` with high `slip_delta` or continued wrist rotation means the tactile surface is not moving with the fingers (stalled or lost contact); a sudden drop in `total_rotation_rad` change while the wrist keeps turning is the tactile signature of a stopped/jammed turn.
    - `motion` is absent when tracking is lost or no textured region exists; fall back to the image and the contact fields in that case.
