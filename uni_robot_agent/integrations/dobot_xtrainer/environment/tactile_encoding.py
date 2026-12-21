"""GelSight Mini marker tracking, tactile encoding, and composite rendering.

Implements an offline-testable optical marker encoder and 0.5-second slip
residual detector aligned with the upstream ``Tactile-planner-VLA``
(``tactile-encoder`` branch) GelSight Mini pipeline:

1. Calibration constants and coordinate conventions (`TactileContract`).
2. Background-subtracted dark-dot marker detection + 7x9 lattice reference
   (`build_marker_reference`, `check_marker_reference`).
3. Per-marker optical flow / nearest-centroid shear tracking and masked local
   pixel-intensity indentation `Z` (`encode_markers`, `to_stored_units`).
4. Stateful 0.5-second grayscale slip residual ring buffer and open-gripper
   thermal drift recalibration (`GelSightTactileAnalyzer`).
5. Side-by-side upright raw RGB + encoded heatmap/vector composite renderer
   (`render_tactile_composite`).

Optional ``cv2`` is imported lazily inside detection/tracking paths so importing
this module never loads ``cv2``, ``matplotlib``, or ``torch``. When ``cv2`` is
not installed, deterministic NumPy/Pillow fallbacks handle blurring, connected
components, and marker matching.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

__all__ = [
    "DEFAULT_TACTILE_CONTRACT",
    "GelSightTactileAnalyzer",
    "MarkerReference",
    "TactileContract",
    "TactileFrameAnalysis",
    "build_marker_reference",
    "check_marker_reference",
    "detect_markers",
    "encode_markers",
    "load_tactile_contract",
    "render_tactile_composite",
    "to_stored_units",
    "zero_point",
]


@dataclass(frozen=True)
class TactileContract:
    """Calibration and visualization constants for the GelSight Mini sensor."""

    grid_rows: int = 7
    grid_cols: int = 9
    marker_pitch_mm: float = 1.8
    corner_index: int = 0
    corner_box_xy: tuple[int, int] = (45, 40)
    bg_sigma: float = 12.0
    dark_delta: float = 18.0
    blob_area_min: int = 25
    blob_area_max: int = 500
    lattice_gap_px: float = 12.0
    lattice_min_count: int = 3
    lattice_tol_px: float = 10.0
    lk_win: int = 31
    lk_levels: int = 3
    snap_radius_px: float = 6.0
    cell_half_px: int = 16
    mask_dilate_px: int = 7
    baseline: float = 2.43
    z_bias: float = 2.32
    deadband: float = 1.5
    corner_deadband: float = 3.0
    drift_recalibrate_z: float = 3.0
    slip_lag_s: float = 0.5
    slip_threshold: float = 12.55
    rotate_cw_90: bool = True
    z_display_max: float = 35.0
    diff_display_max: float = 60.0
    arrow_gain: float = 3.0

    @property
    def num_points(self) -> int:
        return self.grid_rows * self.grid_cols


DEFAULT_TACTILE_CONTRACT = TactileContract()


def load_tactile_contract(path: str | Path | None = None) -> TactileContract:
    """Load a ``TactileContract`` from a ``tactile.json`` file if provided."""
    if path is None:
        return DEFAULT_TACTILE_CONTRACT
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    zeroing = raw.get("marker_zeroing", {}) if isinstance(raw, dict) else {}
    slip_cfg = raw.get("slip_onset", {}) if isinstance(raw, dict) else {}
    grid = raw.get("grid", [DEFAULT_TACTILE_CONTRACT.grid_rows, DEFAULT_TACTILE_CONTRACT.grid_cols])
    return TactileContract(
        grid_rows=int(grid[0]),
        grid_cols=int(grid[1]),
        marker_pitch_mm=float(raw.get("marker_pitch_mm", DEFAULT_TACTILE_CONTRACT.marker_pitch_mm)),
        corner_index=int(zeroing.get("corner_index", raw.get("corner_index", DEFAULT_TACTILE_CONTRACT.corner_index))),
        baseline=float(zeroing.get("baseline", raw.get("baseline", DEFAULT_TACTILE_CONTRACT.baseline))),
        z_bias=float(zeroing.get("z_bias", raw.get("z_bias", DEFAULT_TACTILE_CONTRACT.z_bias))),
        deadband=float(zeroing.get("deadband", raw.get("deadband", DEFAULT_TACTILE_CONTRACT.deadband))),
        corner_deadband=float(
            zeroing.get("corner_deadband", raw.get("corner_deadband", DEFAULT_TACTILE_CONTRACT.corner_deadband))
        ),
        drift_recalibrate_z=float(
            raw.get("drift_recalibrate_z", DEFAULT_TACTILE_CONTRACT.drift_recalibrate_z)
        ),
        slip_lag_s=float(slip_cfg.get("lag_s", raw.get("slip_lag_s", DEFAULT_TACTILE_CONTRACT.slip_lag_s))),
        slip_threshold=float(
            slip_cfg.get("threshold", raw.get("slip_threshold", DEFAULT_TACTILE_CONTRACT.slip_threshold))
        ),
        rotate_cw_90=bool(raw.get("rotate_cw_90", DEFAULT_TACTILE_CONTRACT.rotate_cw_90)),
    )


@dataclass(frozen=True)
class MarkerReference:
    """Reference frame and 7x9 marker lattice captured while unloaded."""

    ref_gray: np.ndarray
    ref_points: np.ndarray
    detected_mask: np.ndarray
    non_marker_mask: np.ndarray
    mm_per_px: float
    image_shape: tuple[int, int]


@dataclass(frozen=True)
class TactileFrameAnalysis:
    """Encoded tactile telemetry and rendered artifacts for one frame."""

    timestamp_s: float
    image_shape: tuple[int, int]
    mm_per_px: float
    ref_points: np.ndarray
    cur_points: np.ndarray
    dx_px: np.ndarray
    dy_px: np.ndarray
    dx_mm: np.ndarray
    dy_mm: np.ndarray
    shear_right_mm: np.ndarray
    shear_up_mm: np.ndarray
    z_raw: np.ndarray
    z_zeroed: np.ndarray
    tracked_mask: np.ndarray
    masked_diff: np.ndarray
    median_z_62: float
    max_z: float
    mean_shear_right_mm: float
    mean_shear_up_mm: float
    max_shear_mm: float
    active_markers: int
    slip_residual_05s: float
    slip_detected: bool
    during_action_peak_slip_05s: float
    recalibrated_this_frame: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar summary metrics for observations."""
        return {
            "median_z": round(float(self.median_z_62), 3),
            "max_z": round(float(self.max_z), 3),
            "mean_shear_right_mm": round(float(self.mean_shear_right_mm), 4),
            "mean_shear_up_mm": round(float(self.mean_shear_up_mm), 4),
            "max_shear_mm": round(float(self.max_shear_mm), 4),
            "active_markers": int(self.active_markers),
            "slip_residual_05s": round(float(self.slip_residual_05s), 3),
            "slip_detected": bool(self.slip_detected),
            "during_action_peak_slip_05s": round(float(self.during_action_peak_slip_05s), 3),
            "recalibrated": bool(self.recalibrated_this_frame),
        }


def _to_gray_u8(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB or grayscale array into contiguous uint8 (H, W)."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3].astype(np.float32, copy=False)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        return np.ascontiguousarray(np.clip(np.rint(gray), 0, 255), dtype=np.uint8)
    raise ValueError(f"Expected 2D gray or 3D RGB array, got shape {arr.shape}")


def _morph_open_3x3(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 binary morphological opening (erode then dilate)."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = (
        p[1:-1, 1:-1]
        & p[:-2, 1:-1]
        & p[2:, 1:-1]
        & p[1:-1, :-2]
        & p[1:-1, 2:]
        & p[:-2, :-2]
        & p[:-2, 2:]
        & p[2:, :-2]
        & p[2:, 2:]
    )
    pe = np.pad(eroded, 1, mode="constant", constant_values=False)
    return (
        pe[1:-1, 1:-1]
        | pe[:-2, 1:-1]
        | pe[2:, 1:-1]
        | pe[1:-1, :-2]
        | pe[1:-1, 2:]
        | pe[:-2, :-2]
        | pe[:-2, 2:]
        | pe[2:, :-2]
        | pe[2:, 2:]
    )


def _connected_component_centroids(
    mask: np.ndarray,
    area_min: int,
    area_max: int,
) -> np.ndarray:
    """Pure-NumPy 8-connected component centroids using row-run union-find."""
    h, w = mask.shape
    runs: list[tuple[int, int, int]] = []
    row_ranges: list[tuple[int, int]] = []
    for y in range(h):
        row = mask[y]
        start_idx = len(runs)
        if row.any():
            padded = np.empty(w + 2, dtype=np.uint8)
            padded[0] = 0
            padded[-1] = 0
            padded[1:-1] = row.astype(np.uint8)
            diff = np.diff(padded.view(np.int8))
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)
            for s, e in zip(starts.tolist(), ends.tolist()):
                runs.append((y, s, e))
        row_ranges.append((start_idx, len(runs)))

    n_runs = len(runs)
    if n_runs == 0:
        return np.empty((0, 2), dtype=np.float32)

    parent = list(range(n_runs))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for y in range(1, h):
        p_start, p_end = row_ranges[y - 1]
        c_start, c_end = row_ranges[y]
        if p_start == p_end or c_start == c_end:
            continue
        i, j = p_start, c_start
        while i < p_end and j < c_end:
            _, ps, pe = runs[i]
            _, cs, ce = runs[j]
            # Overlap with 1-pixel diagonal tolerance for 8-connectivity.
            if ps - 1 < ce and cs - 1 < pe:
                union(i, j)
            if pe <= ce:
                i += 1
            else:
                j += 1

    comp_area: dict[int, int] = {}
    comp_sum_x: dict[int, float] = {}
    comp_sum_y: dict[int, float] = {}
    for idx, (y, s, e) in enumerate(runs):
        root = find(idx)
        length = e - s
        comp_area[root] = comp_area.get(root, 0) + length
        comp_sum_x[root] = comp_sum_x.get(root, 0.0) + 0.5 * (s + e - 1) * length
        comp_sum_y[root] = comp_sum_y.get(root, 0.0) + y * length

    centroids: list[tuple[float, float]] = []
    for root, area in comp_area.items():
        if area_min <= area <= area_max:
            centroids.append((comp_sum_x[root] / area, comp_sum_y[root] / area))

    if not centroids:
        return np.empty((0, 2), dtype=np.float32)
    centroids.sort(key=lambda pt: (pt[1], pt[0]))
    return np.asarray(centroids, dtype=np.float32)


def detect_markers(
    frame: np.ndarray,
    contract: TactileContract = DEFAULT_TACTILE_CONTRACT,
) -> np.ndarray:
    """Detect dark optical marker centroids `(N, 2)` as `(x, y)` float32."""
    gray = _to_gray_u8(frame)
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        bg_img = Image.fromarray(gray, mode="L").filter(
            ImageFilter.GaussianBlur(radius=float(contract.bg_sigma))
        )
        bg = np.asarray(bg_img, dtype=np.float32)
        mask = (bg - gray.astype(np.float32)) > float(contract.dark_delta)
        opened = _morph_open_3x3(mask)
        return _connected_component_centroids(opened, contract.blob_area_min, contract.blob_area_max)

    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=float(contract.bg_sigma))
    dark = ((bg - gray.astype(np.float32)) > float(contract.dark_delta)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(opened)
    pts: list[tuple[float, float]] = []
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if contract.blob_area_min <= area <= contract.blob_area_max:
            pts.append((float(centroids[label_idx, 0]), float(centroids[label_idx, 1])))
    if not pts:
        return np.empty((0, 2), dtype=np.float32)
    pts.sort(key=lambda pt: (pt[1], pt[0]))
    return np.asarray(pts, dtype=np.float32)


def _cluster_1d(values: np.ndarray, gap: float, min_count: int) -> np.ndarray:
    """Cluster sorted 1D coordinates by gap and return cluster medians."""
    if values.size == 0:
        return np.empty((0,), dtype=np.float32)
    ordered = np.sort(values.astype(np.float32))
    clusters: list[list[float]] = [[float(ordered[0])]]
    for val in ordered[1:].tolist():
        if val - clusters[-1][-1] > gap:
            clusters.append([val])
        else:
            clusters[-1].append(val)
    centers = [float(np.median(c)) for c in clusters if len(c) >= min_count]
    return np.asarray(centers, dtype=np.float32)


def _build_non_marker_mask(
    shape: tuple[int, int],
    points: np.ndarray,
    dilate_px: int,
    corner_box_xy: tuple[int, int],
) -> np.ndarray:
    """Create boolean mask excluding marker disks and broken sensor corner."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    mask = np.ones((h, w), dtype=bool)
    r2 = float(dilate_px) ** 2
    for px, py in points:
        mask &= ((xx - float(px)) ** 2 + (yy - float(py)) ** 2) > r2
    cw, ch = corner_box_xy
    mask[: min(ch, h), : min(cw, w)] = False
    return mask


def build_marker_reference(
    frame: np.ndarray,
    contract: TactileContract = DEFAULT_TACTILE_CONTRACT,
) -> MarkerReference:
    """Detect the 7x9 GelSight marker lattice from a single raw reference frame."""
    gray = _to_gray_u8(frame)
    centroids = detect_markers(gray, contract)
    if len(centroids) < contract.grid_rows * contract.grid_cols // 2:
        raise ValueError(
            f"Too few markers detected for lattice ({len(centroids)} found, "
            f"need at least {contract.grid_rows * contract.grid_cols // 2})"
        )

    col_centers = _cluster_1d(centroids[:, 0], contract.lattice_gap_px, contract.lattice_min_count)
    row_centers = _cluster_1d(centroids[:, 1], contract.lattice_gap_px, contract.lattice_min_count)
    if len(row_centers) != contract.grid_rows or len(col_centers) != contract.grid_cols:
        raise ValueError(
            f"Expected {contract.grid_rows}x{contract.grid_cols} marker lattice, "
            f"got {len(row_centers)}x{len(col_centers)}"
        )

    diffs_x = np.diff(col_centers)
    diffs_y = np.diff(row_centers)
    pitch_px = float(np.median(np.concatenate([diffs_x, diffs_y])))
    if pitch_px <= 1.0:
        raise ValueError(f"Degenerate marker lattice spacing: {pitch_px:.2f} px")
    mm_per_px = float(contract.marker_pitch_mm) / pitch_px

    ref_points = np.zeros((contract.num_points, 2), dtype=np.float32)
    detected_mask = np.zeros((contract.num_points,), dtype=bool)
    tol2 = float(contract.lattice_tol_px) ** 2

    for r in range(contract.grid_rows):
        for c in range(contract.grid_cols):
            idx = r * contract.grid_cols + c
            gx, gy = float(col_centers[c]), float(row_centers[r])
            d2 = (centroids[:, 0] - gx) ** 2 + (centroids[:, 1] - gy) ** 2
            best = int(np.argmin(d2))
            if float(d2[best]) <= tol2:
                ref_points[idx] = centroids[best]
                detected_mask[idx] = True
            else:
                ref_points[idx] = (gx, gy)
                detected_mask[idx] = False

    non_marker_mask = _build_non_marker_mask(
        gray.shape,
        ref_points,
        contract.mask_dilate_px,
        contract.corner_box_xy,
    )
    return MarkerReference(
        ref_gray=gray,
        ref_points=ref_points,
        detected_mask=detected_mask,
        non_marker_mask=non_marker_mask,
        mm_per_px=mm_per_px,
        image_shape=(int(gray.shape[0]), int(gray.shape[1])),
    )


def zero_point(val: float, deadband: float) -> float:
    """Suppress small noise within [-deadband, +deadband] to zero."""
    return 0.0 if abs(val) <= deadband else float(val)


def to_stored_units(
    dx_px: np.ndarray,
    dy_px: np.ndarray,
    z_raw: np.ndarray,
    mm_per_px: float,
    contract: TactileContract = DEFAULT_TACTILE_CONTRACT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw pixel shifts and diff intensity into mm shear & zeroed Z.

    Returns ``(dx_mm, dy_mm, shear_right_mm, shear_up_mm, z_zeroed)``.
    With ``rotate_cw_90=True`` (the Dobot GelSight upright mounting):
    - upright image column ``+right`` corresponds to ``-dy``;
    - upright image row ``+down`` corresponds to ``+dx``, so ``+up`` is ``-dx``.
    """
    dx_mm = np.asarray(dx_px, dtype=np.float32) * float(mm_per_px)
    dy_mm = np.asarray(dy_px, dtype=np.float32) * float(mm_per_px)
    if contract.rotate_cw_90:
        shear_right_mm = -dy_mm
        shear_up_mm = -dx_mm
    else:
        shear_right_mm = dx_mm
        shear_up_mm = -dy_mm

    z_shifted = np.asarray(z_raw, dtype=np.float32) - float(contract.z_bias)
    z_zeroed = np.empty_like(z_shifted)
    for idx in range(z_shifted.shape[0]):
        db = contract.corner_deadband if idx == contract.corner_index else contract.deadband
        z_zeroed[idx] = zero_point(float(z_shifted[idx]), db)
    return dx_mm, dy_mm, shear_right_mm, shear_up_mm, z_zeroed


def _track_points(
    ref: MarkerReference,
    cur_gray: np.ndarray,
    contract: TactileContract,
) -> tuple[np.ndarray, np.ndarray]:
    """Track reference marker coordinates into ``cur_gray``."""
    centroids = detect_markers(cur_gray, contract)
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        cur_pts = ref.ref_points.copy()
        tracked = np.zeros((ref.ref_points.shape[0],), dtype=bool)
        if len(centroids) == 0:
            return cur_pts, tracked
        used: set[int] = set()
        tol2 = float(contract.lattice_tol_px) ** 2
        for idx, (rx, ry) in enumerate(ref.ref_points):
            d2 = (centroids[:, 0] - rx) ** 2 + (centroids[:, 1] - ry) ** 2
            order = np.argsort(d2)
            for cand in order.tolist():
                if cand in used:
                    continue
                if float(d2[cand]) <= tol2:
                    cur_pts[idx] = centroids[cand]
                    tracked[idx] = True
                    used.add(cand)
                break
        return cur_pts, tracked

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        ref.ref_gray,
        cur_gray,
        ref.ref_points.reshape(-1, 1, 2),
        None,
        winSize=(int(contract.lk_win), int(contract.lk_win)),
        maxLevel=int(contract.lk_levels),
    )
    cur_pts = next_pts.reshape(-1, 2).astype(np.float32)
    tracked = status.reshape(-1).astype(bool)

    if len(centroids) > 0:
        snap2 = float(contract.snap_radius_px) ** 2
        for idx in range(cur_pts.shape[0]):
            if not tracked[idx]:
                continue
            px, py = cur_pts[idx]
            d2 = (centroids[:, 0] - px) ** 2 + (centroids[:, 1] - py) ** 2
            best = int(np.argmin(d2))
            if float(d2[best]) <= snap2:
                cur_pts[idx] = centroids[best]
    cur_pts[~tracked] = ref.ref_points[~tracked]
    return cur_pts, tracked


def encode_markers(
    ref: MarkerReference,
    frame: np.ndarray,
    contract: TactileContract = DEFAULT_TACTILE_CONTRACT,
) -> dict[str, Any]:
    """Compute marker displacement vectors, per-cell indentation Z, and diff map."""
    cur_gray = _to_gray_u8(frame)
    if cur_gray.shape != ref.image_shape:
        raise ValueError(f"Frame shape {cur_gray.shape} does not match reference {ref.image_shape}")

    cur_pts, tracked = _track_points(ref, cur_gray, contract)
    dx_px = cur_pts[:, 0] - ref.ref_points[:, 0]
    dy_px = cur_pts[:, 1] - ref.ref_points[:, 1]
    dx_px[~tracked] = 0.0
    dy_px[~tracked] = 0.0

    abs_diff = np.abs(cur_gray.astype(np.float32) - ref.ref_gray.astype(np.float32))
    masked_diff = abs_diff * ref.non_marker_mask.astype(np.float32)

    h, w = cur_gray.shape
    half = int(contract.cell_half_px)
    z_raw = np.zeros((ref.ref_points.shape[0],), dtype=np.float32)
    for idx, (rx, ry) in enumerate(ref.ref_points):
        cx, cy = int(round(float(rx))), int(round(float(ry)))
        x0, x1 = max(0, cx - half), min(w, cx + half)
        y0, y1 = max(0, cy - half), min(h, cy + half)
        cell_mask = ref.non_marker_mask[y0:y1, x0:x1]
        if cell_mask.any():
            z_raw[idx] = float(abs_diff[y0:y1, x0:x1][cell_mask].mean())

    dx_mm, dy_mm, shear_right_mm, shear_up_mm, z_zeroed = to_stored_units(
        dx_px,
        dy_px,
        z_raw,
        ref.mm_per_px,
        contract,
    )
    return {
        "cur_gray": cur_gray,
        "cur_points": cur_pts,
        "tracked_mask": tracked,
        "dx_px": dx_px,
        "dy_px": dy_px,
        "dx_mm": dx_mm,
        "dy_mm": dy_mm,
        "shear_right_mm": shear_right_mm,
        "shear_up_mm": shear_up_mm,
        "z_raw": z_raw,
        "z_zeroed": z_zeroed,
        "masked_diff": masked_diff,
    }


def check_marker_reference(
    ref: MarkerReference,
    frame: np.ndarray,
    contract: TactileContract = DEFAULT_TACTILE_CONTRACT,
) -> dict[str, Any]:
    """Validate that a candidate reference frame is unloaded and cleanly tracked."""
    encoded = encode_markers(ref, frame, contract)
    z_zeroed = encoded["z_zeroed"]
    non_corner = np.arange(z_zeroed.shape[0]) != contract.corner_index
    median_z = float(np.median(z_zeroed[non_corner]))
    max_z = float(np.max(z_zeroed[non_corner]))
    tracked_count = int(encoded["tracked_mask"].sum())
    return {
        "healthy": tracked_count >= 50 and median_z <= contract.drift_recalibrate_z,
        "tracked_count": tracked_count,
        "median_z": median_z,
        "max_z": max_z,
    }


class GelSightTactileAnalyzer:
    """Stateful analyzer combining marker encoding, 0.5s slip detection, and drift zeroing."""

    def __init__(self, contract: TactileContract = DEFAULT_TACTILE_CONTRACT) -> None:
        self.contract = contract
        self.ref: MarkerReference | None = None
        self._gray_ring: deque[tuple[float, np.ndarray]] = deque(maxlen=96)
        self._action_active: bool = False
        self._action_peak_slip_05s: float = 0.0
        self.recalibration_count: int = 0
        self.last_analysis: TactileFrameAnalysis | None = None

    def reset(self) -> None:
        self.ref = None
        self._gray_ring.clear()
        self._action_active = False
        self._action_peak_slip_05s = 0.0
        self.recalibration_count = 0
        self.last_analysis = None

    def begin_action(self) -> None:
        """Start tracking peak 0.5-second slip across a gripper/arm action."""
        self._action_active = True
        self._action_peak_slip_05s = 0.0

    def end_action(self) -> float:
        """Finish an action window and return the peak 0.5-second slip observed."""
        self._action_active = False
        return float(self._action_peak_slip_05s)

    def _compute_slip_residual_05s(self, ts: float, cur_gray: np.ndarray) -> float:
        if len(self._gray_ring) < 2:
            return 0.0
        oldest_ts, _ = self._gray_ring[0]
        if (ts - oldest_ts) < 0.25 * self.contract.slip_lag_s:
            return 0.0
        target_ts = ts - self.contract.slip_lag_s
        # Exclude the just-appended latest sample when searching backwards.
        best_gray: np.ndarray | None = None
        best_err = float("inf")
        for sample_ts, sample_gray in list(self._gray_ring)[:-1]:
            if sample_gray.shape != cur_gray.shape:
                continue
            err = abs(sample_ts - target_ts)
            if err < best_err:
                best_err = err
                best_gray = sample_gray
        if best_gray is None:
            return 0.0
        return float(np.mean(np.abs(cur_gray.astype(np.float32) - best_gray.astype(np.float32))))

    def maybe_recalibrate_drift(
        self,
        frame: np.ndarray,
        gripper_opening: float | None,
        open_threshold: float = 0.85,
    ) -> bool:
        """Rebuild unloaded reference if gripper is clearly open and median Z drifted."""
        if self.ref is None or gripper_opening is None or gripper_opening < open_threshold:
            return False
        encoded = encode_markers(self.ref, frame, self.contract)
        z_zeroed = encoded["z_zeroed"]
        non_corner = np.arange(z_zeroed.shape[0]) != self.contract.corner_index
        median_z_62 = float(np.median(z_zeroed[non_corner]))
        if median_z_62 <= self.contract.drift_recalibrate_z:
            return False
        self.ref = build_marker_reference(frame, self.contract)
        self.recalibration_count += 1
        return True

    def analyze(
        self,
        frame: np.ndarray,
        timestamp_s: float | None = None,
        gripper_opening: float | None = None,
    ) -> TactileFrameAnalysis:
        """Analyze one RGB/gray GelSight frame and return full encoded metrics."""
        ts = float(time.monotonic() if timestamp_s is None else timestamp_s)
        cur_gray = _to_gray_u8(frame)

        if self.ref is None or self.ref.image_shape != cur_gray.shape:
            self.ref = build_marker_reference(cur_gray, self.contract)
            self._gray_ring.clear()
            recalibrated = False
        else:
            recalibrated = self.maybe_recalibrate_drift(cur_gray, gripper_opening=gripper_opening)

        self._gray_ring.append((ts, cur_gray))
        slip_05s = self._compute_slip_residual_05s(ts, cur_gray)
        slip_detected = slip_05s >= self.contract.slip_threshold
        if self._action_active:
            self._action_peak_slip_05s = max(self._action_peak_slip_05s, slip_05s)

        encoded = encode_markers(self.ref, cur_gray, self.contract)
        z_zeroed = encoded["z_zeroed"]
        non_corner = np.arange(z_zeroed.shape[0]) != self.contract.corner_index
        z_valid = z_zeroed[non_corner]
        sr_valid = encoded["shear_right_mm"][non_corner]
        su_valid = encoded["shear_up_mm"][non_corner]
        shear_mag = np.hypot(sr_valid, su_valid)

        active_mask = z_valid > 0.0
        active_markers = int(active_mask.sum())
        if active_markers > 0:
            mean_sr = float(sr_valid[active_mask].mean())
            mean_su = float(su_valid[active_mask].mean())
        else:
            mean_sr = float(sr_valid.mean())
            mean_su = float(su_valid.mean())

        analysis = TactileFrameAnalysis(
            timestamp_s=ts,
            image_shape=self.ref.image_shape,
            mm_per_px=self.ref.mm_per_px,
            ref_points=self.ref.ref_points,
            cur_points=encoded["cur_points"],
            dx_px=encoded["dx_px"],
            dy_px=encoded["dy_px"],
            dx_mm=encoded["dx_mm"],
            dy_mm=encoded["dy_mm"],
            shear_right_mm=encoded["shear_right_mm"],
            shear_up_mm=encoded["shear_up_mm"],
            z_raw=encoded["z_raw"],
            z_zeroed=z_zeroed,
            tracked_mask=encoded["tracked_mask"],
            masked_diff=encoded["masked_diff"],
            median_z_62=float(np.median(z_valid)),
            max_z=float(np.max(z_valid)),
            mean_shear_right_mm=mean_sr,
            mean_shear_up_mm=mean_su,
            max_shear_mm=float(np.max(shear_mag)) if shear_mag.size else 0.0,
            active_markers=active_markers,
            slip_residual_05s=slip_05s,
            slip_detected=slip_detected,
            during_action_peak_slip_05s=float(self._action_peak_slip_05s),
            recalibrated_this_frame=recalibrated,
        )
        self.last_analysis = analysis
        return analysis


def _heatmap_rgb(diff_map: np.ndarray, vmax: float) -> np.ndarray:
    """Map scalar pixel diff `[0, vmax]` to a readable dark-navy -> cyan -> yellow LUT."""
    norm = np.clip(diff_map / max(float(vmax), 1e-3), 0.0, 1.0)
    r = np.clip((norm - 0.35) / 0.65, 0.0, 1.0) * 255.0
    g = np.clip(norm / 0.8, 0.0, 1.0) * 220.0 + 18.0
    b = (1.0 - np.clip((norm - 0.45) / 0.55, 0.0, 1.0)) * (40.0 + 170.0 * np.clip(norm / 0.5, 0.0, 1.0))
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _z_color(z_val: float, zmax: float) -> tuple[int, int, int]:
    """Color marker vectors from green-cyan (light) to orange-red (deep press)."""
    t = min(max(float(z_val) / max(float(zmax), 1e-3), 0.0), 1.0)
    if t < 0.05:
        return (110, 190, 180)
    if t < 0.5:
        u = t / 0.5
        return (int(80 + 175 * u), int(235 - 20 * u), int(120 * (1.0 - u)))
    u = (t - 0.5) / 0.5
    return (255, int(215 - 165 * u), 30)


def _rotate_point_cw_90(x: float, y: float, raw_h: int) -> tuple[float, float]:
    """Map raw `(x, y)` in `(raw_h, raw_w)` to 90-deg CW rotated panel `(col', row')`."""
    return (float(raw_h - 1) - float(y), float(x))


def _rotate_vec_cw_90(dx: float, dy: float) -> tuple[float, float]:
    """Map raw `(dx, dy)` pixel displacement to 90-deg CW rotated panel."""
    return (-float(dy), float(dx))


def render_tactile_composite(
    rgb_frame: np.ndarray,
    analysis: TactileFrameAnalysis,
    contract: TactileContract = DEFAULT_TACTILE_CONTRACT,
) -> np.ndarray:
    """Render side-by-side upright Raw RGB | Heatmap+Vectors composite (`348x484x3`)."""
    raw_rgb = np.asarray(rgb_frame, dtype=np.uint8)
    if raw_rgb.ndim == 2:
        raw_rgb = np.repeat(raw_rgb[:, :, None], 3, axis=2)
    else:
        raw_rgb = raw_rgb[:, :, :3]

    raw_h, raw_w = raw_rgb.shape[:2]
    heat_rgb = _heatmap_rgb(analysis.masked_diff, contract.diff_display_max)

    if contract.rotate_cw_90:
        left_panel = np.ascontiguousarray(np.rot90(raw_rgb, k=-1))
        right_panel = np.ascontiguousarray(np.rot90(heat_rgb, k=-1))
    else:
        left_panel = np.ascontiguousarray(raw_rgb)
        right_panel = np.ascontiguousarray(heat_rgb)

    panel_h, panel_w = left_panel.shape[:2]
    header_h = 28
    sep_w = 4
    canvas = np.full((header_h + panel_h, panel_w * 2 + sep_w, 3), 24, dtype=np.uint8)
    canvas[header_h:, :panel_w] = left_panel
    canvas[header_h:, panel_w + sep_w :] = right_panel

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)

    x_off = panel_w + sep_w
    for idx in range(analysis.ref_points.shape[0]):
        rx, ry = float(analysis.ref_points[idx, 0]), float(analysis.ref_points[idx, 1])
        dx, dy = float(analysis.dx_px[idx]), float(analysis.dy_px[idx])
        if contract.rotate_cw_90:
            px, py = _rotate_point_cw_90(rx, ry, raw_h)
            vx, vy = _rotate_vec_cw_90(dx, dy)
        else:
            px, py = rx, ry
            vx, vy = dx, dy

        cx = x_off + px
        cy = header_h + py
        if idx == contract.corner_index:
            draw.line([(cx - 3, cy - 3), (cx + 3, cy + 3)], fill=(190, 80, 80), width=1)
            draw.line([(cx - 3, cy + 3), (cx + 3, cy - 3)], fill=(190, 80, 80), width=1)
            continue

        color = _z_color(float(analysis.z_zeroed[idx]), contract.z_display_max)
        draw.ellipse([(cx - 1.5, cy - 1.5), (cx + 1.5, cy + 1.5)], fill=color)
        ex = cx + vx * float(contract.arrow_gain)
        ey = cy + vy * float(contract.arrow_gain)
        if (ex - cx) ** 2 + (ey - cy) ** 2 >= 1.0:
            draw.line([(cx, cy), (ex, ey)], fill=color, width=2)

    slip_flag = " SLIP!" if analysis.slip_detected else ""
    header_text = (
        f"RAW | Zmax={analysis.max_z:.1f} med={analysis.median_z_62:.1f} "
        f"Shear(R={analysis.mean_shear_right_mm:+.2f},U={analysis.mean_shear_up_mm:+.2f})mm "
        f"Slip05={analysis.slip_residual_05s:.1f}{slip_flag}"
    )
    text_color = (255, 95, 85) if analysis.slip_detected else (230, 235, 240)
    draw.text((6, 7), header_text, fill=text_color)
    draw.text((panel_w - 64, header_h + 4), "UPRIGHT", fill=(200, 220, 255))
    draw.text((x_off + 6, header_h + 4), "DIFF+VEC", fill=(200, 220, 255))
    return np.asarray(img, dtype=np.uint8)
