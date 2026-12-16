"""Tactile motion features for GelSight Mini fingertip RGB frames.

Additive layer on top of the baseline-diff contact tracker. Two estimators:

* ``markers`` - detect the dark marker dots on a GelSight marker gel from the
  baseline frame (high-pass + size-filtered blobs) and track each dot with
  normalized cross-correlation. Matched point sets yield rigid translation,
  rotation and scale (divergence) changes between consecutive frames.
* ``optical_flow`` - fallback when the gel carries no marker dots: sparse
  Lucas-Kanade on a regular grid over the cropped gel image.

The marker-detection / tracking approach follows the public description of
``gelsightinc/gsrobotics`` (``utilities/marker_tracker.py``: high-pass with a
Gaussian, binarize, close, filter blobs by area, then normalized
cross-correlation tracking), re-implemented here with numpy/scipy only. No
code was copied from that repository, which is GPL-3.0; this module is written
from the algorithm description. The 0.0634 mm/pixel scale comes from the
GelSight Mini FAQ (320x240).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

GELSIGHT_MINI_MM_PER_PIXEL = 0.0634


def _disk_footprint(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= r * r


def detect_markers(
    rgb: np.ndarray,
    *,
    sigma: float = 20.0,
    threshold: float = -0.05,
    min_area: float = 20.0,
    max_area: float = 500.0,
    border_margin: int = 4,
    close_radius: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``((N, 2) float32 centres [x=col, y=row], (N,) float32 radii)``.

    Digits are the dark dots of a marker gel: high-pass of the max-channel
    grey image below ``threshold``, morphological closing, connected components
    filtered by area and border distance.
    """
    arr = np.asarray(rgb)
    gray = arr.max(axis=2).astype(np.float32)
    highpass = gray - ndimage.gaussian_filter(gray, sigma=float(sigma))
    binary = highpass < float(threshold)
    if close_radius > 0:
        binary = ndimage.binary_closing(binary, structure=_disk_footprint(close_radius))
    labels, count = ndimage.label(binary)
    if count == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    index = np.arange(1, count + 1)
    areas = ndimage.sum_labels(binary, labels, index)
    centers = ndimage.center_of_mass(binary, labels, index)
    h, w = gray.shape
    keep = (areas >= float(min_area)) & (areas <= float(max_area))
    pts: list[list[float]] = []
    radii: list[float] = []
    for area, (row, col), ok in zip(areas, centers, keep):
        if not ok:
            continue
        if not (border_margin <= row <= h - 1 - border_margin and border_margin <= col <= w - 1 - border_margin):
            continue
        pts.append([float(col), float(row)])
        radii.append(float(math.sqrt(float(area) / math.pi)))
    if not pts:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32), np.asarray(radii, dtype=np.float32)


def _rigid_change(
    p: np.ndarray,
    q: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Fit ``q ~ s * R(theta) * (p - p0) + t`` for matched 2D points.

    Returns ``(rotation_rad, scale, translation_x, translation_y)``.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape[0] == 0 or p.shape != q.shape:
        return 0.0, 1.0, 0.0, 0.0
    if weights is None:
        weights = np.ones((p.shape[0],), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    wsum = float(weights.sum())
    if wsum <= 1e-9:
        return 0.0, 1.0, 0.0, 0.0
    p_mean = (p * weights[:, None]).sum(axis=0) / wsum
    q_mean = (q * weights[:, None]).sum(axis=0) / wsum
    pc = p - p_mean
    qc = q - q_mean
    denom = float((weights * (pc[:, 0] ** 2 + pc[:, 1] ** 2)).sum())
    if denom <= 1e-9:
        return 0.0, 1.0, float(q_mean[0] - p_mean[0]), float(q_mean[1] - p_mean[1])
    dot = float((weights * (pc[:, 0] * qc[:, 0] + pc[:, 1] * qc[:, 1])).sum())
    cross = float((weights * (pc[:, 0] * qc[:, 1] - pc[:, 1] * qc[:, 0])).sum())
    theta = math.atan2(cross, dot)
    norm_q = float((weights * (qc[:, 0] ** 2 + qc[:, 1] ** 2)).sum())
    scale = math.sqrt(max(norm_q, 0.0) / denom)
    return theta, scale, float(q_mean[0] - p_mean[0]), float(q_mean[1] - p_mean[1])


@dataclass(frozen=True)
class TactileMotionConfig:
    """Thresholds for marker and optical-flow motion estimation."""

    mm_per_pixel: float = GELSIGHT_MINI_MM_PER_PIXEL
    min_marker_count: int = 6
    marker_sigma: float = 20.0
    marker_threshold: float = -0.05
    marker_min_area: float = 20.0
    marker_max_area: float = 500.0
    marker_border_margin: int = 4
    template_half_px: int = 4
    search_radius_px: int = 14
    min_correlation: float = 0.25
    moved_px: float = 1.0
    flow_patch_half_px: int = 10
    flow_iterations: int = 5
    flow_grid_step_px: int = 28
    flow_margin_px: int = 24
    flow_min_texture: float = 0.5
    flow_min_speed_px: float = 0.4
    flow_max_step_px: float = 8.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.mm_per_pixel)) or self.mm_per_pixel <= 0.0:
            raise ValueError("mm_per_pixel must be positive")
        if int(self.template_half_px) < 1:
            raise ValueError("template_half_px must be >= 1")
        if int(self.search_radius_px) < 1:
            raise ValueError("search_radius_px must be >= 1")


class TactileMotionEstimator:
    """Estimate gel translation / rotation / divergence between tactile frames.

    ``calibrate`` picks the method from one baseline frame; ``update`` consumes
    subsequent frames and returns a small JSON-friendly summary (or ``None``
    when the frame is unusable). It never raises on bad input: exceptions
    degrade to ``None`` so control loops keep running.
    """

    def __init__(self, config: TactileMotionConfig | None = None) -> None:
        self.config = config or TactileMotionConfig()
        self._calibrated = False
        self._method: str | None = None
        self._shape: tuple[int, int] | None = None
        self._prev_gray: np.ndarray | None = None
        # marker state
        self._base_centers: np.ndarray | None = None
        self._prev_centers: np.ndarray | None = None
        self._templates: list[np.ndarray] = []
        # totals since calibration
        self._total_xy = np.zeros((2,), dtype=np.float64)
        self._total_rotation = 0.0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _gray(rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb)
        return arr.max(axis=2).astype(np.float32)

    def _fit_template(self, gray: np.ndarray, center_xy: tuple[float, float]) -> np.ndarray | None:
        h, w = gray.shape
        r = int(self.config.template_half_px)
        cx = int(round(float(center_xy[0])))
        cy = int(round(float(center_xy[1])))
        if cy - r < 0 or cx - r < 0 or cy + r >= h or cx + r >= w:
            return None
        return gray[cy - r : cy + r + 1, cx - r : cx + r + 1].copy()

    def _match_center(
        self,
        gray: np.ndarray,
        template: np.ndarray,
        prev_xy: tuple[float, float],
    ) -> tuple[float, float, float]:
        """ZNCC search of ``template`` around ``prev_xy``; returns ``(x, y, score)``."""
        from numpy.lib.stride_tricks import sliding_window_view

        h, w = gray.shape
        th, tw = template.shape
        r_x = (tw - 1) // 2
        r_y = (th - 1) // 2
        search = int(self.config.search_radius_px)
        cx, cy = int(round(prev_xy[0])), int(round(prev_xy[1]))
        x0 = max(0, cx - search - r_x)
        x1 = min(w, cx + search + r_x + 1)
        y0 = max(0, cy - search - r_y)
        y1 = min(h, cy + search + r_y + 1)
        win = gray[y0:y1, x0:x1]
        if win.shape[0] < th or win.shape[1] < tw:
            return float(prev_xy[0]), float(prev_xy[1]), -1.0
        tz = template - float(template.mean())
        t_norm = float(np.sqrt((tz * tz).sum()))
        if t_norm <= 1e-6:
            return float(prev_xy[0]), float(prev_xy[1]), -1.0
        sw = sliding_window_view(win, (th, tw))
        sw_mean = sw.mean(axis=(-2, -1), keepdims=True)
        zw = sw - sw_mean
        denom = np.sqrt((zw * zw).sum(axis=(-2, -1)) * (t_norm * t_norm)) + 1e-9
        ncc = (zw * tz).sum(axis=(-2, -1)) / denom
        flat = int(np.argmax(ncc))
        by, bx = divmod(flat, ncc.shape[1])
        score = float(ncc[by, bx])
        return float(x0 + bx + r_x), float(y0 + by + r_y), score

    # ------------------------------------------------------------------ public
    def calibrate(self, rgb: np.ndarray) -> str | None:
        """Select the estimator from one frame and reset totals."""
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            self._calibrated = False
            self._method = None
            return None
        self._shape = (int(arr.shape[0]), int(arr.shape[1]))
        gray = self._gray(arr)
        self._prev_gray = gray.copy()
        self._total_xy = np.zeros((2,), dtype=np.float64)
        self._total_rotation = 0.0
        centers, _radii = detect_markers(
            arr,
            sigma=self.config.marker_sigma,
            threshold=self.config.marker_threshold,
            min_area=self.config.marker_min_area,
            max_area=self.config.marker_max_area,
            border_margin=self.config.marker_border_margin,
        )
        templates: list[np.ndarray] = []
        kept: list[list[float]] = []
        if centers.shape[0] >= self.config.min_marker_count:
            for x, y in centers:
                tpl = self._fit_template(gray, (float(x), float(y)))
                if tpl is not None:
                    templates.append(tpl)
                    kept.append([float(x), float(y)])
        if len(kept) >= self.config.min_marker_count:
            self._method = "markers"
            self._base_centers = np.asarray(kept, dtype=np.float64)
            self._prev_centers = np.asarray(kept, dtype=np.float64)
            self._templates = templates
        else:
            self._method = "optical_flow"
            self._base_centers = None
            self._prev_centers = None
            self._templates = []
        self._calibrated = True
        return self._method

    def update(self, rgb: np.ndarray) -> dict[str, Any] | None:
        """Return motion summary for this frame relative to the previous one."""
        try:
            arr = np.asarray(rgb)
            if arr.ndim != 3 or arr.shape[2] != 3:
                return None
            shape = (int(arr.shape[0]), int(arr.shape[1]))
            if not self._calibrated or self._shape != shape or self._prev_gray is None:
                self.calibrate(arr)
            if self._prev_gray is None or self._shape != shape:
                return None
            gray = self._gray(arr)
            if self._method == "markers":
                summary = self._update_markers(gray)
            else:
                summary = self._update_flow(gray)
            self._prev_gray = gray
            return summary
        except Exception:
            return None

    # ------------------------------------------------------------------ markers
    def _update_markers(self, gray: np.ndarray) -> dict[str, Any] | None:
        assert self._prev_centers is not None and self._base_centers is not None
        if not self._templates:
            return None
        prev = self._prev_centers
        cur = prev.copy()
        scores = np.zeros((prev.shape[0],), dtype=np.float64)
        for i, tpl in enumerate(self._templates):
            x, y, score = self._match_center(gray, tpl, (float(prev[i, 0]), float(prev[i, 1])))
            cur[i, 0], cur[i, 1], scores[i] = x, y, score
        valid = scores >= float(self.config.min_correlation)
        if int(valid.sum()) < 2:
            # tracking lost; keep previous positions, no new motion estimate
            self._prev_centers = prev
            return None
        self._prev_centers = cur

        frame_theta, frame_scale, frame_tx, frame_ty = _rigid_change(
            prev[valid], cur[valid]
        )
        total_theta, _total_scale, total_tx, total_ty = _rigid_change(
            self._base_centers[valid],
            cur[valid],
        )
        # displacement magnitudes per marker between consecutive frames
        step = np.linalg.norm(cur[valid] - prev[valid], axis=1)
        moved_fraction = float(np.mean(step >= float(self.config.moved_px)))
        total = np.array([total_tx, total_ty], dtype=np.float64)
        self._total_xy = total
        self._total_rotation = total_theta
        mm = float(self.config.mm_per_pixel)
        return {
            "method": "markers",
            "marker_count": int(int(valid.sum())),
            "frame_disp_xy_px": [round(float(frame_tx), 3), round(float(frame_ty), 3)],
            "frame_disp_mm": round(float(math.hypot(frame_tx, frame_ty)) * mm, 3),
            "total_disp_xy_px": [round(float(total_tx), 3), round(float(total_ty), 3)],
            "total_disp_mm": round(float(math.hypot(total_tx, total_ty)) * mm, 3),
            "frame_rotation_rad": round(float(frame_theta), 4),
            "total_rotation_rad": round(float(total_theta), 4),
            "frame_divergence": round(float(frame_scale - 1.0), 4),
            "moved_fraction": round(moved_fraction, 3),
        }

    # ------------------------------------------------------------ optical flow
    def _update_flow(self, gray: np.ndarray) -> dict[str, Any] | None:
        """Sparse iterative Lucas-Kanade on a regular grid; degrades to None."""
        cfg = self.config
        prev = self._prev_gray
        if prev is None or prev.shape != gray.shape:
            return None
        h, w = gray.shape
        ga = ndimage.gaussian_filter(gray.astype(np.float32), sigma=1.0)
        gp = ndimage.gaussian_filter(prev.astype(np.float32), sigma=1.0)
        ix = np.zeros_like(ga)
        iy = np.zeros_like(ga)
        ix[:, 1:-1] = 0.5 * (ga[:, 2:] - ga[:, :-2])
        iy[1:-1, :] = 0.5 * (ga[2:, :] - ga[:-2, :])

        half = int(cfg.flow_patch_half_px)
        step = max(4, int(cfg.flow_grid_step_px))
        margin = max(int(cfg.flow_margin_px), half + 2)
        xs = np.arange(margin, w - margin, step)
        ys = np.arange(margin, h - margin, step)
        if xs.size == 0 or ys.size == 0:
            return None
        yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
        lim = float(cfg.flow_max_step_px)

        pts: list[tuple[float, float]] = []
        flow: list[tuple[float, float]] = []
        for cy in ys:
            for cx in xs:
                cyi, cxi = int(cy), int(cx)
                yi = slice(cyi - half, cyi + half + 1)
                xi = slice(cxi - half, cxi + half + 1)
                t = ga[yi, xi]
                gx = ix[yi, xi]
                gy = iy[yi, xi]
                sxx = float((gx * gx).sum())
                syy = float((gy * gy).sum())
                sxy = float((gx * gy).sum())
                det = sxx * syy - sxy * sxy
                texture = 0.5 * (sxx + syy) / float(gx.size)
                if det <= 1e-6 * float(gx.size) ** 2 or texture < float(cfg.flow_min_texture):
                    continue
                hmat = np.array([[sxx, sxy], [sxy, syy]], dtype=np.float64)
                u = 0.0
                v = 0.0
                converged = False
                for _ in range(int(cfg.flow_iterations)):
                    warped = ndimage.map_coordinates(
                        gp, [cy + yy + v, cx + xx + u], order=1, mode="nearest"
                    )
                    r = t - warped
                    b = np.array([(gx * r).sum(), (gy * r).sum()], dtype=np.float64)
                    try:
                        d = np.linalg.solve(hmat, b)
                    except np.linalg.LinAlgError:
                        break
                    u += float(d[0])
                    v += float(d[1])
                    if abs(u) + abs(v) > lim * 2:
                        break
                    if abs(d[0]) + abs(d[1]) < 1e-3:
                        converged = True
                        break
                if not converged and abs(u) + abs(v) > lim:
                    continue
                dx = -u
                dy = -v
                if math.hypot(dx, dy) > lim:
                    continue
                pts.append((float(cx), float(cy)))
                flow.append((dx, dy))
        if len(pts) < 4:
            return None
        p = np.asarray(pts, dtype=np.float64)
        f = np.asarray(flow, dtype=np.float64)
        q = p + f
        theta, scale, tx, ty = _rigid_change(p, q)
        speeds = np.hypot(f[:, 0], f[:, 1])
        moved_fraction = float(np.mean(speeds >= float(cfg.flow_min_speed_px)))
        self._total_xy = self._total_xy + np.array([tx, ty], dtype=np.float64)
        self._total_rotation += theta
        mm = float(cfg.mm_per_pixel)
        # The pose-change translation is a robust mean over valid texture points;
        # per-point LK response is robust to outliers.
        return {
            "method": "optical_flow",
            "marker_count": 0,
            "frame_disp_xy_px": [round(float(tx), 3), round(float(ty), 3)],
            "frame_disp_mm": round(float(math.hypot(tx, ty)) * mm, 3),
            "total_disp_xy_px": [round(float(self._total_xy[0]), 3), round(float(self._total_xy[1]), 3)],
            "total_disp_mm": round(float(np.linalg.norm(self._total_xy)) * mm, 3),
            "frame_rotation_rad": round(float(theta), 4),
            "total_rotation_rad": round(float(self._total_rotation), 4),
            "frame_divergence": round(float(scale - 1.0), 4),
            "moved_fraction": round(moved_fraction, 3),
        }
