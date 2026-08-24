"""Laser dot detection for Phase 1 (green galvo) and red-pointer live aim."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class LaserDot:
    cx: float
    cy: float
    x1: int
    y1: int
    x2: int
    y2: int
    brightness: float
    area: float = 0.0


def _core_centroid(
    primary: np.ndarray,
    contour: np.ndarray,
    *,
    core_percentile: float = 70.0,
) -> tuple[float, float, float] | None:
    """Sub-pixel centroid of the brightest core inside a contour.

    Uses the top intensity percentile of the blob so bloom/halo does not pull
    the center — critical for small distant dots and high aiming accuracy.
    """
    x, y, w, h = cv2.boundingRect(contour)
    if w < 1 or h < 1:
        return None

    roi = primary[y : y + h, x : x + w]
    mask = np.zeros((h, w), dtype=np.uint8)
    shifted = contour.copy()
    shifted[:, 0, 0] -= x
    shifted[:, 0, 1] -= y
    cv2.drawContours(mask, [shifted], -1, 255, thickness=-1)

    vals = roi[mask > 0]
    if vals.size == 0:
        return None

    thresh = float(np.percentile(vals, core_percentile))
    core = (mask > 0) & (roi >= thresh)
    weights = roi.astype(np.float64) * core
    total = float(weights.sum())
    if total <= 0:
        moments = cv2.moments(mask)
        if moments["m00"] == 0:
            return None
        cx = x + moments["m10"] / moments["m00"]
        cy = y + moments["m01"] / moments["m00"]
        return cx, cy, float(cv2.contourArea(contour))

    ys, xs = np.indices((h, w))
    cx = x + float((xs * weights).sum() / total)
    cy = y + float((ys * weights).sum() / total)
    area = float(core.sum())
    return cx, cy, area


def _best_contour(
    contours: list[np.ndarray],
    *,
    primary: np.ndarray,
    excess: np.ndarray,
    local_contrast: np.ndarray,
    min_area: int,
    max_area: int,
    score_fn,
) -> LaserDot | None:
    best = None
    best_score = -1.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        roi_excess = excess[y : y + h, x : x + w]
        roi_contrast = local_contrast[y : y + h, x : x + w]
        compactness = 1.0 / (1.0 + area / 8.0)
        score = score_fn(roi_excess, roi_contrast) * (0.65 + 0.35 * compactness)
        if score <= best_score:
            continue
        centroid = _core_centroid(primary, contour)
        if centroid is None:
            continue
        cx, cy, core_area = centroid
        best_score = score
        best = LaserDot(
            cx=cx,
            cy=cy,
            x1=x,
            y1=y,
            x2=x + w,
            y2=y + h,
            brightness=score,
            area=core_area,
        )
    return best


def _contours_from_mask(mask: np.ndarray) -> list[np.ndarray]:
    if mask.max() == 0:
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _detect_channel_laser(
    frame: np.ndarray,
    *,
    primary_idx: Literal[1, 2],
    min_brightness: int = 180,
    min_color_delta: int = 40,
    min_local_contrast: int = 25,
    min_saturation_brightness: int = 248,
    blur_ksize: int = 31,
    min_area: int = 1,
    max_area: int = 400,
    reject_other_dominant: bool = False,
) -> LaserDot | None:
    """Find a bright laser blob on the given BGR primary channel (1=G, 2=R)."""
    channels = cv2.split(frame)
    primary = channels[primary_idx]
    others = [channels[i] for i in range(3) if i != primary_idx]
    p16 = primary.astype(np.int16)
    excess = p16 - np.maximum(others[0], others[1]).astype(np.int16)

    other_primary_idx = 1 if primary_idx == 2 else 2
    other = channels[other_primary_idx]
    o16 = other.astype(np.int16)
    other_rest = [channels[i] for i in range(3) if i != other_primary_idx]
    other_excess = o16 - np.maximum(other_rest[0], other_rest[1]).astype(np.int16)

    k = blur_ksize | 1
    blurred = cv2.GaussianBlur(primary, (k, k), 0).astype(np.int16)
    local_contrast = p16 - blurred

    color_ok = excess >= min_color_delta
    if reject_other_dominant:
        color_ok = color_ok & (excess > other_excess)

    color_mask = (
        color_ok & (primary >= min_brightness) & (local_contrast >= min_local_contrast)
    ).astype(np.uint8) * 255

    sat_ok = (primary >= min_saturation_brightness) & (
        local_contrast >= min_local_contrast
    )
    if reject_other_dominant:
        sat_ok = sat_ok & (primary >= other) & (excess >= other_excess)
    saturated_mask = sat_ok.astype(np.uint8) * 255

    candidates: list[LaserDot] = []

    color_dot = _best_contour(
        _contours_from_mask(color_mask),
        primary=primary,
        excess=excess,
        local_contrast=local_contrast,
        min_area=min_area,
        max_area=max_area,
        score_fn=lambda roi_excess, roi_contrast: float(roi_excess.max())
        + 0.5 * float(roi_contrast.max()),
    )
    if color_dot is not None:
        candidates.append(color_dot)

    saturated_dot = _best_contour(
        _contours_from_mask(saturated_mask),
        primary=primary,
        excess=excess,
        local_contrast=local_contrast,
        min_area=min_area,
        max_area=max_area,
        score_fn=lambda roi_excess, roi_contrast: float(roi_contrast.max())
        + 0.25 * float(max(0, int(roi_excess.max()))),
    )
    if saturated_dot is not None:
        candidates.append(saturated_dot)

    if not candidates:
        return None
    return max(candidates, key=lambda dot: dot.brightness)


def detect_laser(
    frame: np.ndarray,
    *,
    min_brightness: int = 180,
    min_green_delta: int = 40,
    min_local_contrast: int = 25,
    min_saturation_brightness: int = 248,
    blur_ksize: int = 31,
    min_area: int = 1,
    max_area: int = 400,
) -> LaserDot | None:
    """Find a 520 nm laser dot on an IMX219 frame."""
    return _detect_channel_laser(
        frame,
        primary_idx=1,
        min_brightness=min_brightness,
        min_color_delta=min_green_delta,
        min_local_contrast=min_local_contrast,
        min_saturation_brightness=min_saturation_brightness,
        blur_ksize=blur_ksize,
        min_area=min_area,
        max_area=max_area,
        reject_other_dominant=False,
    )


@dataclass(frozen=True)
class RedLaserProbe:
    """Result + reject reason for red-pointer detect (for live debug)."""

    dot: LaserDot | None
    reason: str
    peak_score: float
    min_score: float
    peak_red_excess: int
    min_red_excess: int
    peak_contrast: int
    max_red_excess: int
    peak_bgr: tuple[int, int, int]
    peak_xy: tuple[int, int] | None  # full-frame pixels of score peak (pre-refine)

    def summary(self) -> str:
        xy = (
            f"@({self.peak_xy[0]},{self.peak_xy[1]})"
            if self.peak_xy is not None
            else "@(-,-)"
        )
        b, g, r = self.peak_bgr
        return (
            f"{self.reason} score={self.peak_score:.0f}/{self.min_score:.0f} "
            f"rex={self.peak_red_excess}/{self.min_red_excess} "
            f"maxrex={self.max_red_excess} contrast={self.peak_contrast} "
            f"BGR=({b},{g},{r}) {xy}"
        )


def probe_red_laser(
    frame: np.ndarray,
    *,
    min_score: float = 260.0,
    min_red_excess: int = 18,
    min_contrast: int = 45,
    blur_ksize: int = 21,
    refine_radius: int = 8,
    max_side: int | None = 640,
    halo_radius: int = 12,
) -> RedLaserProbe:
    """Probe for a handheld red pointer; always returns diagnostics.

    Two accept paths (both reject green-dominant / pure-white blooms):
    1. Color peak: red excess ≥ min_red_excess and score ≥ min_score.
    2. Saturated core: bright R-dominant hot spot whose nearby halo still has
       enough red excess (IMX219 often washes the core to near-white).
    """
    scale = 1.0
    search = frame
    if max_side is not None:
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest > max_side:
            scale = max_side / float(longest)
            search = cv2.resize(
                frame,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

    b, g, r = cv2.split(search)
    r16 = r.astype(np.int16)
    g16 = g.astype(np.int16)
    b16 = b.astype(np.int16)
    red_ex = r16 - np.maximum(g16, b16)
    green_ex = g16 - np.maximum(r16, b16)
    max_red_excess = int(red_ex.max())

    k = max(3, int(blur_ksize) | 1)
    if scale != 1.0:
        k = max(3, int(round(blur_ksize * scale)) | 1)
    contrast = r16 - cv2.GaussianBlur(r, (k, k), 0).astype(np.int16)

    base = r.astype(np.float32)
    base += 2.5 * np.maximum(red_ex, 0).astype(np.float32)
    base += 1.0 * np.maximum(contrast, 0).astype(np.float32)
    # Green galvo / green-led: suppress.
    base[green_ex > red_ex] = 0.0
    base[g16 > r16] = 0.0

    color = base.copy()
    color[red_ex < min_red_excess] = 0.0
    color[contrast < min_contrast] = 0.0
    color[r < 180] = 0.0  # lasers are bright; reject dull reddish clutter

    inv = 1.0 / scale
    h, w = r.shape

    def _probe_at(
        cy_i: int,
        cx_i: int,
        peak: float,
        *,
        reason_hit: str,
        reason_low: str,
    ) -> RedLaserProbe:
        peak_rex = int(red_ex[cy_i, cx_i])
        peak_contrast = int(contrast[cy_i, cx_i])
        peak_bgr = (int(b[cy_i, cx_i]), int(g[cy_i, cx_i]), int(r[cy_i, cx_i]))
        peak_xy = (int(round(cx_i * inv)), int(round(cy_i * inv)))
        if peak < min_score:
            return RedLaserProbe(
                dot=None,
                reason=reason_low,
                peak_score=peak,
                min_score=float(min_score),
                peak_red_excess=peak_rex,
                min_red_excess=int(min_red_excess),
                peak_contrast=peak_contrast,
                max_red_excess=max_red_excess,
                peak_bgr=peak_bgr,
                peak_xy=peak_xy,
            )

        rad = max(2, int(round(refine_radius * scale)) if scale != 1.0 else refine_radius)
        x1 = max(0, cx_i - rad)
        y1 = max(0, cy_i - rad)
        x2 = min(w, cx_i + rad + 1)
        y2 = min(h, cy_i + rad + 1)
        roi_score = base[y1:y2, x1:x2]
        roi_r = r[y1:y2, x1:x2].astype(np.float64)
        keep = roi_score >= (0.45 * peak)
        weights = roi_r * keep
        total = float(weights.sum())
        if total <= 0:
            cx = float(cx_i)
            cy = float(cy_i)
            area = 1.0
        else:
            ys, xs = np.indices(roi_score.shape)
            cx = x1 + float((xs * weights).sum() / total)
            cy = y1 + float((ys * weights).sum() / total)
            area = float(keep.sum())

        half = max(3, int(round(np.sqrt(max(area, 1.0)))))
        dot = LaserDot(
            cx=cx,
            cy=cy,
            x1=max(0, int(round(cx)) - half),
            y1=max(0, int(round(cy)) - half),
            x2=min(w - 1, int(round(cx)) + half),
            y2=min(h - 1, int(round(cy)) + half),
            brightness=peak,
            area=area,
        )
        if scale != 1.0:
            dot = LaserDot(
                cx=dot.cx * inv,
                cy=dot.cy * inv,
                x1=int(round(dot.x1 * inv)),
                y1=int(round(dot.y1 * inv)),
                x2=int(round(dot.x2 * inv)),
                y2=int(round(dot.y2 * inv)),
                brightness=dot.brightness,
                area=dot.area * inv * inv,
            )
        return RedLaserProbe(
            dot=dot,
            reason=reason_hit,
            peak_score=peak,
            min_score=float(min_score),
            peak_red_excess=peak_rex,
            min_red_excess=int(min_red_excess),
            peak_contrast=peak_contrast,
            max_red_excess=max_red_excess,
            peak_bgr=peak_bgr,
            peak_xy=peak_xy,
        )

    color_peak = float(color.max())
    if color_peak > 0.0:
        cy_i, cx_i = np.unravel_index(int(np.argmax(color)), color.shape)
        return _probe_at(
            int(cy_i),
            int(cx_i),
            color_peak,
            reason_hit="hit",
            reason_low="low_score",
        )

    # Saturated-core fallback: bright R-dominant hot spot with a red halo.
    sat = r.astype(np.float32) + 1.5 * np.maximum(contrast, 0).astype(np.float32)
    sat[g16 > r16] = 0.0
    sat[b16 > r16] = 0.0
    sat[green_ex > red_ex] = 0.0
    sat[contrast < max(min_contrast, 50)] = 0.0
    sat[r < 200] = 0.0
    sat_peak = float(sat.max())
    if sat_peak <= 0.0:
        return RedLaserProbe(
            dot=None,
            reason="no_red_pixels",
            peak_score=0.0,
            min_score=float(min_score),
            peak_red_excess=0,
            min_red_excess=int(min_red_excess),
            peak_contrast=0,
            max_red_excess=max_red_excess,
            peak_bgr=(0, 0, 0),
            peak_xy=None,
        )

    cy_i, cx_i = np.unravel_index(int(np.argmax(sat)), sat.shape)
    cy_i = int(cy_i)
    cx_i = int(cx_i)
    hr = max(2, int(round(halo_radius * scale)) if scale != 1.0 else halo_radius)
    hx1 = max(0, cx_i - hr)
    hy1 = max(0, cy_i - hr)
    hx2 = min(w, cx_i + hr + 1)
    hy2 = min(h, cy_i + hr + 1)
    halo_rex = int(red_ex[hy1:hy2, hx1:hx2].max())
    peak_rex = int(red_ex[cy_i, cx_i])
    peak_contrast = int(contrast[cy_i, cx_i])
    peak_bgr = (int(b[cy_i, cx_i]), int(g[cy_i, cx_i]), int(r[cy_i, cx_i]))
    peak_xy = (int(round(cx_i * inv)), int(round(cy_i * inv)))
    # Score for sat path: core brightness + halo redness.
    sat_score = float(r[cy_i, cx_i]) + 2.5 * float(max(halo_rex, 0)) + float(
        max(peak_contrast, 0)
    )
    if halo_rex < min_red_excess:
        return RedLaserProbe(
            dot=None,
            reason="sat_no_halo",
            peak_score=sat_score,
            min_score=float(min_score),
            peak_red_excess=peak_rex,
            min_red_excess=int(min_red_excess),
            peak_contrast=peak_contrast,
            max_red_excess=max_red_excess,
            peak_bgr=peak_bgr,
            peak_xy=peak_xy,
        )
    return _probe_at(
        cy_i,
        cx_i,
        sat_score,
        reason_hit="hit_sat",
        reason_low="sat_low_score",
    )


def detect_red_laser(
    frame: np.ndarray,
    *,
    min_score: float = 260.0,
    min_red_excess: int = 18,
    blur_ksize: int = 21,
    refine_radius: int = 8,
    max_side: int | None = 640,
) -> LaserDot | None:
    """Find a handheld red pointer via peak red-score (ignores green galvo)."""
    return probe_red_laser(
        frame,
        min_score=min_score,
        min_red_excess=min_red_excess,
        blur_ksize=blur_ksize,
        refine_radius=refine_radius,
        max_side=max_side,
    ).dot


def draw_laser_dot(
    frame: np.ndarray,
    dot: LaserDot,
    *,
    box_size: int = 40,
    label: str = "laser",
    color: tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    out = frame.copy()
    half = box_size // 2
    cx_i = int(round(dot.cx))
    cy_i = int(round(dot.cy))
    x1 = max(cx_i - half, 0)
    y1 = max(cy_i - half, 0)
    x2 = min(cx_i + half, frame.shape[1] - 1)
    y2 = min(cy_i + half, frame.shape[0] - 1)

    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    cv2.drawMarker(out, (cx_i, cy_i), color, cv2.MARKER_CROSS, 12, 2)
    cv2.putText(
        out,
        f"{label} {dot.brightness:.0f}",
        (x1, max(y1 - 6, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )
    return out
