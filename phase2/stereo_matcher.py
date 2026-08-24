"""Match YOLO detections across a stereo camera pair."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .yolo_detector import Detection

# Distinct BGR colors for matched pairs (avoid green — used by plain YOLO mode).
MATCH_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 128, 0),
    (0, 200, 255),
    (255, 0, 255),
    (0, 165, 255),
    (203, 192, 255),
    (147, 20, 255),
    (0, 140, 255),
    (250, 206, 135),
)

UNMATCHED_COLOR = (0, 0, 255)  # red


@dataclass(frozen=True)
class StereoMatch:
    pair_id: int
    left_index: int
    right_index: int
    cost: float


@dataclass(frozen=True)
class StereoMatchResult:
    matches: tuple[StereoMatch, ...]
    unmatched_left: tuple[int, ...]
    unmatched_right: tuple[int, ...]
    left_count: int = 0
    right_count: int = 0
    debug_hint: str | None = None

    @property
    def matched_count(self) -> int:
        return len(self.matches)


def _center(det: Detection) -> tuple[float, float]:
    return (det.x1 + det.x2) / 2.0, (det.y1 + det.y2) / 2.0


def _height(det: Detection) -> float:
    return float(max(det.y2 - det.y1, 0))


def _vertical_overlap(det_a: Detection, det_b: Detection) -> float:
    overlap = max(0, min(det_a.y2, det_b.y2) - max(det_a.y1, det_b.y1))
    union = max(det_a.y2, det_b.y2) - min(det_a.y1, det_b.y1)
    if union <= 0:
        return 0.0
    return overlap / union


def _pair_cost(
    cam0_det: Detection,
    cam1_det: Detection,
    *,
    frame_height: int,
    frame_width: int,
    cam0_is_left: bool,
) -> float | None:
    """Lower is better. None means this pair is rejected."""
    vert_iou = _vertical_overlap(cam0_det, cam1_det)
    if vert_iou < 0.30:
        return None

    h0 = _height(cam0_det)
    h1 = _height(cam1_det)
    if h0 <= 0 or h1 <= 0:
        return None

    height_diff = abs(h0 - h1) / max(h0, h1)
    if height_diff > 0.90:
        return None

    cx0, cy0 = _center(cam0_det)
    cx1, cy1 = _center(cam1_det)
    y_diff = abs(cy0 - cy1) / frame_height

    # Vertical alignment + similar person height are the main cues.
    cost = (1.0 - vert_iou) + 0.6 * height_diff + 0.4 * y_diff

    # Soft horizontal-disparity preference (handles unknown camera order).
    if cam0_is_left:
        disparity_ok = cx0 >= cx1
    else:
        disparity_ok = cx1 >= cx0
    if not disparity_ok:
        cost += 0.25

    # Penalize pairs that are implausibly far apart horizontally.
    x_diff = abs(cx0 - cx1) / frame_width
    if x_diff > 0.75:
        return None

    return cost


def _match_greedy(
    cam0: list[Detection],
    cam1: list[Detection],
    *,
    frame_height: int,
    frame_width: int,
    cam0_is_left: bool,
    max_match_cost: float = 0.75,
) -> StereoMatchResult:
    candidates: list[tuple[float, int, int]] = []
    reject_reasons: list[tuple[float, str]] = []

    for cam0_index, cam0_det in enumerate(cam0):
        for cam1_index, cam1_det in enumerate(cam1):
            cost = _pair_cost(
                cam0_det,
                cam1_det,
                frame_height=frame_height,
                frame_width=frame_width,
                cam0_is_left=cam0_is_left,
            )
            if cost is None:
                cx0, cy0 = _center(cam0_det)
                cx1, cy1 = _center(cam1_det)
                vert = _vertical_overlap(cam0_det, cam1_det)
                reject_reasons.append(
                    (
                        vert,
                        f"vert={vert:.2f} cy0={cy0:.0f} cy1={cy1:.0f} cx0={cx0:.0f} cx1={cx1:.0f}",
                    )
                )
                continue
            if cost <= max_match_cost:
                candidates.append((cost, cam0_index, cam1_index))

    candidates.sort(key=lambda item: item[0])

    used_cam0: set[int] = set()
    used_cam1: set[int] = set()
    matches: list[StereoMatch] = []
    pair_id = 1
    for cost, cam0_index, cam1_index in candidates:
        if cam0_index in used_cam0 or cam1_index in used_cam1:
            continue
        matches.append(StereoMatch(pair_id, cam0_index, cam1_index, cost))
        used_cam0.add(cam0_index)
        used_cam1.add(cam1_index)
        pair_id += 1

    unmatched_left = tuple(i for i in range(len(cam0)) if i not in used_cam0)
    unmatched_right = tuple(i for i in range(len(cam1)) if i not in used_cam1)

    debug_hint = None
    if not matches and cam0 and cam1:
        if reject_reasons:
            reject_reasons.sort(key=lambda item: item[0], reverse=True)
            debug_hint = f"best reject: {reject_reasons[0][1]}"
        else:
            debug_hint = "detections overlap filters but cost too high"

    return StereoMatchResult(
        tuple(matches),
        unmatched_left,
        unmatched_right,
        left_count=len(cam0),
        right_count=len(cam1),
        debug_hint=debug_hint,
    )


def match_stereo(
    cam0: list[Detection],
    cam1: list[Detection],
    *,
    frame_height: int,
    frame_width: int,
    max_match_cost: float = 0.75,
) -> StereoMatchResult:
    """Pair detections from cam0 with cam1.

    Tries both horizontal orderings (cam0-left vs cam1-left) and keeps whichever
    yields more matches. Uses vertical overlap and box height — not strict epipolar
    geometry — so it tolerates imperfect camera alignment during bring-up.
    """
    if frame_height <= 0 or frame_width <= 0:
        return StereoMatchResult(
            (),
            tuple(range(len(cam0))),
            tuple(range(len(cam1))),
            left_count=len(cam0),
            right_count=len(cam1),
        )

    forward = _match_greedy(
        cam0,
        cam1,
        frame_height=frame_height,
        frame_width=frame_width,
        cam0_is_left=True,
        max_match_cost=max_match_cost,
    )
    reverse = _match_greedy(
        cam0,
        cam1,
        frame_height=frame_height,
        frame_width=frame_width,
        cam0_is_left=False,
        max_match_cost=max_match_cost,
    )

    if reverse.matched_count > forward.matched_count:
        return reverse
    if reverse.matched_count == forward.matched_count and reverse.matches and forward.matches:
        reverse_cost = sum(match.cost for match in reverse.matches)
        forward_cost = sum(match.cost for match in forward.matches)
        if reverse_cost < forward_cost:
            return reverse
    return forward


def normalized_stereo_xy(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float, float]:
    """Return (x0, y0, x1, y1) normalized to 0–1 for MLP input."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive")
    return (
        x0 / frame_width,
        y0 / frame_height,
        x1 / frame_width,
        y1 / frame_height,
    )


def normalized_stereo_centers(
    cam0_det: Detection,
    cam1_det: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float, float]:
    """Return stereo box-center coords normalized to 0–1 for MLP input."""
    cx0, cy0 = _center(cam0_det)
    cx1, cy1 = _center(cam1_det)
    return normalized_stereo_xy(
        cx0, cy0, cx1, cy1, frame_width=frame_width, frame_height=frame_height
    )


def stereo_tl_br_inputs(
    cam0_det: Detection,
    cam1_det: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Stereo MLP inputs for YOLO box top-left and bottom-right.

    Top-lefts from both cams → one MLP sample; bottom-rights → another.
    Prefer ``normalized_stereo_centers`` + ``stereo_edge_midpoint_inputs`` for
    live track box (center aim + local size probes).
    """
    tl = normalized_stereo_xy(
        float(cam0_det.x1),
        float(cam0_det.y1),
        float(cam1_det.x1),
        float(cam1_det.y1),
        frame_width=frame_width,
        frame_height=frame_height,
    )
    br = normalized_stereo_xy(
        float(cam0_det.x2),
        float(cam0_det.y2),
        float(cam1_det.x2),
        float(cam1_det.y2),
        frame_width=frame_width,
        frame_height=frame_height,
    )
    return tl, br


def stereo_edge_midpoint_inputs(
    cam0_det: Detection,
    cam1_det: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Stereo MLP inputs for right-edge and bottom-edge midpoints (legacy pair)."""
    left, right, top, bottom = stereo_box_edge_inputs(
        cam0_det,
        cam1_det,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    del left, top
    return right, bottom


def stereo_box_edge_inputs(
    cam0_det: Detection,
    cam1_det: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]:
    """Stereo MLP inputs for L/R/T/B edge midpoints of the YOLO stereo boxes.

    Maps the on-screen stereo match rectangle into galvo half-extents via the
    MLP (center stays the aim; edges are only for size).
    """
    cy0 = 0.5 * (float(cam0_det.y1) + float(cam0_det.y2))
    cy1 = 0.5 * (float(cam1_det.y1) + float(cam1_det.y2))
    cx0 = 0.5 * (float(cam0_det.x1) + float(cam0_det.x2))
    cx1 = 0.5 * (float(cam1_det.x1) + float(cam1_det.x2))
    left = normalized_stereo_xy(
        float(cam0_det.x1),
        cy0,
        float(cam1_det.x1),
        cy1,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    right = normalized_stereo_xy(
        float(cam0_det.x2),
        cy0,
        float(cam1_det.x2),
        cy1,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    top = normalized_stereo_xy(
        cx0,
        float(cam0_det.y1),
        cx1,
        float(cam1_det.y1),
        frame_width=frame_width,
        frame_height=frame_height,
    )
    bottom = normalized_stereo_xy(
        cx0,
        float(cam0_det.y2),
        cx1,
        float(cam1_det.y2),
        frame_width=frame_width,
        frame_height=frame_height,
    )
    return left, right, top, bottom


def galvo_center_from_diagonal(
    tl: tuple[float, float],
    br: tuple[float, float],
) -> tuple[float, float]:
    """Average of MLP TL and BR galvo outputs."""
    return (0.5 * (tl[0] + br[0]), 0.5 * (tl[1] + br[1]))


def galvo_rect_from_center(
    center: tuple[float, float],
    *,
    half_x: float,
    half_y: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Axis-aligned galvo box around a center aim: TL → TR → BR → BL."""
    gx, gy = center
    return (
        (gx - half_x, gy - half_y),
        (gx + half_x, gy - half_y),
        (gx + half_x, gy + half_y),
        (gx - half_x, gy + half_y),
    )


def galvo_rect_from_diagonal(
    tl: tuple[float, float],
    br: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Flat galvo square from diagonal MLP corners: TL → TR → BR → BL."""
    gx_tl, gy_tl = tl
    gx_br, gy_br = br
    return (
        (gx_tl, gy_tl),
        (gx_br, gy_tl),
        (gx_br, gy_br),
        (gx_tl, gy_br),
    )


def box_corner_pixels(det: Detection) -> tuple[tuple[float, float], ...]:
    """TL → TR → BR → BL pixel corners of a detection box."""
    return (
        (float(det.x1), float(det.y1)),
        (float(det.x2), float(det.y1)),
        (float(det.x2), float(det.y2)),
        (float(det.x1), float(det.y2)),
    )


def stereo_box_corner_inputs(
    cam0_det: Detection,
    cam1_det: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[float, float, float, float], ...]:
    """Deprecated path: four independent stereo corner pairs.

    Prefer ``normalized_stereo_centers`` + ``stereo_edge_midpoint_inputs``.
    """
    cam0_corners = box_corner_pixels(cam0_det)
    cam1_corners = box_corner_pixels(cam1_det)
    return tuple(
        normalized_stereo_xy(
            x0,
            y0,
            x1,
            y1,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        for (x0, y0), (x1, y1) in zip(cam0_corners, cam1_corners)
    )


def draw_stereo_frame(
    frame: np.ndarray,
    detections: list[Detection],
    result: StereoMatchResult,
    *,
    is_left: bool,
) -> np.ndarray:
    """Draw detections with pair IDs for matches and red boxes for unmatched."""
    out = frame.copy()
    unmatched = result.unmatched_left if is_left else result.unmatched_right

    for index in unmatched:
        _draw_box(out, detections[index], UNMATCHED_COLOR, label="?")

    for match in result.matches:
        color = MATCH_COLORS[(match.pair_id - 1) % len(MATCH_COLORS)]
        det_index = match.left_index if is_left else match.right_index
        det = detections[det_index]
        label = f"P{match.pair_id} {det.confidence:.2f}"
        _draw_box(out, det, color, label=label)
        cx, cy = _center(det)
        px, py = int(cx), int(cy)
        cv2.drawMarker(out, (px, py), color, cv2.MARKER_CROSS, 12, 2)
        # P1 live box: center MLP + right/bottom edge midpoints for size.
        if match.pair_id == 1:
            tip = "MLP ctr+size"
            tx, ty = px + 10, max(20, py - 10)
            cv2.putText(
                out, tip, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
            )
            cv2.putText(
                out, tip, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
            )
            mid_y = int(round(0.5 * (det.y1 + det.y2)))
            mid_x = int(round(0.5 * (det.x1 + det.x2)))
            cv2.drawMarker(
                out, (int(det.x2), mid_y), color, cv2.MARKER_TILTED_CROSS, 14, 2
            )
            cv2.drawMarker(
                out, (mid_x, int(det.y2)), color, cv2.MARKER_TILTED_CROSS, 14, 2
            )

    return out


def format_stereo_status(result: StereoMatchResult) -> str:
    if result.left_count == 0 and result.right_count == 0:
        return "Stereo — no detections"

    parts = [
        f"Stereo — {result.matched_count} matched",
        f"cam1: {result.left_count} det",
        f"cam2: {result.right_count} det",
    ]
    if result.matches:
        ids = ", ".join(f"P{m.pair_id}" for m in result.matches)
        parts[0] += f" ({ids})"
    if result.unmatched_left:
        parts.append(f"cam1: {len(result.unmatched_left)} unmatched")
    if result.unmatched_right:
        parts.append(f"cam2: {len(result.unmatched_right)} unmatched")
    if result.debug_hint and result.matched_count == 0:
        parts.append(result.debug_hint)
    return " | ".join(parts)


def _draw_box(
    frame: np.ndarray,
    det: Detection,
    color: tuple[int, int, int],
    *,
    label: str,
) -> None:
    cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
    cv2.putText(
        frame,
        label,
        (det.x1, max(det.y1 - 6, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )


if __name__ == "__main__":
    # Standard left-right ordering (cam0 cx > cam1 cx).
    cam0_dets = [
        Detection(100, 200, 180, 400, 0.9, "person"),
        Detection(500, 100, 580, 350, 0.8, "person"),
    ]
    cam1_dets = [
        Detection(60, 205, 140, 395, 0.88, "person"),
        Detection(420, 500, 500, 700, 0.7, "person"),
    ]
    result = match_stereo(cam0_dets, cam1_dets, frame_height=720, frame_width=1280)
    assert result.matched_count == 1
    assert result.matches[0].left_index == 0
    assert result.matches[0].right_index == 0
    print(format_stereo_status(result))

    # Reversed physical layout (cam0 is right camera — cx0 < cx1).
    reversed_cam0 = [Detection(60, 200, 140, 400, 0.9, "person")]
    reversed_cam1 = [Detection(100, 205, 180, 395, 0.88, "person")]
    reversed = match_stereo(reversed_cam0, reversed_cam1, frame_height=720, frame_width=1280)
    assert reversed.matched_count == 1, format_stereo_status(reversed)
    print(format_stereo_status(reversed))

    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_stereo_frame(dummy, cam0_dets, result, is_left=True)
    draw_stereo_frame(dummy, cam1_dets, result, is_left=False)

    centers = normalized_stereo_centers(
        cam0_dets[0], cam1_dets[0], frame_width=1280, frame_height=720
    )
    assert all(0.0 <= v <= 1.0 for v in centers)
    tl_in, br_in = stereo_tl_br_inputs(
        cam0_dets[0], cam1_dets[0], frame_width=1280, frame_height=720
    )
    assert all(0.0 <= v <= 1.0 for v in tl_in + br_in)
    right_in, bottom_in = stereo_edge_midpoint_inputs(
        cam0_dets[0], cam1_dets[0], frame_width=1280, frame_height=720
    )
    assert all(0.0 <= v <= 1.0 for v in right_in + bottom_in)
    left_in, right2, top_in, bottom2 = stereo_box_edge_inputs(
        cam0_dets[0], cam1_dets[0], frame_width=1280, frame_height=720
    )
    assert right2 == right_in and bottom2 == bottom_in
    assert abs(left_in[0] - 100 / 1280) < 1e-9
    assert abs(top_in[1] - 200 / 720) < 1e-9
    # Right edge mid: x2 both cams, y = center y.
    assert abs(right_in[0] - 180 / 1280) < 1e-9
    assert abs(right_in[1] - 300 / 720) < 1e-9
    # Fake galvo diagonal → flat rect + center average.
    tl_g, br_g = (-0.4, 0.3), (0.5, -0.2)
    rect = galvo_rect_from_diagonal(tl_g, br_g)
    assert rect == ((-0.4, 0.3), (0.5, 0.3), (0.5, -0.2), (-0.4, -0.2))
    cx, cy = galvo_center_from_diagonal(tl_g, br_g)
    assert abs(cx - 0.05) < 1e-9 and abs(cy - 0.05) < 1e-9
    center_rect = galvo_rect_from_center((0.0, 0.0), half_x=0.2, half_y=0.1)
    assert center_rect == ((-0.2, -0.1), (0.2, -0.1), (0.2, 0.1), (-0.2, 0.1))
    print("Stereo matcher self-test passed")
