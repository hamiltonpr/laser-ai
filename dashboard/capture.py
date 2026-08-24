"""Save annotated camera frames and metadata for laser-detection debugging."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from phase1.laser_detector import LaserDot, detect_laser, draw_laser_dot

CAPTURE_ROOT = Path("/mnt/ssd/data/captures")


@dataclass
class ManualMark:
    x: int
    y: int


@dataclass
class CameraCapture:
    sensor_id: int
    width: int
    height: int
    detection: dict | None
    manual_mark: dict | None
    image: str
    raw_image: str


@dataclass
class CaptureBundle:
    timestamp: str
    distance_cm: float | None
    notes: str
    detection_mode: str
    cameras: list[CameraCapture]

    def to_json(self) -> str:
        return json.dumps(
            {
                "timestamp": self.timestamp,
                "distance_cm": self.distance_cm,
                "notes": self.notes,
                "detection_mode": self.detection_mode,
                "cameras": [asdict(cam) for cam in self.cameras],
            },
            indent=2,
        )


def _dot_to_dict(dot: LaserDot | None) -> dict | None:
    if dot is None:
        return None
    return {
        "cx": dot.cx,
        "cy": dot.cy,
        "x1": dot.x1,
        "y1": dot.y1,
        "x2": dot.x2,
        "y2": dot.y2,
        "brightness": dot.brightness,
    }


def draw_manual_mark(frame: np.ndarray, mark: ManualMark) -> np.ndarray:
    out = frame.copy()
    cv2.drawMarker(out, (mark.x, mark.y), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.circle(out, (mark.x, mark.y), 20, (0, 0, 255), 1)
    cv2.putText(
        out,
        "manual mark",
        (mark.x + 12, mark.y - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def save_capture(
    *,
    frames: list[tuple[int, np.ndarray]],
    distance_cm: float | None,
    notes: str,
    detection_mode: str,
    manual_marks: dict[int, ManualMark | None],
) -> Path:
    """Write one capture bundle under CAPTURE_ROOT and return its directory."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    distance_tag = f"{int(distance_cm)}cm" if distance_cm is not None else "unknown"
    out_dir = CAPTURE_ROOT / f"{timestamp}_{distance_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    camera_records: list[CameraCapture] = []
    for sensor_id, frame in frames:
        dot = detect_laser(frame) if detection_mode == "laser" else None
        annotated = frame.copy()
        if dot is not None:
            annotated = draw_laser_dot(annotated, dot)
        mark = manual_marks.get(sensor_id)
        if mark is not None:
            annotated = draw_manual_mark(annotated, mark)

        image_name = f"cam{sensor_id}.png"
        raw_image_name = f"cam{sensor_id}_raw.png"
        cv2.imwrite(str(out_dir / raw_image_name), frame)
        cv2.imwrite(str(out_dir / image_name), annotated)

        camera_records.append(
            CameraCapture(
                sensor_id=sensor_id,
                width=frame.shape[1],
                height=frame.shape[0],
                detection=_dot_to_dict(dot),
                manual_mark={"x": mark.x, "y": mark.y} if mark is not None else None,
                image=image_name,
                raw_image=raw_image_name,
            )
        )

    bundle = CaptureBundle(
        timestamp=timestamp,
        distance_cm=distance_cm,
        notes=notes,
        detection_mode=detection_mode,
        cameras=camera_records,
    )
    (out_dir / "metadata.json").write_text(bundle.to_json() + "\n", encoding="utf-8")
    return out_dir
