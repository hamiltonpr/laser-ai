"""YOLOv8n TensorRT detection for stereo camera feeds."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

LOGGER = logging.getLogger(__name__)

DEFAULT_ENGINE = Path("/mnt/ssd/models/yolov8n.engine")
PERSON_CLASS_ID = 0  # COCO class index for "person"
STEREO_BATCH_SIZE = 2
_UNKNOWN_PROVENANCE_MSG = (
    "Engine provenance unknown — if you see TensorRT device warnings, "
    "re-export with: python phase2/export_yolo_engine.py"
)


def _engine_meta_path(engine_path: Path) -> Path:
    return Path(f"{engine_path}.meta.json")


def _check_engine_provenance(engine_path: Path) -> str | None:
    try:
        raw = json.loads(_engine_meta_path(engine_path).read_text(encoding="utf-8"))
    except Exception:
        return _UNKNOWN_PROVENANCE_MSG

    try:
        import torch

        current_device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        current_device = None

    try:
        import tensorrt

        current_trt = tensorrt.__version__
    except Exception:
        current_trt = None

    built_device = raw.get("device_name")
    built_trt = raw.get("tensorrt_version")
    mismatches: list[str] = []
    if built_device and current_device and built_device != current_device:
        mismatches.append(f"device (built for {built_device!r}, current {current_device!r})")
    if built_trt and current_trt and built_trt != current_trt:
        mismatches.append(f"TensorRT (built for {built_trt!r}, current {current_trt!r})")
    if mismatches:
        return (
            f"Engine was built for different {' and '.join(mismatches)} — "
            "re-export with: python phase2/export_yolo_engine.py"
        )
    return None


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str


class YoloDetector:
    """Shared TensorRT engine — batch stereo inference when engine supports it."""

    def __init__(self, engine_path: Path = DEFAULT_ENGINE, *, conf: float = 0.25) -> None:
        self._model = YOLO(str(engine_path), task="detect")
        self._conf = conf
        self._batch_ok = True
        self._batch_fallback_logged = False
        self.engine_warning: str | None = _check_engine_provenance(engine_path)
        self._lock = threading.Lock()

    @property
    def batch_ok(self) -> bool:
        """False after sticky fallback to sequential (batch=1) inference."""
        return self._batch_ok

    def detect(self, frame: np.ndarray) -> list[Detection]:
        with self._lock:
            result = self._model.predict(
                frame, conf=self._conf, classes=[PERSON_CLASS_ID], verbose=False
            )[0]
        return _parse_result(result)

    def detect_frames(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        """Run detection on each frame through the same loaded engine.

        When the TensorRT engine is compiled with batch=2, both camera frames are
        inferred in one GPU kernel. Falls back to sequential batch=1 inference if
        the loaded engine does not match the frame count.
        """
        if not frames:
            return []
        if len(frames) == 1:
            return [self.detect(frames[0])]

        if not self._batch_ok:
            return [self.detect(frame) for frame in frames]

        try:
            with self._lock:
                results = self._model.predict(
                    frames,
                    conf=self._conf,
                    classes=[PERSON_CLASS_ID],
                    verbose=False,
                )
            if len(results) != len(frames):
                raise RuntimeError(
                    f"expected {len(frames)} detection results, got {len(results)}"
                )
            return [_parse_result(result) for result in results]
        except Exception as exc:
            self._batch_ok = False
            if not self._batch_fallback_logged:
                LOGGER.warning(
                    "Batch YOLO inference failed (%s); falling back to sequential inference. "
                    "Re-export with `python phase2/export_yolo_engine.py` for batch=%d.",
                    exc,
                    STEREO_BATCH_SIZE,
                )
                self._batch_fallback_logged = True
            return [self.detect(frame) for frame in frames]


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        cv2.rectangle(out, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)
        label = f"{det.label} {det.confidence:.2f}"
        cv2.putText(
            out,
            label,
            (det.x1, max(det.y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return out


def _parse_result(result) -> list[Detection]:
    if result.boxes is None or len(result.boxes) == 0:
        return []

    names = result.names
    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    detections: list[Detection] = []
    for (x1, y1, x2, y2), conf, cls_id in zip(boxes, confs, classes):
        detections.append(
            Detection(
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
                confidence=float(conf),
                label=names.get(int(cls_id), str(int(cls_id))),
            )
        )
    return detections
