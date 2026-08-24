"""Phase 1 galvo grid sweep — move, capture, detect, log."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Callable

import cv2
import numpy as np

from phase1.galvo import GalvoDriver
from phase1.laser_detector import detect_laser
from phase1.log import SweepLogger, TrainingSample, new_session_dir


@dataclass(frozen=True)
class SweepConfig:
    """Grid sweep parameters. Galvo coordinates are normalized to [-1, 1]."""

    x_min: float = -1.0
    x_max: float = 1.0
    y_min: float = -1.0
    y_max: float = 1.0
    steps_x: int = 25
    steps_y: int = 25
    settle_ms: int = 50
    capture_delay_ms: int = 100
    save_images: bool = False

    def total_points(self) -> int:
        return self.steps_x * self.steps_y

    def grid_positions(self) -> list[tuple[int, float, float]]:
        """Return (index, gx, gy) for every grid point in row-major order."""
        if self.steps_x < 1 or self.steps_y < 1:
            raise ValueError("steps_x and steps_y must be >= 1")

        xs = np.linspace(self.x_min, self.x_max, self.steps_x)
        ys = np.linspace(self.y_min, self.y_max, self.steps_y)
        points: list[tuple[int, float, float]] = []
        index = 0
        for gy in ys:
            for gx in xs:
                points.append((index, float(gx), float(gy)))
                index += 1
        return points


@dataclass(frozen=True)
class SweepProgress:
    index: int
    total: int
    gx: float
    gy: float
    detected_cam0: bool
    detected_cam1: bool
    session_dir: str


FrameReader = Callable[[], list[tuple[int, np.ndarray]]]
ProgressCallback = Callable[[SweepProgress], None]


def _normalize(cx: float, cy: float, width: int, height: int) -> tuple[float, float]:
    return float(cx) / max(width - 1, 1), float(cy) / max(height - 1, 1)


def _save_point_images(
    out_dir: Path,
    *,
    index: int,
    gx: float,
    gy: float,
    frames: list[tuple[int, np.ndarray]],
    detections: dict[int, object | None],
) -> None:
    point_dir = out_dir / f"point_{index:04d}_gx{gx:+.3f}_gy{gy:+.3f}"
    point_dir.mkdir(parents=True, exist_ok=True)
    for sensor_id, frame in frames:
        cv2.imwrite(str(point_dir / f"cam{sensor_id}_raw.png"), frame)
        dot = detections.get(sensor_id)
        if dot is not None:
            from phase1.laser_detector import draw_laser_dot

            annotated = draw_laser_dot(frame, dot)
            cv2.imwrite(str(point_dir / f"cam{sensor_id}.png"), annotated)


class SweepRunner:
    """Execute one full grid sweep."""

    def __init__(
        self,
        config: SweepConfig,
        galvo: GalvoDriver,
        read_frames: FrameReader,
        *,
        session_tag: str = "",
        galvo_mode: str = "mock",
        on_progress: ProgressCallback | None = None,
        stop_event: Event | None = None,
    ) -> None:
        self.config = config
        self.galvo = galvo
        self.read_frames = read_frames
        self.session_tag = session_tag
        self.galvo_mode = galvo_mode
        self.on_progress = on_progress
        self.stop_event = stop_event or Event()

    def run(self) -> dict:
        session_dir = new_session_dir(tag=self.session_tag or "sweep")
        logger = SweepLogger(
            session_dir,
            galvo_mode=self.galvo_mode,
            config=asdict(self.config),
        )
        images_dir = session_dir / "captures"
        if self.config.save_images:
            images_dir.mkdir(parents=True, exist_ok=True)

        total = self.config.total_points()
        for index, gx, gy in self.config.grid_positions():
            if self.stop_event.is_set():
                break

            slew = getattr(self.galvo, "slew_to", None)
            if callable(slew):
                slew(gx, gy, stop_event=self.stop_event)
            else:
                self.galvo.set_position(gx, gy)
            if self.stop_event.is_set():
                break
            time.sleep(self.config.settle_ms / 1000.0)

            frames = self.read_frames()
            if self.config.capture_delay_ms > 0:
                time.sleep(self.config.capture_delay_ms / 1000.0)
                frames = self.read_frames()

            detections: dict[int, object | None] = {}
            normalized: dict[int, tuple[float, float] | None] = {}
            for sensor_id, frame in frames:
                dot = detect_laser(frame)
                detections[sensor_id] = dot
                if dot is None:
                    normalized[sensor_id] = None
                else:
                    h, w = frame.shape[:2]
                    normalized[sensor_id] = _normalize(dot.cx, dot.cy, w, h)

            cam0 = normalized.get(0)
            cam1 = normalized.get(1)
            sample = TrainingSample(
                index=index,
                gx=gx,
                gy=gy,
                x1=cam0[0] if cam0 else None,
                y1=cam0[1] if cam0 else None,
                x2=cam1[0] if cam1 else None,
                y2=cam1[1] if cam1 else None,
                detected_cam0=detections.get(0) is not None,
                detected_cam1=detections.get(1) is not None,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
            )
            logger.append(sample)

            if self.config.save_images and frames:
                _save_point_images(
                    images_dir,
                    index=index,
                    gx=gx,
                    gy=gy,
                    frames=frames,
                    detections=detections,
                )

            if self.on_progress is not None:
                self.on_progress(
                    SweepProgress(
                        index=index + 1,
                        total=total,
                        gx=gx,
                        gy=gy,
                        detected_cam0=sample.detected_cam0,
                        detected_cam1=sample.detected_cam1,
                        session_dir=str(session_dir),
                    )
                )

        summary = logger.finalize()
        summary["stopped_early"] = self.stop_event.is_set()
        summary["session_dir"] = str(session_dir)
        return summary


def quick_test_config() -> SweepConfig:
    """Small grid for dashboard dry-run testing.

    Biased toward +gx after live bring-up: gx=-0.5 was outside both camera
    FOVs while gx in [0, 0.5] and gy in [-0.5, 0.5] stayed visible.
    """
    return SweepConfig(
        x_min=0.0,
        x_max=0.5,
        y_min=-0.5,
        y_max=0.5,
        steps_x=3,
        steps_y=3,
        settle_ms=30,
        capture_delay_ms=50,
        save_images=False,
    )
