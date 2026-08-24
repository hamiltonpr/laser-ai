"""Phase 1 sweep session logging — CSV samples + session manifest."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

SWEEP_ROOT = Path("/mnt/ssd/data/sweeps")

CSV_COLUMNS = (
    "index",
    "gx",
    "gy",
    "x1",
    "y1",
    "x2",
    "y2",
    "detected_cam0",
    "detected_cam1",
    "timestamp_utc",
)


@dataclass
class TrainingSample:
    index: int
    gx: float
    gy: float
    x1: float | None
    y1: float | None
    x2: float | None
    y2: float | None
    detected_cam0: bool
    detected_cam1: bool
    timestamp_utc: str

    def to_row(self) -> list[str | int | float]:
        return [
            self.index,
            f"{self.gx:.6f}",
            f"{self.gy:.6f}",
            "" if self.x1 is None else f"{self.x1:.6f}",
            "" if self.y1 is None else f"{self.y1:.6f}",
            "" if self.x2 is None else f"{self.x2:.6f}",
            "" if self.y2 is None else f"{self.y2:.6f}",
            int(self.detected_cam0),
            int(self.detected_cam1),
            self.timestamp_utc,
        ]


@dataclass
class SweepSessionInfo:
    session_id: str
    started_at: str
    galvo_mode: str
    config: dict
    root: str


class SweepLogger:
    """Append training samples to a sweep session directory."""

    def __init__(self, session_dir: Path, *, galvo_mode: str, config: dict) -> None:
        self.session_dir = session_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._csv_path = self.session_dir / "samples.csv"
        self._sample_count = 0
        self._detected_count = 0

        started_at = datetime.now(timezone.utc).isoformat()
        info = SweepSessionInfo(
            session_id=session_dir.name,
            started_at=started_at,
            galvo_mode=galvo_mode,
            config=config,
            root=str(session_dir),
        )
        (self.session_dir / "session.json").write_text(
            json.dumps(asdict(info), indent=2) + "\n",
            encoding="utf-8",
        )

        with self._csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_COLUMNS)

    @property
    def csv_path(self) -> Path:
        return self._csv_path

    @property
    def sample_count(self) -> int:
        return self._sample_count

    @property
    def detected_count(self) -> int:
        return self._detected_count

    def append(self, sample: TrainingSample) -> None:
        with self._csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(sample.to_row())
        self._sample_count += 1
        if sample.detected_cam0 and sample.detected_cam1:
            self._detected_count += 1

    def finalize(self) -> dict:
        summary = {
            "session_id": self.session_dir.name,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "sample_count": self._sample_count,
            "fully_detected_count": self._detected_count,
            "csv": str(self._csv_path),
        }
        (self.session_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary


def new_session_dir(*, tag: str = "") -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    name = f"{timestamp}_{tag}" if tag else timestamp
    return SWEEP_ROOT / name
