"""Probe the galvo region visible to both cameras at the current range.

Walks outward along ±X/±Y (coarse expand, then local binary refine), then
verifies corners with short adjacent moves — not center-seeded thrashing.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from typing import Callable

from phase1.laser_detector import detect_laser
from phase1.sweep import FrameReader, SweepConfig

FOV_BOUNDS_PATH = Path("/mnt/ssd/data/fov_bounds.json")
DEFAULT_SOFT_LIMIT = 0.9
DEFAULT_INSET = 0.05
DEFAULT_TOLERANCE = 0.015  # galvo units — stop binary search when span ≤ this
DEFAULT_COARSE_STEP = 0.08
DEFAULT_TRAIN_STEPS = 25  # 25×25 ≈ 625 pts — sized for 2×32 MappingMLP

# Rough probe budget for UI ETA (updated live as probes run).
ESTIMATED_PROBES = 48


@dataclass(frozen=True)
class FovBounds:
    """Axis-aligned galvo box where both cameras see the laser."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("FOV bounds require x_max > x_min and y_max > y_min")

    def inset(self, fraction: float = DEFAULT_INSET) -> FovBounds:
        fraction = max(0.0, min(0.45, float(fraction)))
        dx = (self.x_max - self.x_min) * fraction
        dy = (self.y_max - self.y_min) * fraction
        return FovBounds(
            x_min=self.x_min + dx,
            x_max=self.x_max - dx,
            y_min=self.y_min + dy,
            y_max=self.y_max - dy,
        )

    def clamp(self, gx: float, gy: float) -> tuple[float, float]:
        return (
            max(self.x_min, min(self.x_max, float(gx))),
            max(self.y_min, min(self.y_max, float(gy))),
        )

    def corners(self) -> tuple[tuple[float, float], ...]:
        """SW, SE, NE, NW corner coordinates."""
        return (
            (self.x_min, self.y_min),
            (self.x_max, self.y_min),
            (self.x_max, self.y_max),
            (self.x_min, self.y_max),
        )

    def to_sweep_config(
        self,
        *,
        steps_x: int = DEFAULT_TRAIN_STEPS,
        steps_y: int = DEFAULT_TRAIN_STEPS,
        settle_ms: int = 50,
        capture_delay_ms: int = 100,
        save_images: bool = False,
    ) -> SweepConfig:
        return SweepConfig(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            steps_x=steps_x,
            steps_y=steps_y,
            settle_ms=settle_ms,
            capture_delay_ms=capture_delay_ms,
            save_images=save_images,
        )

    def format(self) -> str:
        return (
            f"gx [{self.x_min:+.3f}, {self.x_max:+.3f}]  "
            f"gy [{self.y_min:+.3f}, {self.y_max:+.3f}]"
        )

    def save(self, path: Path = FOV_BOUNDS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["corners"] = {
            "sw": [self.x_min, self.y_min],
            "se": [self.x_max, self.y_min],
            "ne": [self.x_max, self.y_max],
            "nw": [self.x_min, self.y_max],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = FOV_BOUNDS_PATH) -> FovBounds | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                x_min=float(data["x_min"]),
                x_max=float(data["x_max"]),
                y_min=float(data["y_min"]),
                y_max=float(data["y_max"]),
            )
        except (OSError, KeyError, TypeError, ValueError):
            return None


@dataclass(frozen=True)
class FovProbeProgress:
    index: int
    total: int
    gx: float
    gy: float
    both_visible: bool
    visible_count: int
    phase: str = ""
    elapsed_s: float = 0.0


FovProgressCallback = Callable[[FovProbeProgress], None]


def estimate_fov_probe_seconds(
    *,
    settle_ms: int = 40,
    capture_delay_ms: int = 80,
    probes: int = ESTIMATED_PROBES,
) -> float:
    """Conservative wall-time guess for UI (dwell only; slew is extra)."""
    dwell = (settle_ms + capture_delay_ms) / 1000.0
    # ~0.08 s average slew between adjacent expand steps
    return probes * (dwell + 0.08)


def estimate_train_at_range_seconds(
    *,
    grid_points: int | None = None,
    settle_ms: int = 50,
    capture_delay_ms: int = 100,
    train_epochs: int = 200,
) -> float:
    """Sweep dwell + rough MLP train time for dashboard ETA."""
    if grid_points is None:
        grid_points = DEFAULT_TRAIN_STEPS * DEFAULT_TRAIN_STEPS
    dwell = (settle_ms + capture_delay_ms) / 1000.0
    sweep_s = grid_points * (dwell + 0.10)  # dwell + short neighbor slew
    train_s = max(8.0, train_epochs * 0.05)  # Jetson-ish; refined live if needed
    return sweep_s + train_s


class _ProbeSession:
    """Shared move/detect/progress helpers for one FOV probe run."""

    def __init__(
        self,
        galvo: object,
        read_frames: FrameReader,
        *,
        settle_ms: int,
        capture_delay_ms: int,
        stop: Event,
        on_progress: FovProgressCallback | None,
        total: int,
    ) -> None:
        self.galvo = galvo
        self.read_frames = read_frames
        self.settle_ms = settle_ms
        self.capture_delay_ms = capture_delay_ms
        self.stop = stop
        self.on_progress = on_progress
        self.total = total
        self.index = 0
        self.visible_count = 0
        self.phase = ""
        self.t0 = time.monotonic()

    def cancelled(self) -> bool:
        return self.stop.is_set()

    def slew(self, gx: float, gy: float) -> None:
        slew = getattr(self.galvo, "slew_to", None)
        if callable(slew):
            slew(gx, gy, stop_event=self.stop)
        else:
            getattr(self.galvo, "set_position")(gx, gy)

    def both_visible(self, gx: float, gy: float, *, phase: str) -> bool:
        if self.cancelled():
            return False
        self.phase = phase
        self.slew(gx, gy)
        if self.cancelled():
            return False
        time.sleep(self.settle_ms / 1000.0)

        frames = self.read_frames()
        if self.capture_delay_ms > 0:
            time.sleep(self.capture_delay_ms / 1000.0)
            frames = self.read_frames()

        detected: dict[int, bool] = {}
        for sensor_id, frame in frames:
            detected[int(sensor_id)] = detect_laser(frame) is not None
        both = bool(detected.get(0)) and bool(detected.get(1))
        if both:
            self.visible_count += 1

        self.index += 1
        # Grow total if we overrun the initial guess so ETA stays sane.
        if self.index > self.total:
            self.total = self.index + 8
        if self.on_progress is not None:
            self.on_progress(
                FovProbeProgress(
                    index=self.index,
                    total=self.total,
                    gx=float(gx),
                    gy=float(gy),
                    both_visible=both,
                    visible_count=self.visible_count,
                    phase=phase,
                    elapsed_s=time.monotonic() - self.t0,
                )
            )
        return both


def _point_on_ray(axis: str, sign: float, extent: float, fixed: float) -> tuple[float, float]:
    if axis == "x":
        return sign * extent, fixed
    return fixed, sign * extent


def _expand_edge(
    session: _ProbeSession,
    *,
    axis: str,
    sign: float,
    limit: float,
    fixed: float,
    coarse_step: float,
    tolerance: float,
    phase: str,
) -> float | None:
    """Walk outward along one axis from 0 until miss, then refine locally.

    Returns signed extent of last both-visible point, or None on failure/cancel.
    """
    seed = _point_on_ray(axis, sign, 0.0, fixed)
    if not session.both_visible(seed[0], seed[1], phase=f"{phase} seed"):
        return None

    last_extent = 0.0
    extent = 0.0
    while extent < limit - 1e-9:
        if session.cancelled():
            return None
        next_extent = min(limit, extent + coarse_step)
        tx, ty = _point_on_ray(axis, sign, next_extent, fixed)
        if session.both_visible(tx, ty, phase=phase):
            last_extent = next_extent
            extent = next_extent
            if next_extent >= limit - 1e-9:
                return sign * last_extent
            continue

        # Missed — binary search only between last visible and this miss.
        inner = last_extent
        outer = next_extent
        while (outer - inner) > tolerance:
            if session.cancelled():
                return None
            mid = 0.5 * (inner + outer)
            mx, my = _point_on_ray(axis, sign, mid, fixed)
            if session.both_visible(mx, my, phase=f"{phase} refine"):
                inner = mid
            else:
                outer = mid
        return sign * inner

    return sign * last_extent


def _pull_corner_in(
    session: _ProbeSession,
    *,
    cx: float,
    cy: float,
    ox: float,
    oy: float,
    tolerance: float,
    phase: str,
) -> tuple[float, float] | None:
    """If corner (cx,cy) is invisible, binary-search inward toward (ox,oy)."""
    if session.both_visible(cx, cy, phase=f"{phase} check"):
        return cx, cy

    inner_x, inner_y = ox, oy
    outer_x, outer_y = cx, cy
    if not session.both_visible(inner_x, inner_y, phase=f"{phase} inward seed"):
        return None

    while abs(outer_x - inner_x) > tolerance or abs(outer_y - inner_y) > tolerance:
        if session.cancelled():
            return None
        mid_x = 0.5 * (inner_x + outer_x)
        mid_y = 0.5 * (inner_y + outer_y)
        if session.both_visible(mid_x, mid_y, phase=phase):
            inner_x, inner_y = mid_x, mid_y
        else:
            outer_x, outer_y = mid_x, mid_y

    return inner_x, inner_y


def probe_fov(
    galvo: object,
    read_frames: FrameReader,
    *,
    soft_limit: float = DEFAULT_SOFT_LIMIT,
    steps: int = 7,  # kept for API compat; unused
    settle_ms: int = 40,
    capture_delay_ms: int = 80,
    inset: float = DEFAULT_INSET,
    tolerance: float = DEFAULT_TOLERANCE,
    coarse_step: float = DEFAULT_COARSE_STEP,
    stop_event: Event | None = None,
    on_progress: FovProgressCallback | None = None,
) -> FovBounds | None:
    """Find both-camera FOV by expanding along edges, then refining corners."""
    del steps
    stop = stop_event or Event()
    limit = max(0.1, min(0.95, float(soft_limit)))
    tol = max(0.005, float(tolerance))
    step = max(tol * 2.0, min(0.2, float(coarse_step)))

    session = _ProbeSession(
        galvo,
        read_frames,
        settle_ms=settle_ms,
        capture_delay_ms=capture_delay_ms,
        stop=stop,
        on_progress=on_progress,
        total=ESTIMATED_PROBES,
    )

    # 1) Center must be visible — single seed for the whole probe.
    if not session.both_visible(0.0, 0.0, phase="center"):
        if not stop.is_set():
            session.slew(0.0, 0.0)
        return None

    # 2) Expand outward on each axis (clockwise order: +X, +Y, -X, -Y).
    #    After each ray we leave the beam near that edge; next ray reseeds at 0
    #    on its axis via a short slew (no binary mid-point thrashing).
    x_max = _expand_edge(
        session,
        axis="x",
        sign=1.0,
        limit=limit,
        fixed=0.0,
        coarse_step=step,
        tolerance=tol,
        phase="+x edge",
    )
    if x_max is None or session.cancelled():
        return None

    y_max = _expand_edge(
        session,
        axis="y",
        sign=1.0,
        limit=limit,
        fixed=0.0,
        coarse_step=step,
        tolerance=tol,
        phase="+y edge",
    )
    if y_max is None or session.cancelled():
        return None

    x_min = _expand_edge(
        session,
        axis="x",
        sign=-1.0,
        limit=limit,
        fixed=0.0,
        coarse_step=step,
        tolerance=tol,
        phase="-x edge",
    )
    if x_min is None or session.cancelled():
        return None

    y_min = _expand_edge(
        session,
        axis="y",
        sign=-1.0,
        limit=limit,
        fixed=0.0,
        coarse_step=step,
        tolerance=tol,
        phase="-y edge",
    )
    if y_min is None or session.cancelled():
        return None

    if x_max <= x_min or y_max <= y_min:
        return None

    ox = 0.5 * (x_min + x_max)
    oy = 0.5 * (y_min + y_max)

    # 3) Walk corners clockwise; pull inward only when a corner is dark.
    corner_specs = (
        ("SE", x_max, y_min),
        ("NE", x_max, y_max),
        ("NW", x_min, y_max),
        ("SW", x_min, y_min),
    )
    refined: list[tuple[float, float]] = []
    for name, cx, cy in corner_specs:
        pt = _pull_corner_in(
            session,
            cx=cx,
            cy=cy,
            ox=ox,
            oy=oy,
            tolerance=tol,
            phase=f"{name} corner",
        )
        if pt is None or session.cancelled():
            return None
        refined.append(pt)

    xs = [p[0] for p in refined]
    ys = [p[1] for p in refined]
    bounds = FovBounds(
        x_min=min(xs),
        x_max=max(xs),
        y_min=min(ys),
        y_max=max(ys),
    )

    if not stop.is_set():
        session.slew(0.0, 0.0)

    try:
        return bounds.inset(inset)
    except ValueError:
        return bounds
