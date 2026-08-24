"""Galvanometer drivers for Phase 1 sweep calibration."""

from __future__ import annotations

import math
import threading
import time
from typing import Callable, Protocol, Sequence

from phase1.helios_usb import HELIOS_MAX_POINTS, HeliosUSB, norm_to_ilda

PositionCallback = Callable[[float, float], None]

# Soft hardware edge — never command full ±1 from the UI / slew path.
SOFT_MAX = 0.95
DEFAULT_SLEW_STEP = 0.05
DEFAULT_SLEW_SETTLE_MS = 20


def clamp_soft(
    gx: float,
    gy: float,
    *,
    soft_max: float = SOFT_MAX,
) -> tuple[float, float]:
    limit = max(0.1, min(1.0, float(soft_max)))
    return (
        max(-limit, min(limit, float(gx))),
        max(-limit, min(limit, float(gy))),
    )


def _rect_edge_points(
    corners: Sequence[tuple[float, float]],
    *,
    samples_per_edge: int,
) -> list[tuple[float, float]]:
    """Sample a closed rectangle polyline in galvo-normalized coords."""
    if len(corners) < 4:
        raise ValueError("rect needs 4 corners")
    n = max(2, int(samples_per_edge))
    pts: list[tuple[float, float]] = []
    for i in range(4):
        x0, y0 = corners[i]
        x1, y1 = corners[(i + 1) % 4]
        for s in range(n):
            t = s / float(n)
            pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    # Close the path so the last→first jump is not blanked mid-edge.
    pts.append(corners[0])
    return pts


def _blanked_jump(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    samples: int,
) -> list[tuple[float, float, bool]]:
    """Blanked travel segment from start → end (exclusive of end)."""
    n = max(1, int(samples))
    sx, sy = start
    ex, ey = end
    return [
        (sx + (ex - sx) * (i / n), sy + (ey - sy) * (i / n), False)
        for i in range(n)
    ]


def _multi_rect_pattern_points(
    rects: Sequence[Sequence[tuple[float, float]]],
    *,
    samples_per_edge: int,
    blank_samples: int = 8,
) -> list[tuple[float, float, bool]]:
    """Lit rect outlines + blanked jumps between them (galvo-normalized)."""
    if not rects:
        raise ValueError("stream_rects needs at least one rectangle")
    pattern: list[tuple[float, float, bool]] = []
    prev_end: tuple[float, float] | None = None
    for corners in rects:
        if len(corners) < 4:
            raise ValueError("each rect needs 4 corners")
        clamped = [clamp_soft(x, y, soft_max=SOFT_MAX) for x, y in corners[:4]]
        edge = _rect_edge_points(clamped, samples_per_edge=samples_per_edge)
        if not edge:
            continue
        if prev_end is not None:
            pattern.extend(
                _blanked_jump(prev_end, edge[0], samples=blank_samples)
            )
        pattern.extend((x, y, True) for x, y in edge)
        prev_end = edge[-1]
    if len(pattern) < 2:
        raise ValueError("multi-rect pattern needs at least 2 points")
    return pattern


def _slew_steps(
    start: tuple[float, float],
    target: tuple[float, float],
    *,
    step: float,
) -> list[tuple[float, float]]:
    sx, sy = start
    tx, ty = target
    dx = tx - sx
    dy = ty - sy
    dist = math.hypot(dx, dy)
    step = max(1e-4, float(step))
    if dist <= step:
        return [target]
    n = max(1, int(math.ceil(dist / step)))
    return [
        (sx + dx * (i / n), sy + dy * (i / n))
        for i in range(1, n + 1)
    ]


def _soft_box_corners(half: float) -> tuple[tuple[float, float], ...]:
    h = max(0.05, min(SOFT_MAX, float(half)))
    # Clockwise from SE so the footprint is easy to read while aiming the rig.
    return ((h, -h), (h, h), (-h, h), (-h, -h))


def _trace_soft_box(
    set_position: Callable[[float, float], None],
    *,
    half: float,
    duration_s: float,
    loops: int,
    stop_event: threading.Event | None,
    on_position: PositionCallback | None,
    get_position: Callable[[], tuple[float, float]],
    slew_to: Callable[..., None],
) -> None:
    """Trace the soft-limit square slowly (placement aid), then center."""
    corners = _soft_box_corners(half)
    loops = max(1, int(loops))
    # Perimeter length in galvo units (4 sides × 2h).
    h = abs(corners[0][0])
    perimeter = 8.0 * h * loops
    # ~15 samples/sec along the path.
    n_steps = max(48, int(max(1.0, float(duration_s)) * 15))
    dt = float(duration_s) / n_steps
    # Start at first corner via ramp.
    slew_to(corners[0][0], corners[0][1], stop_event=stop_event, on_position=on_position)
    if stop_event is not None and stop_event.is_set():
        slew_to(0.0, 0.0, stop_event=stop_event, on_position=on_position)
        return

    # Flatten edge polyline for the requested loops.
    path: list[tuple[float, float]] = []
    for _ in range(loops):
        for i, (cx, cy) in enumerate(corners):
            nx, ny = corners[(i + 1) % 4]
            path.extend(_slew_steps((cx, cy), (nx, ny), step=max(0.02, perimeter / n_steps)))

    if not path:
        slew_to(0.0, 0.0, stop_event=stop_event, on_position=on_position)
        return

    # Resample path to n_steps for steady timing.
    for i in range(n_steps + 1):
        if stop_event is not None and stop_event.is_set():
            break
        idx = min(len(path) - 1, int(round(i * (len(path) - 1) / n_steps)))
        gx, gy = path[idx]
        set_position(gx, gy)
        if on_position is not None:
            on_position(*get_position())
        time.sleep(dt)

    slew_to(0.0, 0.0, stop_event=stop_event, on_position=on_position)


class GalvoDriver(Protocol):
    """Move mirrors to normalized ILDA coordinates in [-1, 1]."""

    def set_position(self, gx: float, gy: float) -> None: ...

    def position(self) -> tuple[float, float]: ...

    def close(self) -> None: ...


class MockGalvoDriver:
    """Software-only galvo for dry-run sweeps before hardware arrives."""

    def __init__(self) -> None:
        self._gx = 0.0
        self._gy = 0.0
        self._laser_on = False

    def set_position(self, gx: float, gy: float) -> None:
        self._gx, self._gy = clamp_soft(gx, gy, soft_max=1.0)

    def slew_to(
        self,
        gx: float,
        gy: float,
        *,
        step: float = DEFAULT_SLEW_STEP,
        settle_ms: int = DEFAULT_SLEW_SETTLE_MS,
        stop_event: threading.Event | None = None,
        soft_max: float = SOFT_MAX,
        on_position: PositionCallback | None = None,
    ) -> None:
        target = clamp_soft(gx, gy, soft_max=soft_max)
        for nx, ny in _slew_steps(self.position(), target, step=step):
            if stop_event is not None and stop_event.is_set():
                return
            self.set_position(nx, ny)
            if on_position is not None:
                on_position(*self.position())
            if settle_ms > 0:
                time.sleep(settle_ms / 1000.0)

    def position(self) -> tuple[float, float]:
        return self._gx, self._gy

    def set_laser(self, on: bool) -> None:
        self._laser_on = bool(on)
        if not self._laser_on:
            self.clear_stream_pattern()

    def laser_on(self) -> bool:
        return self._laser_on

    def close(self) -> None:
        self._laser_on = False
        self.clear_stream_pattern()

    def draw_circle(
        self,
        *,
        radius: float = 0.85,
        duration_s: float = 8.0,
        stop_event: threading.Event | None = None,
        on_position: PositionCallback | None = None,
        blank: bool | None = None,
    ) -> None:
        del blank
        radius = min(float(radius), SOFT_MAX)
        steps = max(36, int(duration_s * 20))
        for i in range(steps + 1):
            if stop_event is not None and stop_event.is_set():
                break
            ang = 2.0 * math.pi * i / steps
            self.set_position(radius * math.cos(ang), radius * math.sin(ang))
            if on_position is not None:
                on_position(*self.position())
            time.sleep(duration_s / steps)
        self.slew_to(0.0, 0.0, stop_event=stop_event, on_position=on_position)

    def draw_soft_box(
        self,
        *,
        half: float = SOFT_MAX,
        duration_s: float = 10.0,
        loops: int = 2,
        stop_event: threading.Event | None = None,
        on_position: PositionCallback | None = None,
        blank: bool | None = None,
    ) -> None:
        del blank
        _trace_soft_box(
            self.set_position,
            half=half,
            duration_s=duration_s,
            loops=loops,
            stop_event=stop_event,
            on_position=on_position,
            get_position=self.position,
            slew_to=self.slew_to,
        )

    def stream_rect(
        self,
        corners: Sequence[tuple[float, float]],
        *,
        samples_per_edge: int = 48,
        pps: int = 25000,
        on_position: PositionCallback | None = None,
    ) -> None:
        """Mock: race once around the rectangle (no multi-point DAC)."""
        self.stream_rects(
            [corners],
            samples_per_edge=samples_per_edge,
            pps=pps,
            on_position=on_position,
        )

    def stream_rects(
        self,
        rects: Sequence[Sequence[tuple[float, float]]],
        *,
        samples_per_edge: int = 48,
        blank_samples: int = 8,
        pps: int = 25000,
        on_position: PositionCallback | None = None,
    ) -> None:
        """Mock: visit each rectangle outline once (blank jumps are skips)."""
        del pps, blank_samples
        pattern = _multi_rect_pattern_points(
            rects, samples_per_edge=samples_per_edge, blank_samples=1
        )
        for gx, gy, lit in pattern:
            if not lit:
                continue
            self.set_position(gx, gy)
            if on_position is not None:
                on_position(*self.position())

    def clear_stream_pattern(self, *, blank_hold: bool = False) -> None:
        """No-op on mock — there is no multi-point pattern buffer."""
        del blank_hold
        return


class HeliosGalvoDriver:
    """Helios DAC galvo driver — USB → ILDA → mirrors + laser TTL."""

    def __init__(self) -> None:
        self._usb = HeliosUSB()
        self._usb.open()
        self._gx = 0.0
        self._gy = 0.0
        self._laser_on = False
        self._lock = threading.Lock()
        self.set_position(0.0, 0.0)

    def set_position(self, gx: float, gy: float) -> None:
        gx, gy = clamp_soft(gx, gy, soft_max=1.0)
        with self._lock:
            self._gx = gx
            self._gy = gy
            self._usb.set_hold(
                norm_to_ilda(gx),
                norm_to_ilda(gy),
                laser_on=self._laser_on,
            )

    def slew_to(
        self,
        gx: float,
        gy: float,
        *,
        step: float = DEFAULT_SLEW_STEP,
        settle_ms: int = DEFAULT_SLEW_SETTLE_MS,
        stop_event: threading.Event | None = None,
        soft_max: float = SOFT_MAX,
        on_position: PositionCallback | None = None,
    ) -> None:
        """Ramp to target in small steps — avoids hard jumps for the galvos."""
        target = clamp_soft(gx, gy, soft_max=soft_max)
        for nx, ny in _slew_steps(self.position(), target, step=step):
            if stop_event is not None and stop_event.is_set():
                return
            self.set_position(nx, ny)
            if on_position is not None:
                on_position(*self.position())
            if settle_ms > 0:
                time.sleep(settle_ms / 1000.0)

    def position(self) -> tuple[float, float]:
        return self._gx, self._gy

    def set_laser(self, on: bool) -> None:
        """Enable/disable laser at current XY via configured ILDA mapping.

        OFF is a hard kill: blank ILDA color, close shutter, drop any
        multi-point pattern, and park on a blanked hold point.
        """
        with self._lock:
            self._laser_on = bool(on)
            if not self._laser_on:
                # Blank first (pattern colors + shutter), then leave pattern mode.
                self._usb.set_hold(
                    norm_to_ilda(self._gx),
                    norm_to_ilda(self._gy),
                    laser_on=False,
                )
                try:
                    self._usb.clear_pattern()
                except Exception:
                    pass
            else:
                self._usb.set_hold(
                    norm_to_ilda(self._gx),
                    norm_to_ilda(self._gy),
                    laser_on=True,
                )

    def set_laser_mapping(self, *, channel: str = "all", invert: bool = False) -> None:
        with self._lock:
            self._usb.set_laser_mapping(channel=channel, invert=invert)

    def laser_mapping(self) -> tuple[str, bool]:
        return self._usb.laser_mapping()

    def laser_on(self) -> bool:
        return self._laser_on

    def draw_circle(
        self,
        *,
        radius: float = 0.85,
        duration_s: float = 8.0,
        stop_event: threading.Event | None = None,
        on_position: PositionCallback | None = None,
        blank: bool | None = None,
    ) -> None:
        """Trace a large circle slowly via successive hold points.

        Laser follows the live arm state each frame so a hard OFF mid-pattern
        blanks immediately. blank=True forces blanked output; blank=False is
        ignored so callers cannot override a hard kill.
        """
        del blank  # force-on via blank is not allowed
        self.clear_stream_pattern()
        radius = max(0.05, min(SOFT_MAX, float(radius)))
        steps = max(48, int(duration_s * 15))
        dt = duration_s / steps
        for i in range(steps + 1):
            if stop_event is not None and stop_event.is_set():
                break
            ang = 2.0 * math.pi * i / steps
            gx = radius * math.cos(ang)
            gy = radius * math.sin(ang)
            with self._lock:
                self._gx = gx
                self._gy = gy
                self._usb.set_hold(
                    norm_to_ilda(gx),
                    norm_to_ilda(gy),
                    laser_on=self._laser_on,
                )
            if on_position is not None:
                on_position(gx, gy)
            time.sleep(dt)
        self.slew_to(0.0, 0.0, stop_event=stop_event, on_position=on_position)

    def draw_soft_box(
        self,
        *,
        half: float = SOFT_MAX,
        duration_s: float = 10.0,
        loops: int = 2,
        stop_event: threading.Event | None = None,
        on_position: PositionCallback | None = None,
        blank: bool | None = None,
    ) -> None:
        """Trace soft-limit square for physical placement; ramps, never snaps.

        Uses live laser arm via set_position — hard OFF mid-trace blanks the beam
        and is not restored when the pattern ends.
        """
        del blank  # force-on via blank is not allowed
        self.clear_stream_pattern()
        _trace_soft_box(
            self.set_position,
            half=half,
            duration_s=duration_s,
            loops=loops,
            stop_event=stop_event,
            on_position=on_position,
            get_position=self.position,
            slew_to=self.slew_to,
        )

    def stream_rect(
        self,
        corners: Sequence[tuple[float, float]],
        *,
        samples_per_edge: int = 48,
        pps: int = 25000,
        on_position: PositionCallback | None = None,
    ) -> None:
        """Stream a solid closed rectangle via multi-point ILDA loop.

        Persistence of vision makes this look like a living box. Call again with
        updated corners to track a moving YOLO detection; call
        clear_stream_pattern() when done.
        """
        self.stream_rects(
            [corners],
            samples_per_edge=samples_per_edge,
            pps=pps,
            on_position=on_position,
        )

    def stream_rects(
        self,
        rects: Sequence[Sequence[tuple[float, float]]],
        *,
        samples_per_edge: int = 48,
        blank_samples: int = 8,
        pps: int = 25000,
        on_position: PositionCallback | None = None,
    ) -> None:
        """Stream one or more rectangles with blanked jumps between them.

        All outlines share one ILDA loop so persistence of vision shows every
        box at once. Call clear_stream_pattern() when done.
        """
        pattern = _multi_rect_pattern_points(
            rects,
            samples_per_edge=samples_per_edge,
            blank_samples=blank_samples,
        )
        if len(pattern) > HELIOS_MAX_POINTS:
            raise ValueError(
                f"multi-rect pattern too large ({len(pattern)} > {HELIOS_MAX_POINTS})"
            )
        ilda_pts = [
            (norm_to_ilda(x), norm_to_ilda(y), lit) for x, y, lit in pattern
        ]
        # Park reported position on the first rect centroid (or overall mean).
        first = [clamp_soft(x, y, soft_max=SOFT_MAX) for x, y in rects[0][:4]]
        cx = sum(c[0] for c in first) / 4.0
        cy = sum(c[1] for c in first) / 4.0
        with self._lock:
            self._gx = cx
            self._gy = cy
            # Re-arm ILDA gate from master arm without lighting a hold point
            # (blanked park for live-box waiting must not leave pattern dark).
            self._usb.set_laser_gate(self._laser_on)
        self._usb.set_pattern_points(ilda_pts, pps=pps)
        if on_position is not None:
            on_position(cx, cy)

    def clear_stream_pattern(self, *, blank_hold: bool = False) -> None:
        """Leave multi-point mode and resume single-point hold at last (gx, gy).

        When blank_hold=True (live box wait/stop), park dark even if the master
        arm is ON so you don't see a lit dot between boxes. Pattern streaming
        re-opens the laser gate via set_laser_gate.
        """
        with self._lock:
            self._usb.clear_pattern()
            self._usb.set_hold(
                norm_to_ilda(self._gx),
                norm_to_ilda(self._gy),
                laser_on=self._laser_on and not blank_hold,
            )

    def close(self) -> None:
        try:
            with self._lock:
                self._laser_on = False
                try:
                    self._usb.clear_pattern()
                except Exception:
                    pass
                self._usb.set_hold(
                    norm_to_ilda(self._gx),
                    norm_to_ilda(self._gy),
                    laser_on=False,
                )
        except Exception:
            pass
        self._usb.close()


def create_galvo(*, mock: bool) -> GalvoDriver:
    if mock:
        return MockGalvoDriver()
    return HeliosGalvoDriver()


def try_open_galvo() -> tuple[GalvoDriver, str]:
    """Prefer Helios hardware; fall back to mock with a status message."""
    try:
        driver = HeliosGalvoDriver()
        return driver, "Helios DAC connected — live galvo control."
    except Exception as exc:
        return MockGalvoDriver(), f"Mock galvo (Helios unavailable: {exc})"
