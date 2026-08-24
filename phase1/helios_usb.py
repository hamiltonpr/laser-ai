"""Minimal Helios Laser DAC USB driver (pyusb).

Protocol matches the official Bitlasers Helios SDK frame format
(https://github.com/Grix/helios_dac). Coordinates are 12-bit ILDA
(0..0xFFF). Normalized galvo coords in [-1, 1] map to that range.

Laser enable matches Helios “test mode” style output: full RGB + intensity
(so whatever ILDA pin the TTL is tapped from still goes high).
"""

from __future__ import annotations

import struct
import threading
import time
from typing import Sequence

import usb.core
import usb.util

HELIOS_VID = 0x1209
HELIOS_PID = 0xE500
EP_BULK_OUT = 0x02
EP_INT_OUT = 0x06
EP_INT_IN = 0x83

HELIOS_MAX_POINTS = 0x1000
HELIOS_MAX_PPS = 0xFFFF
HELIOS_MIN_PPS = 7

# Flag bit1 = SINGLE_MODE (play once). 0 = loop until next frame.
HELIOS_FLAGS_LOOP = 0
HELIOS_FLAGS_SINGLE = 1 << 1

HELIOS_CMD_STOP = 0x0001
HELIOS_CMD_SHUTTER = 0x0002
HELIOS_CMD_GET_STATUS = 0x0003
HELIOS_CMD_GET_FW = 0x0004
HELIOS_SET_SDK_VERSION = 0x0007
HELIOS_SDK_VERSION = 6

_ALT_SETTING = 1

# ~40 ms frames at 20 kpps — SDK recommends 20–40 ms minimum.
_HOLD_PPS = 20000
_HOLD_REPEATS = 800

# Laser mapping onto ILDA outputs. Galvo PCBs differ: GREEN screw terminal
# may follow green, intensity/blanking, shutter, or an inverted copy.
LASER_CHANNELS = (
    "all",        # R+G+B+I = 255 (Helios software test style)
    "green",      # ILDA green only
    "intensity",  # ILDA intensity/blanking only (common for single-diode)
    "shutter",    # Helios shutter pin only (ILDA pin 13)
    "green+i",    # green + intensity
)


def norm_to_ilda(v: float) -> int:
    """Map normalized [-1, 1] to unsigned 12-bit ILDA (0..4095)."""
    v = max(-1.0, min(1.0, float(v)))
    return int(round((v + 1.0) * 0.5 * 0xFFF))


def ilda_to_norm(v: int) -> float:
    return (int(v) / 0xFFF) * 2.0 - 1.0


def color_for_laser(
    on: bool,
    *,
    channel: str = "all",
    invert: bool = False,
) -> tuple[int, int, int, int]:
    """Return (r, g, b, i) for the requested ILDA laser mapping."""
    active = (not on) if invert else on
    level = 255 if active else 0
    ch = channel if channel in LASER_CHANNELS else "all"
    if ch == "shutter":
        # Color blanked; shutter handled separately.
        return 0, 0, 0, 0
    if ch == "green":
        return 0, level, 0, 0
    if ch == "intensity":
        return 0, 0, 0, level
    if ch == "green+i":
        return 0, level, 0, level
    # all
    return level, level, level, level


class HeliosUSB:
    """Talk to one Helios DAC over USB."""

    def __init__(self) -> None:
        self._dev: usb.core.Device | None = None
        self._lock = threading.Lock()
        self._closed = True
        # Last commanded hold — streamer keeps re-sending this.
        self._hold_x = norm_to_ilda(0.0)
        self._hold_y = norm_to_ilda(0.0)
        self._hold_laser = False
        self._laser_channel = "all"
        self._laser_invert = False
        # Optional multi-point ILDA path (living shapes). When set, streamer
        # loops these samples instead of the single hold point. Each point is
        # (x, y, lit); lit=False blanks travel jumps. Global _hold_laser still
        # blanks everything on hard OFF.
        self._pattern_xy: list[tuple[int, int, bool]] | None = None
        self._pattern_pps = _HOLD_PPS
        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None

    def open(self) -> None:
        if self._dev is not None and not self._closed:
            return

        dev = usb.core.find(idVendor=HELIOS_VID, idProduct=HELIOS_PID)
        if dev is None:
            raise RuntimeError(
                "Helios DAC not found (USB 1209:e500). Check the cable."
            )

        try:
            if dev.is_kernel_driver_active(0):
                dev.detach_kernel_driver(0)
        except (usb.core.USBError, NotImplementedError):
            pass

        try:
            dev.set_configuration(1)
            usb.util.claim_interface(dev, 0)
            dev.set_interface_altsetting(interface=0, alternate_setting=_ALT_SETTING)
        except usb.core.USBError as exc:
            raise RuntimeError(
                f"Cannot open Helios DAC (USB permissions?). "
                f"Install udev rule for 1209:e500 / plugdev. Detail: {exc}"
            ) from exc

        self._dev = dev
        self._closed = False

        # Match official SDK open: drain stale interrupt IN, FW query, SDK ver.
        self._drain_interrupt_in()
        try:
            self._send_control(struct.pack("<BB", HELIOS_CMD_GET_FW, 0))
            try:
                self._dev.read(EP_INT_IN, 32, timeout=50)
            except usb.core.USBError:
                pass
        except usb.core.USBError:
            pass
        try:
            self._send_control(struct.pack("<BB", HELIOS_SET_SDK_VERSION, HELIOS_SDK_VERSION))
        except usb.core.USBError:
            pass

        self.set_shutter(False)  # start blanked; laser ON opens shutter
        self._start_streamer()

    def close(self) -> None:
        self._stream_stop.set()
        if self._stream_thread is not None and self._stream_thread.is_alive():
            self._stream_thread.join(timeout=2.0)
        self._stream_thread = None

        with self._lock:
            if self._dev is None:
                self._closed = True
                return
            try:
                self._send_control_unlocked(struct.pack("<H", HELIOS_CMD_STOP))
            except Exception:
                pass
            try:
                usb.util.release_interface(self._dev, 0)
            except Exception:
                pass
            try:
                usb.util.dispose_resources(self._dev)
            except Exception:
                pass
            self._dev = None
            self._closed = True

    def set_shutter(self, open_: bool) -> None:
        level = 1 if open_ else 0
        with self._lock:
            self._send_control_unlocked(struct.pack("<BB", HELIOS_CMD_SHUTTER, level))

    def stop(self) -> None:
        with self._lock:
            self._send_control_unlocked(struct.pack("<H", HELIOS_CMD_STOP))

    def get_status(self) -> int:
        """Return 1 if ready for a new frame, 0 if busy, negative on error."""
        with self._lock:
            return self._get_status_unlocked()

    def wait_ready(self, *, attempts: int = 512) -> bool:
        for _ in range(attempts):
            status = self.get_status()
            if status == 1:
                return True
            time.sleep(0.0005)
        return False

    def set_laser_mapping(self, *, channel: str = "all", invert: bool = False) -> None:
        """Choose which ILDA signal(s) follow the laser ON command."""
        with self._lock:
            self._laser_channel = channel if channel in LASER_CHANNELS else "all"
            self._laser_invert = bool(invert)
            self._apply_shutter_unlocked()
            self._write_output_unlocked(force=True)

    def laser_mapping(self) -> tuple[str, bool]:
        return self._laser_channel, self._laser_invert

    def set_hold(self, x: int, y: int, *, laser_on: bool) -> None:
        """Update the continuously streamed hold point (XY + laser)."""
        with self._lock:
            self._hold_x = max(0, min(0xFFF, int(x)))
            self._hold_y = max(0, min(0xFFF, int(y)))
            self._hold_laser = bool(laser_on)
            self._apply_shutter_unlocked()
            self._write_output_unlocked(force=True)

    def set_laser_gate(self, on: bool) -> None:
        """Set laser color/shutter gate without emitting a hold frame.

        Used when entering pattern mode after a blanked park so the next
        multi-point frame can light edges while the park stay stayed dark.
        """
        with self._lock:
            self._hold_laser = bool(on)
            self._apply_shutter_unlocked()

    def set_pattern_xy(
        self,
        points: Sequence[tuple[int, int]],
        *,
        pps: int = _HOLD_PPS,
    ) -> None:
        """Loop a multi-point XY path (all points lit) until cleared."""
        self.set_pattern_points(
            [(int(x), int(y), True) for x, y in points],
            pps=pps,
        )

    def set_pattern_points(
        self,
        points: Sequence[tuple[int, int, bool]],
        *,
        pps: int = _HOLD_PPS,
    ) -> None:
        """Loop a multi-point path with per-point blanking until cleared.

        Each point is ``(x, y, lit)``. ``lit=False`` blanks the beam (travel
        between shapes). Global laser arm still blanks every point when OFF.
        """
        if len(points) < 2:
            raise ValueError("pattern needs at least 2 points")
        if len(points) > HELIOS_MAX_POINTS:
            raise ValueError(
                f"too many pattern points ({len(points)} > {HELIOS_MAX_POINTS})"
            )
        cleaned = [
            (
                max(0, min(0xFFF, int(x))),
                max(0, min(0xFFF, int(y))),
                bool(lit),
            )
            for x, y, lit in points
        ]
        pps_i = max(HELIOS_MIN_PPS, min(HELIOS_MAX_PPS, int(pps)))
        with self._lock:
            was_pattern = self._pattern_xy is not None
            self._pattern_xy = cleaned
            self._pattern_pps = pps_i

        # Wait for DAC ready outside the lock so the streamer can progress.
        if was_pattern:
            self.wait_ready(attempts=80)

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                with self._lock:
                    # Force so live tracking replaces the looped path immediately.
                    self._write_output_unlocked(force=True)
                return
            except usb.core.USBError as exc:
                last_exc = exc
                self.wait_ready(attempts=40)
                time.sleep(0.002 * (attempt + 1))
        if last_exc is not None:
            raise last_exc

    def clear_pattern(self) -> None:
        """Return streamer to single-point hold mode."""
        with self._lock:
            self._pattern_xy = None
            self._write_output_unlocked(force=True)

    def write_frame(
        self,
        points: Sequence[tuple[int, int, int, int, int, int]],
        *,
        pps: int = 20000,
        flags: int = HELIOS_FLAGS_LOOP,
    ) -> None:
        """Send a frame of (x,y,r,g,b,i) 12-bit XY / 8-bit color points."""
        buf = self._build_frame(points, pps=pps, flags=flags)
        with self._lock:
            if self._closed or self._dev is None:
                raise RuntimeError("Helios DAC is closed")
            self._bulk_write_unlocked(buf)

    def write_hold_point(
        self,
        x: int,
        y: int,
        *,
        pps: int = _HOLD_PPS,
        blank: bool = True,
        repeats: int = _HOLD_REPEATS,
    ) -> None:
        """Compatibility wrapper — updates streamed hold (pps/repeats ignored)."""
        del pps, repeats
        self.set_hold(x, y, laser_on=not blank)

    def write_circle(
        self,
        *,
        radius_norm: float = 0.85,
        cx: float = 0.0,
        cy: float = 0.0,
        n_points: int = 256,
        pps: int = 8000,
        blank: bool = True,
    ) -> None:
        """Output a closed circle in normalized coords (one-shot looped frame)."""
        import math

        r = max(0.01, min(1.0, float(radius_norm)))
        rr, gg, bb, ii = color_for_laser(
            not blank, channel=self._laser_channel, invert=self._laser_invert
        )
        pts: list[tuple[int, int, int, int, int, int]] = []
        for idx in range(n_points):
            ang = 2.0 * math.pi * idx / n_points
            gx = cx + r * math.cos(ang)
            gy = cy + r * math.sin(ang)
            pts.append((norm_to_ilda(gx), norm_to_ilda(gy), rr, gg, bb, ii))
        if not self.wait_ready():
            pass
        self.write_frame(pts, pps=pps, flags=HELIOS_FLAGS_LOOP)

    # --- internals ---------------------------------------------------------

    def _apply_shutter_unlocked(self) -> None:
        """Shutter tracks armed laser state — OFF must be a hard optical kill."""
        if self._closed or self._dev is None:
            return
        if self._laser_channel == "shutter":
            want_open = (not self._hold_laser) if self._laser_invert else self._hold_laser
        else:
            # Open only while armed so green/intensity can reach the PCB.
            # Previously this stayed open forever, which left the beam live
            # even when the UI said LASER OFF.
            want_open = bool(self._hold_laser)
        try:
            self._send_control_unlocked(
                struct.pack("<BB", HELIOS_CMD_SHUTTER, 1 if want_open else 0)
            )
        except usb.core.USBError:
            pass

    def _start_streamer(self) -> None:
        self._stream_stop.clear()

        def loop() -> None:
            while not self._stream_stop.is_set():
                try:
                    with self._lock:
                        if self._closed or self._dev is None:
                            break
                        if self._get_status_unlocked() == 1:
                            self._write_output_unlocked(force=False)
                except Exception:
                    pass
                time.sleep(0.005)

        self._stream_thread = threading.Thread(
            target=loop, name="helios-stream", daemon=True
        )
        self._stream_thread.start()

    def _write_output_unlocked(self, *, force: bool) -> None:
        """Write either the multi-point pattern or the single hold point."""
        if self._pattern_xy is not None:
            self._write_pattern_unlocked(force=force)
        else:
            self._write_hold_unlocked(force=force)

    def _write_pattern_unlocked(self, *, force: bool) -> None:
        if self._closed or self._dev is None or self._pattern_xy is None:
            return
        pts: list[tuple[int, int, int, int, int, int]] = []
        for x, y, lit in self._pattern_xy:
            rr, gg, bb, ii = color_for_laser(
                self._hold_laser and lit,
                channel=self._laser_channel,
                invert=self._laser_invert,
            )
            pts.append((x, y, rr, gg, bb, ii))
        buf = self._build_frame(pts, pps=self._pattern_pps, flags=HELIOS_FLAGS_LOOP)
        if force or self._get_status_unlocked() == 1:
            try:
                self._bulk_write_unlocked(buf)
            except usb.core.USBError:
                if force:
                    raise

    def _write_hold_unlocked(self, *, force: bool) -> None:
        if self._closed or self._dev is None:
            return
        rr, gg, bb, ii = color_for_laser(
            self._hold_laser,
            channel=self._laser_channel,
            invert=self._laser_invert,
        )
        pts = [(self._hold_x, self._hold_y, rr, gg, bb, ii)] * _HOLD_REPEATS
        buf = self._build_frame(pts, pps=_HOLD_PPS, flags=HELIOS_FLAGS_LOOP)
        if force or self._get_status_unlocked() == 1:
            try:
                self._bulk_write_unlocked(buf)
            except usb.core.USBError:
                if force:
                    raise

    def _build_frame(
        self,
        points: Sequence[tuple[int, int, int, int, int, int]],
        *,
        pps: int,
        flags: int,
    ) -> bytes:
        if not points:
            raise ValueError("empty frame")
        if len(points) > HELIOS_MAX_POINTS:
            raise ValueError(f"too many points ({len(points)} > {HELIOS_MAX_POINTS})")
        if not HELIOS_MIN_PPS <= pps <= HELIOS_MAX_PPS:
            raise ValueError(f"pps out of range: {pps}")

        num = len(points)
        pps_actual = pps
        num_actual = num
        # MCU bug workaround from official SDK.
        if ((num - 45) % 64) == 0:
            num_actual = num - 1
            pps_actual = int(pps * num_actual / num + 0.5)

        buf = bytearray()
        for i in range(num_actual):
            x, y, r, g, b, i_val = points[i]
            x = max(0, min(0xFFF, int(x)))
            y = max(0, min(0xFFF, int(y)))
            buf.append((x >> 4) & 0xFF)
            buf.append(((x & 0x0F) << 4) | ((y >> 8) & 0x0F))
            buf.append(y & 0xFF)
            buf.append(max(0, min(255, int(r))))
            buf.append(max(0, min(255, int(g))))
            buf.append(max(0, min(255, int(b))))
            buf.append(max(0, min(255, int(i_val))))
        buf.extend(
            struct.pack(
                "<HHB",
                pps_actual & 0xFFFF,
                num_actual & 0xFFFF,
                flags & 0xFF,
            )
        )
        return bytes(buf)

    def _bulk_write_unlocked(self, buf: bytes) -> None:
        assert self._dev is not None
        timeout_ms = max(100, 8 + (len(buf) >> 5))
        self._dev.write(EP_BULK_OUT, buf, timeout=timeout_ms)

    def _get_status_unlocked(self) -> int:
        if self._closed or self._dev is None:
            return -1000
        try:
            self._dev.write(EP_INT_OUT, struct.pack("<H", HELIOS_CMD_GET_STATUS), timeout=50)
            data = self._dev.read(EP_INT_IN, 32, timeout=50)
        except usb.core.USBError:
            return -1
        if len(data) >= 2 and data[0] == 0x83:
            return 1 if data[1] else 0
        return -1

    def _drain_interrupt_in(self) -> None:
        if self._dev is None:
            return
        for _ in range(32):
            try:
                self._dev.read(EP_INT_IN, 32, timeout=5)
            except usb.core.USBError:
                break

    def _send_control(self, payload: bytes) -> None:
        with self._lock:
            self._send_control_unlocked(payload)

    def _send_control_unlocked(self, payload: bytes) -> None:
        if self._closed or self._dev is None:
            raise RuntimeError("Helios DAC is closed")
        self._dev.write(EP_INT_OUT, payload, timeout=50)
