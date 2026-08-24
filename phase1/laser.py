"""Laser enable control for Quarton VLM-520-62T (TTL high-on).

Typical galvo ILDA breakout boards expose terminals like:
  5V | GND | GREEN | GND

The GREEN terminal is often an *external TTL input* (board “test mode”
ties it to 5V). In that case Helios ILDA color never switches the laser —
drive GREEN from a Jetson GPIO instead.

Wiring for GPIO mode (recommended):
  - Laser VCC  → galvo PCB 5V
  - Laser GND  → galvo PCB GND  (also tie Jetson GND to this GND)
  - Laser TTL (green wire) → Jetson 40-pin header **pin 7** (PQ.06)
    OR leave TTL on PCB GREEN and jumper Jetson pin 7 → PCB GREEN
"""

from __future__ import annotations

from typing import Protocol

import gpiod
from gpiod.line import Direction, Value

# Orin Nano / Orin NX 40-pin header pin 7 → tegra234-gpio PQ.06
DEFAULT_GPIOCHIP = "/dev/gpiochip0"
DEFAULT_LINE_OFFSET = 106  # PQ.06
DEFAULT_BOARD_PIN = 7


class LaserDriver(Protocol):
    def set_laser(self, on: bool) -> None: ...

    def laser_on(self) -> bool: ...

    def close(self) -> None: ...

    def describe(self) -> str: ...


class NullLaser:
    """No-op laser (Helios-only path or mock)."""

    def __init__(self) -> None:
        self._on = False

    def set_laser(self, on: bool) -> None:
        self._on = bool(on)

    def laser_on(self) -> bool:
        return self._on

    def close(self) -> None:
        self._on = False

    def describe(self) -> str:
        return "No GPIO laser — Helios ILDA color only."


class GpioLaser:
    """Drive laser TTL from a Jetson GPIO line (active-high)."""

    def __init__(
        self,
        *,
        chip_path: str = DEFAULT_GPIOCHIP,
        line_offset: int = DEFAULT_LINE_OFFSET,
        board_pin: int = DEFAULT_BOARD_PIN,
    ) -> None:
        self._chip_path = chip_path
        self._offset = int(line_offset)
        self._board_pin = int(board_pin)
        self._on = False
        self._chip = gpiod.Chip(chip_path)
        self._req = self._chip.request_lines(
            consumer="laser-ai-ttl",
            config={
                self._offset: gpiod.LineSettings(
                    direction=Direction.OUTPUT,
                    output_value=Value.INACTIVE,
                )
            },
        )

    def set_laser(self, on: bool) -> None:
        self._on = bool(on)
        self._req.set_value(
            self._offset, Value.ACTIVE if self._on else Value.INACTIVE
        )

    def laser_on(self) -> bool:
        return self._on

    def close(self) -> None:
        try:
            self.set_laser(False)
        except Exception:
            pass
        try:
            self._req.release()
        except Exception:
            pass
        try:
            self._chip.close()
        except Exception:
            pass

    def describe(self) -> str:
        return (
            f"GPIO TTL on header pin {self._board_pin} "
            f"(chip {self._chip_path} offset {self._offset} / PQ.06), active-high."
        )


def try_open_gpio_laser() -> tuple[LaserDriver, str]:
    try:
        laser = GpioLaser()
        return laser, f"GPIO laser ready — {laser.describe()}"
    except Exception as exc:
        return NullLaser(), f"GPIO laser unavailable ({exc}); Helios-only."
