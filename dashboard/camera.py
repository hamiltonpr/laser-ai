"""CSI camera capture via Jetson nvarguscamerasrc + GStreamer."""

from __future__ import annotations

import select
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Drop stale frames inside GStreamer instead of buffering them.
_LEAKY_QUEUE = [
    "queue",
    "max-size-buffers=1",
    "max-size-bytes=0",
    "max-size-time=0",
    "leaky=downstream",
]


class CSICamera:
    """Single CSI camera via gst-launch-1.0 (venv OpenCV lacks GStreamer on Jetson).

    A background thread continuously drains the GStreamer pipe and keeps only the
    most recent frame. ``read()`` returns that latest frame without blocking on
    the full capture pipeline.
    """

    def __init__(
        self,
        sensor_id: int,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.sensor_id = sensor_id
        self.width = width
        self.height = height
        self.fps = fps
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_time: float | None = None
        self._frame_seq = 0
        self.error: str | None = None

    @property
    def _frame_bytes(self) -> int:
        return self.width * self.height * 3

    @property
    def is_open(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _gstreamer_cmd(self) -> list[str]:
        caps = (
            f"video/x-raw(memory:NVMM),width={self.width},height={self.height},"
            f"framerate={self.fps}/1"
        )
        return [
            "gst-launch-1.0",
            "-q",
            "nvarguscamerasrc",
            f"sensor-id={self.sensor_id}",
            "!",
            caps,
            "!",
            *_LEAKY_QUEUE,
            "!",
            "nvvidconv",
            "flip-method=0",
            "!",
            "video/x-raw,format=BGRx",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,format=BGR",
            "!",
            *_LEAKY_QUEUE,
            "!",
            "fdsink",
            "fd=1",
            "sync=false",
        ]

    def open(self) -> bool:
        self.release()
        self._stop_event.clear()
        self._latest_frame = None
        self._latest_frame_time = None
        self._frame_seq = 0

        try:
            self._proc = subprocess.Popen(
                self._gstreamer_cmd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self.error = f"sensor-id={self.sensor_id}: failed to start GStreamer ({exc})"
            return False

        ok, frame = self._read_frame_blocking(timeout=8.0)
        if not ok or frame is None:
            self.release()
            self.error = (
                f"sensor-id={self.sensor_id}: no frames received "
                "(check CSI cable; i2cdetect should show UU at 0x10)"
            )
            return False

        with self._frame_lock:
            self._latest_frame = frame
            self._latest_frame_time = time.monotonic()
            self._frame_seq += 1

        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name=f"csi-reader-{self.sensor_id}",
            daemon=True,
        )
        self._reader_thread.start()

        self.error = None
        return True

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.is_open:
                break
            ok, frame = self._read_frame_blocking(timeout=0.5)
            if ok and frame is not None:
                with self._frame_lock:
                    self._latest_frame = frame
                    self._latest_frame_time = time.monotonic()
                    self._frame_seq += 1
            elif not ok and not self.is_open:
                break

    def _read_frame_blocking(self, timeout: float) -> tuple[bool, np.ndarray | None]:
        if self._proc is None or self._proc.stdout is None:
            return False, None
        if self._proc.poll() is not None:
            return False, None

        ready, _, _ = select.select([self._proc.stdout], [], [], timeout)
        if not ready:
            return False, None

        raw = self._proc.stdout.read(self._frame_bytes)
        if len(raw) != self._frame_bytes:
            return False, None

        frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        return True, frame.copy()

    @property
    def frame_seq(self) -> int:
        """Monotonic capture counter — bumps on every new reader frame."""
        with self._frame_lock:
            return self._frame_seq

    def read(self) -> tuple[bool, np.ndarray | None, float | None]:
        """Return a copy of the latest frame and its monotonic capture time."""
        ok, frame, captured_at, _seq = self.read_with_seq()
        return ok, frame, captured_at

    def read_with_seq(self) -> tuple[bool, np.ndarray | None, float | None, int]:
        """Latest frame copy + capture time + seq at copy instant."""
        if not self.is_open:
            return False, None, None, 0
        with self._frame_lock:
            if self._latest_frame is None or self._latest_frame_time is None:
                return False, None, None, self._frame_seq
            return (
                True,
                self._latest_frame.copy(),
                self._latest_frame_time,
                self._frame_seq,
            )

    def read_into(
        self, out: np.ndarray
    ) -> tuple[bool, float | None, int]:
        """Copy latest frame into ``out`` (same shape). Avoids per-frame alloc.

        Returns ``(ok, captured_at, seq)``. ``ok`` is False if no frame or shape
        mismatch — ``out`` is left unchanged.
        """
        if not self.is_open:
            return False, None, 0
        with self._frame_lock:
            if self._latest_frame is None or self._latest_frame_time is None:
                return False, None, self._frame_seq
            if out.shape != self._latest_frame.shape or out.dtype != self._latest_frame.dtype:
                return False, None, self._frame_seq
            np.copyto(out, self._latest_frame)
            return True, self._latest_frame_time, self._frame_seq

    def release(self) -> None:
        self._stop_event.set()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2.0)
            self._reader_thread = None

        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.kill()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
        self._proc = None
        with self._frame_lock:
            self._latest_frame = None
            self._latest_frame_time = None
            self._frame_seq = 0


def read_frames_parallel(
    cameras: list[CSICamera],
) -> list[tuple[bool, np.ndarray | None, float | None]]:
    """Read the latest frame from each camera concurrently."""
    if not cameras:
        return []
    if len(cameras) == 1:
        return [cameras[0].read()]

    with ThreadPoolExecutor(max_workers=len(cameras)) as pool:
        return list(pool.map(lambda camera: camera.read(), cameras))
