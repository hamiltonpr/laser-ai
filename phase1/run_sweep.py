#!/usr/bin/env python3
"""Run a Phase 1 galvo grid sweep (mock galvo until hardware arrives)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dashboard.camera import CSICamera, read_frames_parallel  # noqa: E402
from phase1.galvo import create_galvo  # noqa: E402
from phase1.sweep import SweepConfig, SweepProgress, SweepRunner  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 galvo grid sweep")
    parser.add_argument(
        "--helios",
        action="store_true",
        help="Use Helios DAC (not yet implemented; default is mock galvo)",
    )
    parser.add_argument(
        "--no-cameras",
        action="store_true",
        help="Skip camera open; log galvo positions without frames",
    )
    parser.add_argument("--steps-x", type=int, default=25)
    parser.add_argument("--steps-y", type=int, default=25)
    parser.add_argument("--x-min", type=float, default=-1.0)
    parser.add_argument("--x-max", type=float, default=1.0)
    parser.add_argument("--y-min", type=float, default=-1.0)
    parser.add_argument("--y-max", type=float, default=1.0)
    parser.add_argument("--settle-ms", type=int, default=50)
    parser.add_argument("--capture-delay-ms", type=int, default=100)
    parser.add_argument("--save-images", action="store_true", help="Save per-point camera PNGs")
    parser.add_argument("--tag", default="cli", help="Session directory tag")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    use_mock = not args.helios

    config = SweepConfig(
        x_min=args.x_min,
        x_max=args.x_max,
        y_min=args.y_min,
        y_max=args.y_max,
        steps_x=args.steps_x,
        steps_y=args.steps_y,
        settle_ms=args.settle_ms,
        capture_delay_ms=args.capture_delay_ms,
        save_images=args.save_images,
    )

    galvo = create_galvo(mock=use_mock)
    galvo_mode = "mock" if use_mock else "helios"

    cameras: list[CSICamera] = []
    if not args.no_cameras:
        cameras = [CSICamera(0), CSICamera(1)]
        opened = [camera.open() for camera in cameras]
        if not any(opened):
            print(
                "Warning: no cameras opened — sweep will log galvo positions without frames",
                file=sys.stderr,
            )

    def read_frames():
        if not cameras or not any(camera.is_open for camera in cameras):
            return []
        open_cameras = [camera for camera in cameras if camera.is_open]
        results = read_frames_parallel(open_cameras)
        frames: list[tuple[int, object]] = []
        for camera, (ok, frame, _captured_at) in zip(open_cameras, results):
            if ok and frame is not None:
                frames.append((camera.sensor_id, frame))
        return frames

    def on_progress(progress: SweepProgress) -> None:
        det = "both" if progress.detected_cam0 and progress.detected_cam1 else "partial/none"
        print(
            f"[{progress.index}/{progress.total}] "
            f"gx={progress.gx:+.3f} gy={progress.gy:+.3f} detection={det}",
            flush=True,
        )

    runner = SweepRunner(
        config,
        galvo,
        read_frames,
        session_tag=args.tag,
        galvo_mode=galvo_mode,
        on_progress=on_progress,
    )

    print(
        f"Starting sweep: {config.steps_x}x{config.steps_y} grid, "
        f"galvo={galvo_mode}, points={config.total_points()}",
        flush=True,
    )
    try:
        summary = runner.run()
    finally:
        galvo.close()
        for camera in cameras:
            camera.release()

    print(f"Done — {summary['sample_count']} samples, {summary['fully_detected_count']} fully detected")
    print(f"CSV: {summary['csv']}")
    if summary.get("stopped_early"):
        print("Sweep stopped early.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
