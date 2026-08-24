#!/usr/bin/env python3
"""Export YOLOv8n TensorRT FP16 engine with batch=2 for stereo inference.

Run on the Jetson with the project venv active:

    source /mnt/ssd/venv/bin/activate
    python phase2/export_yolo_engine.py

This overwrites /mnt/ssd/models/yolov8n.engine. Compilation typically takes
several minutes on the Orin Nano.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = Path("/mnt/ssd/models/yolov8n.pt")
ENGINE_PATH = Path("/mnt/ssd/models/yolov8n.engine")
BATCH_SIZE = 2
META_PATH = Path(f"{ENGINE_PATH}.meta.json")


def _write_engine_meta() -> None:
    try:
        import torch

        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    except Exception:
        device_name = "unknown"

    try:
        import tensorrt

        tensorrt_version = tensorrt.__version__
    except Exception:
        tensorrt_version = "unknown"

    try:
        import ultralytics

        ultralytics_version = ultralytics.__version__
    except Exception:
        ultralytics_version = "unknown"

    meta = {
        "device_name": device_name,
        "tensorrt_version": tensorrt_version,
        "ultralytics_version": ultralytics_version,
        "batch": BATCH_SIZE,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote engine metadata to {META_PATH}")


def main() -> int:
    if not WEIGHTS_PATH.is_file():
        print(f"Missing weights: {WEIGHTS_PATH}", file=sys.stderr)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed in the active environment", file=sys.stderr)
        return 1

    print(f"Exporting {WEIGHTS_PATH.name} -> TensorRT FP16 batch={BATCH_SIZE} ...")
    model = YOLO(str(WEIGHTS_PATH), task="detect")
    exported = Path(
        model.export(
            format="engine",
            half=True,
            batch=BATCH_SIZE,
            device=0,
            workspace=4,
        )
    )

    if exported.resolve() != ENGINE_PATH.resolve():
        ENGINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(exported), ENGINE_PATH)
        print(f"Moved engine to {ENGINE_PATH}")
    else:
        print(f"Engine written to {ENGINE_PATH}")

    _write_engine_meta()
    print("Done. Restart the dashboard to use fused stereo inference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
