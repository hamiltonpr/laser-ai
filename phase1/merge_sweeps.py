#!/usr/bin/env python3
"""Merge Phase 1 samples.csv files for multi-range MLP training.

Keeps the standard CSV schema (no distance column). Stereo parallax in
(x1,y1,x2,y2) is the depth signal for a single 4→2 MappingMLP.

Example (20 / 25 / 30 cm experiment):

  python phase1/merge_sweeps.py \\
    --csv /mnt/ssd/data/sweeps/range_20cm/samples.csv \\
    --csv /mnt/ssd/data/sweeps/range_25cm/samples.csv \\
    --csv /mnt/ssd/data/sweeps/range_30cm/samples.csv \\
    --out /mnt/ssd/data/sweeps/merged_20_25_30 \\
    --tag 20cm --tag 25cm --tag 30cm

  python phase1/train.py --csv /mnt/ssd/data/sweeps/merged_20_25_30/samples.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from phase1.log import CSV_COLUMNS, SWEEP_ROOT  # noqa: E402


def merge_csvs(
    csv_paths: list[Path],
    out_dir: Path,
    *,
    tags: list[str] | None = None,
) -> tuple[Path, dict]:
    """Concat fully-detected rows from multiple samples.csv files.

    Reindexes ``index`` 0..N-1. Writes ``samples.csv`` + ``session.json``.
    """
    if not csv_paths:
        raise ValueError("need at least one --csv")
    if tags is not None and len(tags) != len(csv_paths):
        raise ValueError("--tag count must match --csv count (or omit --tag)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "samples.csv"
    sources: list[dict] = []
    total_in = 0
    total_usable = 0

    with out_csv.open("w", newline="", encoding="utf-8") as out_handle:
        writer = csv.DictWriter(out_handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        next_index = 0

        for i, csv_path in enumerate(csv_paths):
            csv_path = csv_path.resolve()
            if not csv_path.is_file():
                raise FileNotFoundError(csv_path)
            tag = tags[i] if tags else csv_path.parent.name
            usable = 0
            rows_in = 0
            with csv_path.open(newline="", encoding="utf-8") as in_handle:
                reader = csv.DictReader(in_handle)
                if reader.fieldnames is None:
                    raise ValueError(f"{csv_path} has no header")
                missing = [c for c in CSV_COLUMNS if c not in reader.fieldnames]
                if missing:
                    raise ValueError(f"{csv_path} missing columns: {', '.join(missing)}")
                for row in reader:
                    rows_in += 1
                    if row.get("detected_cam0") != "1" or row.get("detected_cam1") != "1":
                        continue
                    out_row = {col: row.get(col, "") for col in CSV_COLUMNS}
                    out_row["index"] = str(next_index)
                    writer.writerow(out_row)
                    next_index += 1
                    usable += 1
            total_in += rows_in
            total_usable += usable
            sources.append(
                {
                    "path": str(csv_path),
                    "tag": tag,
                    "rows_in": rows_in,
                    "usable": usable,
                }
            )

    if total_usable == 0:
        raise ValueError("merged CSV has no fully-detected rows")

    meta = {
        "session_id": out_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": "merged_sweeps",
        "sources": sources,
        "rows_in": total_in,
        "usable": total_usable,
        "samples_csv": str(out_csv),
        "note": (
            "4→2 MLP merge — no distance column; stereo parallax encodes range. "
            "Train with: python phase1/train.py --csv <samples.csv>"
        ),
    }
    (out_dir / "session.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return out_csv, meta


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Phase 1 samples.csv files for multi-range training"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        action="append",
        dest="csvs",
        required=True,
        help="Path to a samples.csv (repeat for each range)",
    )
    parser.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=None,
        help="Optional label per --csv (e.g. 20cm); repeat in same order",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SWEEP_ROOT / "merged_20_25_30",
        help="Output session directory (default: /mnt/ssd/data/sweeps/merged_20_25_30)",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    out_csv, meta = merge_csvs(args.csvs, args.out, tags=args.tags)
    print(f"Merged {len(meta['sources'])} CSVs → {out_csv}")
    print(f"Usable rows: {meta['usable']} (from {meta['rows_in']} input rows)")
    for src in meta["sources"]:
        print(f"  [{src['tag']}] {src['usable']}/{src['rows_in']}  {src['path']}")
    print(f"Next: python phase1/train.py --csv {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
