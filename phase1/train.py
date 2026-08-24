#!/usr/bin/env python3
"""Train MappingMLP on Phase 1 sweep CSV data."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from phase1.log import CSV_COLUMNS, SWEEP_ROOT  # noqa: E402
from phase2.mlp_model import MappingMLP  # noqa: E402

DEFAULT_MODEL_PATH = Path("/mnt/ssd/models/mapping_model.pt")
TRAINING_SUMMARY_PATH = Path("/mnt/ssd/models/training_summary.json")
SYNTHETIC_SESSION_ROOT = SWEEP_ROOT / "_synthetic"


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 200
    lr: float = 1e-3
    val_fraction: float = 0.2  # used only for val_mode="random"
    batch_size: int = 64
    seed: int = 42
    hidden_size: int = 32
    num_hidden: int = 2
    weight_decay: float = 1e-4
    # "spatial" = checkerboard holdout on galvo grid (measures interpolation)
    # "random" = shuffled row split (legacy / synthetic)
    val_mode: str = "spatial"


@dataclass
class LoadedDataset:
    features: np.ndarray
    targets: np.ndarray
    row_count: int
    usable_count: int
    csv_path: Path
    sample_indices: np.ndarray | None = None


def _parse_float(value: str) -> float | None:
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_training_csv(csv_path: Path) -> LoadedDataset:
    """Load fully-detected rows from a Phase 1 samples.csv file."""
    features: list[list[float]] = []
    targets: list[list[float]] = []
    sample_indices: list[int] = []
    row_count = 0

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} has no header row")
        missing = [col for col in CSV_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"{csv_path} missing columns: {', '.join(missing)}")

        for row in reader:
            row_count += 1
            if row.get("detected_cam0") != "1" or row.get("detected_cam1") != "1":
                continue

            gx = _parse_float(row["gx"])
            gy = _parse_float(row["gy"])
            x1 = _parse_float(row["x1"])
            y1 = _parse_float(row["y1"])
            x2 = _parse_float(row["x2"])
            y2 = _parse_float(row["y2"])
            if None in (gx, gy, x1, y1, x2, y2):
                continue

            features.append([x1, y1, x2, y2])
            targets.append([gx, gy])
            idx = _parse_float(row.get("index", ""))
            sample_indices.append(int(idx) if idx is not None else len(sample_indices))

    if not features:
        raise ValueError(f"{csv_path} has no fully-detected training rows")

    return LoadedDataset(
        features=np.asarray(features, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        row_count=row_count,
        usable_count=len(features),
        csv_path=csv_path,
        sample_indices=np.asarray(sample_indices, dtype=np.int64),
    )


def synthetic_mapping(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Known forward map for synthetic validation (non-trivial but learnable)."""
    gx = 0.55 * x1 + 0.35 * x2 + 0.10 * y1 - 0.20
    gy = 0.15 * x1 + 0.45 * y1 + 0.40 * y2 + 0.10
    return gx, gy


def generate_synthetic_csv(
    *,
    output_dir: Path,
    sample_count: int = 500,
    noise_std: float = 0.01,
    seed: int = 42,
) -> Path:
    """Write a valid samples.csv with a known (x1,y1,x2,y2) → (gx,gy) mapping."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "samples.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for index in range(sample_count):
            x1 = rng.uniform(0.05, 0.95)
            y1 = rng.uniform(0.05, 0.95)
            x2 = rng.uniform(0.05, 0.95)
            y2 = rng.uniform(0.05, 0.95)
            if noise_std > 0:
                x1 = min(1.0, max(0.0, x1 + rng.gauss(0, noise_std)))
                y1 = min(1.0, max(0.0, y1 + rng.gauss(0, noise_std)))
                x2 = min(1.0, max(0.0, x2 + rng.gauss(0, noise_std)))
                y2 = min(1.0, max(0.0, y2 + rng.gauss(0, noise_std)))

            gx, gy = synthetic_mapping(x1, y1, x2, y2)
            writer.writerow(
                [
                    index,
                    f"{gx:.6f}",
                    f"{gy:.6f}",
                    f"{x1:.6f}",
                    f"{y1:.6f}",
                    f"{x2:.6f}",
                    f"{y2:.6f}",
                    1,
                    1,
                    datetime.now(timezone.utc).isoformat(),
                ]
            )

    session = {
        "session_id": output_dir.name,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "galvo_mode": "synthetic",
        "config": {"sample_count": sample_count, "noise_std": noise_std, "seed": seed},
        "root": str(output_dir),
    }
    (output_dir / "session.json").write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
    summary = {
        "session_id": output_dir.name,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": sample_count,
        "fully_detected_count": sample_count,
        "csv": str(csv_path),
        "synthetic": True,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return csv_path


def _split_dataset_random(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(features)
    indices = np.arange(count)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(count * val_fraction)))
    if count - val_count < 1:
        val_count = max(1, count // 5)

    val_idx = indices[:val_count]
    train_idx = indices[val_count:]
    if len(train_idx) == 0:
        train_idx = val_idx
        val_idx = indices[:1]

    return (
        features[train_idx],
        targets[train_idx],
        features[val_idx],
        targets[val_idx],
    )


def _grid_indices_from_targets(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map continuous (gx, gy) onto integer grid indices via unique sorted values."""
    gx = np.round(targets[:, 0].astype(np.float64), 6)
    gy = np.round(targets[:, 1].astype(np.float64), 6)
    uniq_x = np.unique(gx)
    uniq_y = np.unique(gy)
    ix = np.searchsorted(uniq_x, gx)
    iy = np.searchsorted(uniq_y, gy)
    return ix, iy


def _split_dataset_spatial(
    features: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Checkerboard holdout: train on (ix+iy) even, validate on odd.

    Nearby random splits overestimate accuracy because adjacent grid points
    are highly correlated. Holding out every other cell measures interpolation.
    """
    ix, iy = _grid_indices_from_targets(targets)
    val_mask = ((ix + iy) % 2) == 1
    train_mask = ~val_mask

    # Degenerate grids (tiny / all one parity): fall back to alternating rows.
    if not np.any(val_mask) or not np.any(train_mask):
        val_mask = (np.arange(len(features)) % 2) == 1
        train_mask = ~val_mask
    if not np.any(train_mask):
        train_mask[0] = True
        val_mask[0] = False
    if not np.any(val_mask):
        val_mask[-1] = True
        train_mask[-1] = False

    return (
        features[train_mask],
        targets[train_mask],
        features[val_mask],
        targets[val_mask],
    )


def _split_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    val_fraction: float,
    seed: int,
    val_mode: str = "spatial",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if val_mode == "random":
        return _split_dataset_random(
            features, targets, val_fraction=val_fraction, seed=seed
        )
    return _split_dataset_spatial(features, targets)


def _mae(predictions: np.ndarray, targets: np.ndarray) -> tuple[float, float, float]:
    errors = np.abs(predictions - targets)
    mae_gx = float(errors[:, 0].mean())
    mae_gy = float(errors[:, 1].mean())
    mae_total = float(errors.mean())
    return mae_gx, mae_gy, mae_total


def _validation_cases() -> list[dict[str, float]]:
    cases: list[dict[str, float]] = []
    for x1, y1, x2, y2 in (
        (0.25, 0.75, 0.30, 0.70),
        (0.50, 0.50, 0.50, 0.50),
        (0.80, 0.20, 0.75, 0.25),
    ):
        gx, gy = synthetic_mapping(x1, y1, x2, y2)
        cases.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "expected_gx": gx,
                "expected_gy": gy,
            }
        )
    return cases


def train_model(
    dataset: LoadedDataset,
    *,
    config: TrainConfig,
    model_path: Path = DEFAULT_MODEL_PATH,
    summary_path: Path = TRAINING_SUMMARY_PATH,
    source: str = "csv",
) -> dict:
    """Train MappingMLP and write weights + training_summary.json."""
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Synthetic data has no real galvo grid — random split is the right check.
    val_mode = "random" if source == "synthetic" else config.val_mode

    x_train, y_train, x_val, y_val = _split_dataset(
        dataset.features,
        dataset.targets,
        val_fraction=config.val_fraction,
        seed=config.seed,
        val_mode=val_mode,
    )

    model = MappingMLP(
        hidden_size=config.hidden_size,
        num_hidden=config.num_hidden,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.MSELoss()

    x_train_t = torch.tensor(x_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    x_val_t = torch.tensor(x_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    train_count = len(x_train_t)
    final_train_loss = 0.0
    final_val_loss = 0.0

    for epoch in range(config.epochs):
        model.train()
        permutation = torch.randperm(train_count, device=device)
        epoch_loss = 0.0
        batches = 0

        for start in range(0, train_count, config.batch_size):
            batch_idx = permutation[start : start + config.batch_size]
            batch_x = x_train_t[batch_idx]
            batch_y = y_train_t[batch_idx]

            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            batches += 1

        final_train_loss = epoch_loss / max(batches, 1)

        model.eval()
        with torch.no_grad():
            final_val_loss = float(criterion(model(x_val_t), y_val_t).item())

    model.eval()
    with torch.no_grad():
        val_preds = model(x_val_t).cpu().numpy()
    mae_gx, mae_gy, mae_total = _mae(val_preds, y_val)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))

    summary = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "csv_path": str(dataset.csv_path),
        "model_path": str(model_path),
        "device": str(device),
        "config": asdict(config),
        "val_mode_used": val_mode,
        "architecture": {
            "hidden_size": config.hidden_size,
            "num_hidden": config.num_hidden,
            "param_count": sum(p.numel() for p in model.parameters()),
        },
        "row_count": dataset.row_count,
        "usable_count": dataset.usable_count,
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "val_mae_gx": mae_gx,
        "val_mae_gy": mae_gy,
        "val_mae_total": mae_total,
    }
    if source == "synthetic":
        summary["validation_cases"] = _validation_cases()

    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_synthetic_self_test(
    *,
    sample_count: int = 400,
    epochs: int = 300,
    val_loss_threshold: float = 0.01,
) -> dict:
    """Generate synthetic CSV, train, and assert validation loss is low."""
    session_dir = SYNTHETIC_SESSION_ROOT / "self_test"
    csv_path = generate_synthetic_csv(output_dir=session_dir, sample_count=sample_count)
    dataset = load_training_csv(csv_path)
    summary = train_model(
        dataset,
        config=TrainConfig(epochs=epochs),
        source="synthetic",
    )
    if summary["final_val_loss"] > val_loss_threshold:
        raise AssertionError(
            f"synthetic val loss {summary['final_val_loss']:.6f} exceeds {val_loss_threshold}"
        )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MappingMLP on Phase 1 sweep CSV")
    parser.add_argument(
        "--csv",
        type=Path,
        help="Path to samples.csv (default: latest sweep session, skipped with --synthetic)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic CSV and train on it (for validation without hardware data)",
    )
    parser.add_argument("--samples", type=int, default=500, help="Synthetic sample count")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-hidden", type=int, default=2)
    parser.add_argument(
        "--val-mode",
        choices=("spatial", "random"),
        default="spatial",
        help="spatial=checkerboard galvo holdout; random=shuffled rows",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic generate→train→assert pipeline and exit",
    )
    return parser.parse_args()


def _find_latest_csv() -> Path | None:
    if not SWEEP_ROOT.is_dir():
        return None
    candidates = sorted(SWEEP_ROOT.glob("*/samples.csv"), reverse=True)
    for path in candidates:
        if "_synthetic" in path.parts:
            continue
        return path
    return None


def main() -> int:
    args = _parse_args()

    if args.self_test:
        summary = run_synthetic_self_test()
        print(
            f"Self-test passed — val_loss={summary['final_val_loss']:.6f}, "
            f"val_mae={summary['val_mae_total']:.6f}"
        )
        print(f"Model: {summary['model_path']}")
        return 0

    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        seed=args.seed,
        hidden_size=args.hidden_size,
        num_hidden=args.num_hidden,
        val_mode=args.val_mode,
    )

    if args.synthetic:
        session_dir = SYNTHETIC_SESSION_ROOT / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        csv_path = generate_synthetic_csv(output_dir=session_dir, sample_count=args.samples, seed=args.seed)
        source = "synthetic"
        print(f"Generated synthetic CSV: {csv_path}")
    else:
        csv_path = args.csv or _find_latest_csv()
        if csv_path is None:
            print(
                "No sweep CSV found under /mnt/ssd/data/sweeps/. "
                "Run a sweep first or use --synthetic for validation.",
                file=sys.stderr,
            )
            return 1
        source = "csv"
        print(f"Training on: {csv_path}")

    dataset = load_training_csv(csv_path)
    print(
        f"Loaded {dataset.usable_count}/{dataset.row_count} usable rows "
        f"from {dataset.csv_path}"
    )

    summary = train_model(
        dataset,
        config=config,
        model_path=args.output,
        source=source,
    )

    print(
        f"Done — train_loss={summary['final_train_loss']:.6f}, "
        f"val_loss={summary['final_val_loss']:.6f}, "
        f"val_mae_gx={summary['val_mae_gx']:.6f}, "
        f"val_mae_gy={summary['val_mae_gy']:.6f}"
    )
    print(f"Model saved: {summary['model_path']}")
    print(f"Summary: {TRAINING_SUMMARY_PATH}")
    if source == "synthetic":
        print("Open the dashboard MLP panel → Reload model → Run validation to confirm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
