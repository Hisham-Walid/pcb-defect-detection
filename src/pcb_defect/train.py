"""Train an Ultralytics YOLO detector on the converted DeepPCB dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from .io import environment_metadata, write_json
from .reproducibility import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"))
    parser.add_argument("--model", default="yolo11n.pt", help="Checkpoint or model YAML")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="For example: 0, cpu, or mps")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", default="yolo11n_deeppcb")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of the training split to use (useful for smoke tests)",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision (useful when FP16 training is unstable)",
    )
    parser.add_argument("--no-deterministic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    deterministic = not args.no_deterministic
    seed_everything(args.seed, deterministic=deterministic)
    metadata = {
        "command": "train",
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "environment": environment_metadata(),
    }
    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=deterministic,
        project=str(args.project.resolve()),
        name=args.name,
        patience=args.patience,
        fraction=args.fraction,
        amp=not args.no_amp,
        pretrained=True,
        plots=True,
        exist_ok=False,
    )
    write_json(Path(model.trainer.save_dir) / "run_metadata.json", metadata)


if __name__ == "__main__":
    main()

