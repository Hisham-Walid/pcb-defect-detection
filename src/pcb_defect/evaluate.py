"""Evaluate a checkpoint with standard YOLO mAP and DeepPCB-style F1 at IoU 0.33."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from .io import environment_metadata, load_yolo_targets, write_json
from .metrics import Counts, match_detections
from .reproducibility import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.33)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    return parser.parse_args()


def _resolve_split(data_file: Path, split: str) -> Path:
    config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    root = Path(config.get("path", data_file.parent))
    if not root.is_absolute():
        root = (data_file.parent / root).resolve()
    return (root / config[split]).resolve()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    model = YOLO(str(args.weights))
    standard = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        plots=True,
    )

    image_dir = _resolve_split(args.data.resolve(), args.split)
    label_dir = image_dir.parent.parent / "labels" / image_dir.name
    total = Counts()
    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".png", ".jpeg"}
    )
    for image_path, result in zip(
        image_paths,
        model.predict(
            source=[str(path) for path in image_paths],
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            stream=True,
            verbose=False,
        ),
        strict=True,
    ):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV could not read {image_path}")
        height, width = image.shape[:2]
        targets = load_yolo_targets(label_dir / f"{image_path.stem}.txt", width, height)
        if result.boxes is None:
            predictions = np.empty((0, 6), dtype=float)
        else:
            predictions = result.boxes.data.detach().cpu().numpy()[:, :6]
        total += match_detections(predictions, targets, iou_threshold=args.iou)

    payload = {
        "checkpoint": str(args.weights.resolve()),
        "dataset": str(args.data.resolve()),
        "split": args.split,
        "images": len(image_paths),
        "confidence_threshold": args.conf,
        "deep_pcb_iou_threshold": args.iou,
        "standard_yolo": {
            "map50": float(standard.box.map50),
            "map50_95": float(standard.box.map),
            "precision": float(standard.box.mp),
            "recall": float(standard.box.mr),
        },
        "deep_pcb_style_micro": total.as_metrics(),
        "environment": environment_metadata(),
    }
    write_json(args.output, payload)
    print(args.output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

