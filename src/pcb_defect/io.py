"""Input/output helpers for labels and experiment metadata."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import torch
import ultralytics


def load_yolo_targets(label_path: Path, width: int, height: int) -> np.ndarray:
    """Load normalized YOLO labels as pixel xyxy boxes plus class ID."""
    targets: list[list[float]] = []
    if not label_path.exists():
        return np.empty((0, 5), dtype=float)
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        class_id, xc, yc, box_width, box_height = map(float, raw.split())
        x1 = (xc - box_width / 2) * width
        y1 = (yc - box_height / 2) * height
        x2 = (xc + box_width / 2) * width
        y2 = (yc + box_height / 2) * height
        targets.append([x1, y1, x2, y2, class_id])
    return np.asarray(targets, dtype=float).reshape((-1, 5))


def environment_metadata() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

