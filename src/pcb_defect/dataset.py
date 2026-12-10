"""Convert the research-only DeepPCB dataset to Ultralytics YOLO format."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml

from .constants import CLASS_NAMES, DEEPCB_TO_YOLO


@dataclass(frozen=True)
class Sample:
    image: Path
    annotation: Path


def parse_annotation(path: Path, width: int, height: int) -> list[str]:
    """Convert DeepPCB x1,y1,x2,y2,class rows into normalized YOLO rows."""
    rows: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        fields = raw.replace(",", " ").split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 values, found {len(fields)}")
        x1, y1, x2, y2 = map(float, fields[:4])
        source_id = int(fields[4])
        if source_id not in DEEPCB_TO_YOLO:
            raise ValueError(f"{path}:{line_number}: unsupported class ID {source_id}")
        x1, x2 = sorted((max(0.0, x1), min(float(width), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(height), y2)))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"{path}:{line_number}: invalid box {(x1, y1, x2, y2)}")
        xc = ((x1 + x2) / 2.0) / width
        yc = ((y1 + y2) / 2.0) / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        rows.append(
            f"{DEEPCB_TO_YOLO[source_id]} {xc:.8f} {yc:.8f} "
            f"{box_width:.8f} {box_height:.8f}"
        )
    return rows


def discover_samples(data_root: Path) -> dict[str, Sample]:
    """Find tested images and their same-stem annotations recursively."""
    samples: dict[str, Sample] = {}
    for image in sorted(data_root.rglob("*_test.jpg")):
        annotation = image.with_name(image.name.replace("_test.jpg", ".txt"))
        if not annotation.exists():
            annotation = (
                image.parent.parent
                / f"{image.parent.name}_not"
                / image.name.replace("_test.jpg", ".txt")
            )
        if not annotation.exists():
            annotation = image.with_suffix(".txt")
        if annotation.exists():
            samples[image.stem] = Sample(image=image, annotation=annotation)
    if not samples:
        raise FileNotFoundError(f"No '*_test.jpg' images with annotations found under {data_root}")
    return samples


def _read_official_ids(list_path: Path, samples: dict[str, Sample]) -> list[str]:
    if not list_path.exists():
        return []
    resolved: list[str] = []
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        token = Path(raw.strip().replace("\\", "/")).stem
        if not token:
            continue
        candidates = (token, f"{token}_test", token.replace("_temp", "_test"))
        match = next((candidate for candidate in candidates if candidate in samples), None)
        if match is None:
            raise KeyError(f"Could not match '{raw}' from {list_path} to a tested image")
        resolved.append(match)
    return resolved


def build_splits(
    data_root: Path, samples: dict[str, Sample], val_fraction: float, seed: int
) -> dict[str, list[str]]:
    """Preserve DeepPCB test set and deterministically split its trainval set."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    trainval = _read_official_ids(data_root / "trainval.txt", samples)
    test = _read_official_ids(data_root / "test.txt", samples)
    if not trainval or not test:
        raise FileNotFoundError("Expected DeepPCB trainval.txt and test.txt under the data root")
    shuffled = list(trainval)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_fraction))
    return {"train": shuffled[val_count:], "val": shuffled[:val_count], "test": test}


def prepare_dataset(
    source: Path, destination: Path, val_fraction: float = 0.2, seed: int = 42
) -> dict[str, int]:
    """Create a deterministic YOLO dataset and return split counts."""
    data_root = source / "PCBData" if (source / "PCBData").is_dir() else source
    samples = discover_samples(data_root)
    splits = build_splits(data_root, samples, val_fraction, seed)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "source": "https://github.com/tangsanli5201/DeepPCB",
        "seed": seed,
        "validation_fraction_of_trainval": val_fraction,
        "splits": {},
    }
    for split, sample_ids in splits.items():
        image_dir = destination / "images" / split
        label_dir = destination / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        split_manifest: list[str] = []
        for sample_id in sample_ids:
            sample = samples[sample_id]
            image = cv2.imread(str(sample.image), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"OpenCV could not read {sample.image}")
            height, width = image.shape[:2]
            output_name = f"{sample_id}.jpg"
            shutil.copy2(sample.image, image_dir / output_name)
            label_rows = parse_annotation(sample.annotation, width, height)
            (label_dir / f"{sample_id}.txt").write_text(
                "\n".join(label_rows) + ("\n" if label_rows else ""), encoding="utf-8"
            )
            split_manifest.append(output_name)
        manifest["splits"][split] = split_manifest  # type: ignore[index]

    config = {
        "path": str(destination.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    (destination / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (destination / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {split: len(ids) for split, ids in splits.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="DeepPCB clone or PCBData")
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = prepare_dataset(args.source, args.output, args.val_fraction, args.seed)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

