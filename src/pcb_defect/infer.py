"""Run YOLO inference on an image, directory, video, or webcam."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--source", required=True, help="Image, directory, video, URL, or webcam index"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/inference"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    records: list[dict[str, object]] = []
    for index, result in enumerate(
        model.predict(
            source=source,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            stream=True,
        )
    ):
        plotted = result.plot()
        source_name = Path(result.path).stem if result.path else f"frame_{index:06d}"
        output_image = args.output / f"{source_name}_detected.jpg"
        cv2.imwrite(str(output_image), plotted)
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": result.names[class_id],
                        "confidence": float(box.conf.item()),
                        "xyxy": [float(value) for value in box.xyxy[0].tolist()],
                    }
                )
        records.append(
            {
                "source": Path(result.path).name if result.path else source_name,
                "output": output_image.as_posix(),
                "detections": detections,
            }
        )
    (args.output / "predictions.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

