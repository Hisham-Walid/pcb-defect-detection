import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from pcb_defect.dataset import Sample, build_splits, parse_annotation, prepare_dataset


class DatasetTests(unittest.TestCase):
    def test_parse_annotation_converts_deeppcb_to_normalized_yolo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            annotation = Path(directory) / "sample.txt"
            annotation.write_text("64,128,192,256,6\n", encoding="utf-8")

            rows = parse_annotation(annotation, width=640, height=640)

            self.assertEqual(
                rows, ["5 0.20000000 0.30000000 0.20000000 0.20000000"]
            )

    def test_parse_annotation_rejects_unknown_class(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            annotation = Path(directory) / "sample.txt"
            annotation.write_text("0 0 10 10 7\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "unsupported class ID"):
                parse_annotation(annotation, width=100, height=100)

    def test_build_splits_is_deterministic_and_preserves_test_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_ids = [f"image_{index}_test" for index in range(12)]
            samples = {
                sample_id: Sample(root / f"{sample_id}.jpg", root / f"image_{index}.txt")
                for index, sample_id in enumerate(sample_ids)
            }
            (root / "trainval.txt").write_text(
                "\n".join(f"image_{index}" for index in range(10)), encoding="utf-8"
            )
            (root / "test.txt").write_text("image_10\nimage_11\n", encoding="utf-8")

            first = build_splits(root, samples, val_fraction=0.2, seed=42)
            second = build_splits(root, samples, val_fraction=0.2, seed=42)

            self.assertEqual(first, second)
            self.assertEqual(len(first["train"]), 8)
            self.assertEqual(len(first["val"]), 2)
            self.assertEqual(first["test"], ["image_10_test", "image_11_test"])
            self.assertFalse(set(first["train"]) & set(first["val"]))

    def test_prepare_dataset_writes_complete_yolo_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "DeepPCB" / "PCBData"
            group_root = source / "group00000"
            group = group_root / "00000"
            annotation_group = group_root / "00000_not"
            group.mkdir(parents=True)
            annotation_group.mkdir(parents=True)
            for index in range(5):
                cv2.imwrite(
                    str(group / f"image_{index}_test.jpg"),
                    np.zeros((100, 200, 3), dtype=np.uint8),
                )
                (annotation_group / f"image_{index}.txt").write_text(
                    "20,10,60,30,1\n", encoding="utf-8"
                )
            (source / "trainval.txt").write_text(
                "\n".join(
                    f"group00000/00000/image_{index}.jpg "
                    f"group00000/00000_not/image_{index}.txt"
                    for index in range(4)
                ),
                encoding="utf-8",
            )
            (source / "test.txt").write_text(
                "group00000/00000/image_4.jpg group00000/00000_not/image_4.txt\n",
                encoding="utf-8",
            )
            output = root / "processed"

            counts = prepare_dataset(root / "DeepPCB", output, val_fraction=0.25, seed=7)

            self.assertEqual(counts, {"train": 3, "val": 1, "test": 1})
            config = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
            self.assertEqual(config["names"][0], "open_circuit")
            labels = list((output / "labels" / "test").glob("*.txt"))
            self.assertEqual(len(labels), 1)
            self.assertEqual(
                labels[0].read_text(encoding="utf-8"),
                "0 0.20000000 0.20000000 0.20000000 0.20000000\n",
            )


if __name__ == "__main__":
    unittest.main()

