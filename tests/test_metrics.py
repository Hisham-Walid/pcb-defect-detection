import unittest

import numpy as np

from pcb_defect.metrics import Counts, box_iou, match_detections


class MetricsTests(unittest.TestCase):
    def test_box_iou(self) -> None:
        actual = box_iou(
            np.array([0, 0, 10, 10], dtype=float),
            np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=float),
        )
        self.assertEqual(actual[0], 1.0)
        self.assertAlmostEqual(actual[1], 25 / 175)

    def test_matching_is_class_aware_and_one_to_one(self) -> None:
        targets = np.array([[0, 0, 10, 10, 0], [20, 20, 30, 30, 1]], dtype=float)
        predictions = np.array(
            [
                [0, 0, 10, 10, 0.90, 0],
                [0, 0, 10, 10, 0.80, 0],
                [20, 20, 30, 30, 0.70, 0],
            ],
            dtype=float,
        )

        counts = match_detections(predictions, targets, iou_threshold=0.33)

        self.assertEqual(counts, Counts(true_positive=1, false_positive=2, false_negative=1))
        self.assertAlmostEqual(counts.as_metrics()["f1"], 0.4)

    def test_empty_predictions_count_false_negatives(self) -> None:
        counts = match_detections(np.empty((0, 6)), np.array([[0, 0, 1, 1, 0]]))
        self.assertEqual(counts, Counts(false_negative=1))


if __name__ == "__main__":
    unittest.main()

