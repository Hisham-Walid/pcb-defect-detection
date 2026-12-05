"""Detection metrics used by the DeepPCB-style evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Counts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            self.true_positive + other.true_positive,
            self.false_positive + other.false_positive,
            self.false_negative + other.false_negative,
        )

    def as_metrics(self) -> dict[str, float | int]:
        precision_denominator = self.true_positive + self.false_positive
        recall_denominator = self.true_positive + self.false_negative
        precision = self.true_positive / precision_denominator if precision_denominator else 0.0
        recall = self.true_positive / recall_denominator if recall_denominator else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Calculate IoU between one xyxy box and an array of xyxy boxes."""
    if boxes.size == 0:
        return np.empty((0,), dtype=float)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0.0, None), axis=1)
    box_area = np.prod(np.clip(box[2:] - box[:2], 0.0, None))
    boxes_area = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0.0, None), axis=1)
    union = box_area + boxes_area - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def match_detections(
    predictions: np.ndarray, targets: np.ndarray, iou_threshold: float = 0.33
) -> Counts:
    """Greedily match confidence-sorted [x1,y1,x2,y2,conf,class] predictions."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")
    predictions = np.asarray(predictions, dtype=float).reshape((-1, 6))
    targets = np.asarray(targets, dtype=float).reshape((-1, 5))
    predictions = predictions[np.argsort(-predictions[:, 4])] if len(predictions) else predictions
    matched: set[int] = set()
    true_positive = 0
    for prediction in predictions:
        candidates = np.flatnonzero(targets[:, 4] == prediction[5])
        candidates = np.asarray([index for index in candidates if index not in matched], dtype=int)
        if not len(candidates):
            continue
        ious = box_iou(prediction[:4], targets[candidates, :4])
        best_position = int(np.argmax(ious))
        if ious[best_position] >= iou_threshold:
            matched.add(int(candidates[best_position]))
            true_positive += 1
    return Counts(
        true_positive=true_positive,
        false_positive=len(predictions) - true_positive,
        false_negative=len(targets) - true_positive,
    )

