# Results

## Verified project status

| Item | Status |
|---|---|
| Dataset conversion | Completed: 800 train / 200 validation / 500 official test images |
| Training | Completed: YOLO11n, 50 epochs, 640 px, batch 8, seed 42 |
| Evaluation | Completed once on the untouched 500-image official test split |
| Demo | Two annotated held-out examples covering all six classes |
| Tests | Passing locally; GitHub Actions verifies tests and lint on every push |

## Held-out test results

Measured with `runs/train/yolo11n_deeppcb_gpu/weights/best.pt` on the official DeepPCB test
split. The complete machine-readable report is in [`reports/evaluation.json`](reports/evaluation.json).

| Images | Confidence | mAP@.50 | mAP@.50:.95 | Precision | Recall | Micro F1@IoU.33 |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.25 | 0.9707 | 0.7116 | 0.9524 | 0.9265 | 0.9214 |

The DeepPCB-style micro calculation counted 3,031 true positives, 408 false positives, and
109 false negatives. Its precision was 0.8814 and recall was 0.9653. This F1 uses class-aware,
one-to-one matching at IoU 0.33 and therefore must always be reported with the 0.25 confidence
threshold.

## Model selection and environment

The selected checkpoint was epoch 41. On the 200-image validation split it measured precision
0.9742, recall 0.9539, mAP@.50 0.9822, and mAP@.50:.95 0.7550. The test split was not used for
checkpoint selection.

- Python 3.11.18
- PyTorch 2.5.1+cu121
- Ultralytics 8.3.40
- NVIDIA GeForce GTX 1650 (4 GB)
- Windows 10.0.26300
- automatic mixed precision disabled because FP16 training produced NaN losses on this GPU

The run was scheduled for 50 epochs with patience 10 and completed all 50. It resumed from the
epoch-13 `last.pt` checkpoint after the training process was interrupted; optimizer state and the
original run configuration were restored by Ultralytics.

These measurements apply only to this split and environment. They do not establish production
readiness, performance on other PCB families, or robustness to different cameras and lighting.

