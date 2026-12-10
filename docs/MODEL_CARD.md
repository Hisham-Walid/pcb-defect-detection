# Model card

## Model

YOLO11n initialized from Ultralytics pretrained weights and fine-tuned at 640 px on the six
DeepPCB classes. The measured run used 800 training images, 200 validation images, 50 epochs,
batch 8, seed 42, and FP32 training on an NVIDIA GeForce GTX 1650.

## Intended use

Research, learning, and portfolio demonstration of PCB visual inspection. It may help flag
candidate defect regions for human review.

## Out of scope

Do not use this project as the sole quality gate for manufacturing, safety-critical decisions,
or claims about unseen production environments. It is not a substitute for calibrated
inspection hardware and site-specific validation.

## Evaluation

`pcb-evaluate` reports:

- YOLO mAP@0.50 and mAP@0.50:0.95;
- aggregate precision and recall from Ultralytics;
- micro precision, recall, and F1 at IoU 0.33, matching DeepPCB's documented threshold.

The custom F1 is confidence-threshold dependent. Always report the confidence threshold,
checkpoint, data split, package versions, and hardware alongside it.

## Measured performance

On the untouched 500-image official test split, the selected checkpoint measured precision
0.9524, recall 0.9265, mAP@.50 0.9707, and mAP@.50:.95 0.7116. At confidence 0.25 and the
DeepPCB IoU 0.33 convention, class-aware micro F1 was 0.9214. See `RESULTS.md` and the committed
JSON report for the full evidence and limitations.

