# Model card

## Intended model

YOLO11n initialized from Ultralytics pretrained weights and fine-tuned at 640 px on the six
DeepPCB classes. The checkpoint is intentionally not committed because no verified training
run has been completed in this repository yet.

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

## Current status

No trained checkpoint and no measured accuracy are included. See `RESULTS.md`.

