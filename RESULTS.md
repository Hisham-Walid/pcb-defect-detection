# Results

## Verified project status

| Item | Status |
|---|---|
| Dataset conversion code | Implemented; requires the upstream dataset |
| Training pipeline | Implemented; no full training run completed here |
| Evaluation pipeline | Implemented; no trained checkpoint evaluated here |
| Unit tests | 7/7 passed locally on Python 3.13.12; full training dependencies were not installed |
| Accuracy / mAP / F1 | **Not available** |

No performance figure is claimed. The numbers shown in the upstream DeepPCB README belong to
the dataset authors' method, not to this YOLO project.

After a real run, commit the generated `reports/evaluation.json` and add a row below without
rounding away important detail:

| Checkpoint | Split | Confidence | mAP@.50 | mAP@.50:.95 | Precision | Recall | F1@IoU.33 | Hardware |
|---|---|---:|---:|---:|---:|---:|---:|---|
| _pending_ | test | — | — | — | — | — | — | — |

