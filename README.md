# AI-powered PCB defect detection

A reproducible computer-vision pipeline for detecting six printed-circuit-board defects with
Python, Ultralytics YOLO, OpenCV, and PyTorch.

> **Verified test result:** on the untouched 500-image official DeepPCB test split, the selected
> YOLO11n checkpoint measured **0.9707 mAP@.50**, **0.7116 mAP@.50:.95**, and **0.9214 micro
> F1** at confidence 0.25 / IoU 0.33. See [RESULTS.md](RESULTS.md) and
> [the JSON report](reports/evaluation.json) for the exact protocol and limitations.

## What it detects

`open_circuit`, `short_circuit`, `mouse_bite`, `spur`, `spurious_copper`, and `missing_hole`.
The project converts the original DeepPCB annotations into normalized YOLO detection labels,
preserves the official test set, and creates a seeded validation split.

## Demo

Held-out DeepPCB examples (dataset copyright and research-use terms remain with the upstream
authors):

![PCB detections showing five defect classes](docs/assets/demo/00041200_test_detected.jpg)

![PCB detections showing all six defect classes](docs/assets/demo/00041204_test_detected.jpg)

## Repository map

```text
.
├── app.py                         # Streamlit upload demo
├── configs/train.example.yaml     # Documented training defaults
├── docs/
│   ├── DATASET.md                 # provenance, split policy, limitations
│   └── MODEL_CARD.md              # intended use and evaluation policy
├── src/pcb_defect/
│   ├── dataset.py                 # DeepPCB → YOLO conversion
│   ├── train.py                   # seeded YOLO fine-tuning
│   ├── evaluate.py                # mAP + DeepPCB-style F1
│   ├── infer.py                   # image/video/webcam inference
│   └── metrics.py                 # class-aware one-to-one matching
└── tests/                         # conversion and metric unit tests
```

## Quick start

The commands below use Python 3.11. A CUDA-capable PyTorch installation is recommended for
training but is not required for conversion, tests, or CPU inference.

```bash
git clone https://github.com/Hisham-Walid/pcb-defect-detection.git
cd pcb-defect-detection
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the pinned project and development/demo extras:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev,demo]"
python -m unittest discover -s tests -v
```

The exact PyTorch wheel in `pyproject.toml` is portable and CPU-capable. If you need a specific
CUDA build, install the matching wheel from the official PyTorch selector, then install this
project with `pip install -e ".[dev,demo]" --no-deps` and install the remaining pinned packages.

## Get and prepare the public dataset

DeepPCB is hosted by its authors on GitHub. Their README describes 1,500 image pairs and limits
the data to research use. Review the upstream terms before downloading or publishing derivatives.
The images are deliberately excluded from this repository.

```bash
git clone https://github.com/tangsanli5201/DeepPCB.git data/raw/DeepPCB
pcb-prepare --source data/raw/DeepPCB --output data/processed --seed 42 --val-fraction 0.2
```

Expected default counts are 800 train, 200 validation, and the official 500 test images. The
converter fails loudly on missing lists, unmatched filenames, malformed rows, unknown classes,
invalid boxes, or unreadable images. It writes:

- `data/processed/data.yaml` for Ultralytics;
- `data/processed/split_manifest.json` with every assignment and the split seed;
- YOLO images/labels under `images/{train,val,test}` and `labels/{train,val,test}`.

The full provenance, class mapping, and leakage limitation are in
[docs/DATASET.md](docs/DATASET.md).

## Train

```bash
pcb-train \
  --data data/processed/data.yaml \
  --model yolo11n.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 8 \
  --device 0 \
  --seed 42 \
  --project runs/train \
  --name yolo11n_deeppcb_gpu \
  --patience 10 \
  --no-amp
```

The script seeds Python, NumPy, and PyTorch; requests deterministic PyTorch algorithms; disables
cuDNN benchmarking; and stores the CLI arguments, package versions, platform, and GPU name in
`run_metadata.json`. PyTorch does not guarantee identical results across releases, platforms,
or CPU/GPU devices, so the metadata is part of every result.

If GPU memory is limited, lower `--batch` to 4. The measured GTX 1650 run used `--no-amp`
because automatic mixed precision produced NaN training losses on that device. Other GPUs may
support AMP correctly. To use CPU explicitly, add `--device cpu`.

## Evaluate

Evaluate only after training, preferably once on the untouched test set:

```bash
pcb-evaluate \
  --weights runs/train/yolo11n_deeppcb_gpu/weights/best.pt \
  --data data/processed/data.yaml \
  --split test \
  --conf 0.25 \
  --iou 0.33 \
  --output reports/evaluation.json
```

The JSON report contains mAP@0.50, mAP@0.50:0.95, precision, recall, and micro F1 using class-aware
one-to-one matches at the DeepPCB paper's IoU 0.33 convention. The F1 depends on `--conf`; disclose
that threshold whenever sharing it. Do not copy the upstream paper's benchmark into this project's
results.

The measured official-test values are:

| Precision | Recall | mAP@.50 | mAP@.50:.95 | Micro F1@IoU.33 |
|---:|---:|---:|---:|---:|
| 0.9524 | 0.9265 | 0.9707 | 0.7116 | 0.9214 |

## Inference

```bash
pcb-infer \
  --weights runs/train/yolo11n_deeppcb/weights/best.pt \
  --source path/to/pcb_test.jpg \
  --conf 0.25 \
  --output runs/inference
```

The command saves annotated images and machine-readable `predictions.json`. `--source` also accepts
a directory, video, URL, or webcam index supported by Ultralytics.

## Demo

```bash
streamlit run app.py
```

Enter the path to a trained `best.pt`, upload an image, and inspect the original, annotated result,
class names, and confidences. The demo intentionally refuses to run without a real checkpoint.

## Quality checks

```bash
ruff check src tests
python -m unittest discover -s tests -v
```

GitHub Actions runs both checks on pushes and pull requests. The tests cover annotation conversion,
deterministic splitting, IoU, class-aware matching, duplicate detections, and empty predictions.

## Responsible portfolio use

This repository was developed with AI assistance. Before listing it on a CV or discussing it in an
interview, reproduce the setup, run the training/evaluation yourself, inspect failure cases, and be
ready to explain the data conversion, leakage risk, matching logic, and deployment limitations.
It is a research/learning system, not a production quality-control gate.

## References

- [DeepPCB dataset and original benchmark](https://github.com/tangsanli5201/DeepPCB)
- [Online PCB Defect Detector on a New PCB Defect Dataset](https://arxiv.org/abs/1902.06197)
- [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect/)
- [Ultralytics training mode](https://docs.ultralytics.com/modes/train/)
- [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## License

The project code is MIT-licensed. DeepPCB is external data with separate research-use terms; it is
not covered by this repository's MIT license.

