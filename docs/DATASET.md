# Dataset card: DeepPCB

## Source

This project uses [DeepPCB](https://github.com/tangsanli5201/DeepPCB), introduced with
*Online PCB Defect Detector on a New PCB Defect Dataset*.

The upstream repository describes 1,500 aligned 640 × 640 tested/template image pairs:
1,000 in `trainval.txt` and 500 in `test.txt`. Tested images carry axis-aligned boxes for
six defect classes. The upstream authors state that the dataset is for research use only.
Do not redistribute the images in this repository; obtain them from the original source
and review its current terms before use.

## Classes and ID conversion

| DeepPCB ID | Upstream label | Project/YOLO label | YOLO ID |
|---:|---|---|---:|
| 1 | open | `open_circuit` | 0 |
| 2 | short | `short_circuit` | 1 |
| 3 | mousebite | `mouse_bite` | 2 |
| 4 | spur | `spur` | 3 |
| 5 | copper | `spurious_copper` | 4 |
| 6 | pin-hole | `missing_hole` | 5 |

The last rename aligns the project language with the portfolio description; no source class
is added or removed.

## Split policy

- The upstream 500-image test set stays untouched.
- The upstream 1,000-image train/validation set is shuffled with Python's seeded PRNG.
- With the defaults, 800 images are assigned to training and 200 to validation.
- `split_manifest.json` records every filename, the seed, and the split ratio.

This is an image-level random split, not a board-family/group-aware split. Visually related
crops may therefore appear across train and validation. Treat the official test set as the
primary held-out result and disclose this limitation.

## Known limitations

- Some defects were manually augmented by the dataset authors.
- The images are aligned, binarized industrial scans and do not represent every camera,
  illumination, board material, or production line.
- Results do not establish production readiness or safety.
- A detector trained only on DeepPCB should be validated on site-specific data before use.

