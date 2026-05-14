# PointRefiner

**Sub-Million Parameter Point-Prompted Instance Segmentation**

<p align="center">
  <img src="assets/pipeline.png" alt="PointRefiner pipeline" width="100%">
</p>

PointRefiner is a class-agnostic, edge-friendly **one-click → mask + box** segmenter
designed for instant pre-annotation. It pairs a tiny depthwise-separable U-Net
(893K parameters) with **ScaleNet**, a 78K-parameter classifier that picks the
appropriate crop scale from a low-resolution context window — together a complete
two-component system at **971K parameters / 3.9 MB**.

On LVIS v1 val (187,447 instances, single click per instance), PointRefiner-Large
reaches **57.7% mIoU** under uniform clicks and **62.3% mIoU** under centered
clicks — matching the strongest sub-10M baseline (EfficientSAM-Ti, 58.2% / 61.2%
at 10.2M parameters) at one-eleventh its size, and approaching SAM 2.1-Tiny
(60.2% / 63.6% at 39.0M) at one-fortieth.

---

## Table of contents

- [Headline results](#headline-results)
- [Installation](#installation)
- [Quickstart: single-image inference](#quickstart-single-image-inference)
- [Reproducing the paper results](#reproducing-the-paper-results)
- [Training](#training)
- [Repository layout](#repository-layout)
- [Pretrained weights and evaluation artifacts](#pretrained-weights-and-evaluation-artifacts)
- [Citation](#citation)
- [License](#license)

---

## Headline results

LVIS v1 val, 187,447 instances, shared single-click protocol. Full tables and
ablations are in the paper.

| Method | Params | Size | Uniform mIoU | Centered mIoU |
|---|---:|---:|---:|---:|
| SAM 2.1-Large    | 224.4M | 897.8 MB | **62.8** | **65.8** |
| SAM 1 ViT-B      |  93.7M | 374.9 MB | 61.5 | 64.4 |
| SAM 2.1-Tiny     |  39.0M | 155.9 MB | 60.2 | 63.6 |
| EfficientSAM-Ti  |  10.2M |  40.9 MB | 58.2 | 61.2 |
| MobileSAM        |  10.1M |  40.5 MB | 52.3 | 55.4 |
| EdgeSAM          |   9.6M |  38.3 MB | 53.4 | 56.4 |
| **PointRefiner-Base (ours)**  | **0.43M** | **1.7 MB** | 50.6 | 56.0 |
| **PointRefiner-Large (ours)** | **0.97M** | **3.9 MB** | **57.7** | **62.3** |

On small objects (COCO area definition, < 32² px) PointRefiner-Large reaches
**59.2% mIoU**, exceeding SAM 2.1-Large by 5.0 points despite a 230× smaller
model — evidence that the ROI-resolution allocation gives a real architectural
advantage at small object scales.

---

## Installation

PointRefiner is a plain PyTorch project with no custom CUDA kernels.

```bash
git clone https://github.com/AndreiBulzan/pointrefiner.git
cd pointrefiner
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.1, CUDA 12.1 on a Linux server with an
NVIDIA H200 NVL GPU. CPU inference also works out of the box.

---

## Quickstart: single-image inference

The released checkpoints live in [`weights/`](weights/) (5.2 MB total).
Run a single prediction from an image + (x, y) click:

```bash
python predict.py \
  --ckpt weights/pointrefiner_large.pt \
  --scalenet-ckpt weights/scalenet_base.pt \
  --image path/to/image.jpg \
  --click 532 410 \
  --out-dir out
```

The output directory will contain `mask.png` (binary mask at full image
resolution), `overlay.png` (mask + bounding box drawn on the input), and
`pred.json` (click coordinates, predicted box, simplified mask contour, and
the crop scale ScaleNet selected). CPU works out of the box — add
`--device cpu` if you don't have a GPU available.

For a UI where you click and see results interactively (uses OpenCV trackbars
for threshold and crop side):

```bash
python click_demo.py \
  --ckpt weights/pointrefiner_large.pt \
  --scalenet-ckpt weights/scalenet_base.pt \
  --images-dir path/to/coco/images \
  --split val2017 --shuffle --seed 0
```

---

## Reproducing the paper results

Every reported number in the paper has a corresponding command in
`experiments/<expN_*>/commands.txt`. The two most important ones:

**1. Single-click LVIS evaluation (full val, 187,447 instances).**
This reproduces the main results table.

```bash
python paper_eval.py \
  --ckpt weights/pointrefiner_large.pt \
  --scalenet-ckpt weights/scalenet_base.pt \
  --images-dir path/to/coco/images \
  --annotations path/to/lvis_v1_val.json \
  --min-box-size 10 \
  --click-policy uniform \
  --thr 0.50 \
  --batch-size 64 \
  --device cuda \
  --out-json paper_results/pointrefiner_large_uniform.json
```

Re-run with `--click-policy dt_max` for the centered-click setting.

**2. SAM-family baselines under the same protocol.**
Same click list, identical filtering, same output format. See
`experiments/exp16_sam_baselines/commands.txt` and
`experiments/exp17_clicklist_and_baselines/commands.txt`.

```bash
python baseline_eval_sam.py \
  --backend sam2 --variant tiny \
  --click-list paper_results/clicks_lvis_val_min10_seed0.json \
  --images-dir path/to/coco/images \
  --annotations path/to/lvis_v1_val.json \
  --out-json paper_results/baseline_sam2_tiny_uniform.json
```

**Shared click list.** `paper_results/clicks_lvis_val_min10_seed0.json` contains
the deterministic single-click positions used for every method in the paper.
This file is the foundation of the reproducibility protocol — using it
guarantees that all methods see identical (instance, click) pairs.

**Ablations and analyses.** All result JSONs in `paper_results/` reproduce
the corresponding rows in the paper tables. `paper_results/size_breakdown.py`
generates the per-size-bucket table (small / medium / large) from any set of
per-instance JSONs.

---

## Training

Train ScaleNet first (10 epochs), then PointRefiner with the GT→ScaleNet
curriculum (40 epochs). The exact commands used for the released
checkpoints are in `experiments/exp11_*` (ScaleNet) and
`experiments/exp13_*` (refiner).

```bash
# Stage 1 — ScaleNet (≈ 10 hours on a single H200)
python train_scalenet.py \
  --images-dir path/to/coco/images \
  --annotations path/to/lvis_v1_train.json \
  --val-images-dir path/to/coco/images \
  --val-annotations path/to/lvis_v1_val.json \
  --variant base \
  --bins 256,384,512,768,1024,1536,2048 \
  --ctx-roi-size 160 --ctx-crop-mode fixed --ctx-crop-side 768 \
  --click-source bbox --click-policy uniform --target-from bbox \
  --size-margin 1.30 \
  --epochs 10 --batch-size 256 --lr 0.002 --weight-decay 0.0001 \
  --amp --device cuda \
  --output-dir runs --exp-name lvis_scalenet_base_bigbins_ctx160_fixed768_m130

# Stage 2 — PointRefiner with curriculum (≈ 36 hours on a single H200)
python train.py \
  --images-dir path/to/coco/images \
  --annotations path/to/lvis_v1_train.json \
  --val-images-dir path/to/coco/images \
  --val-annotations path/to/lvis_v1_val.json \
  --variant large --roi-size 256 \
  --crop-strategy mix_gt_scalenet \
  --fixed-crop-sides 256,384,512,768,1024,1536,2048 \
  --bin-margin 1.30 \
  --gt-prob-start 1.0 --gt-prob-end 0.0 \
  --scalenet-ckpt runs/lvis_scalenet_base_bigbins_ctx160_fixed768_m130/best.pt \
  --center-jitter 0.10 --bin-recompute-after-jitter --no-scalenet-center-jitter \
  --epochs 40 --batch-size 64 --lr 0.002 --weight-decay 0.0001 \
  --amp --device cuda \
  --loss-mask 1.0 --loss-edge 0.25 --loss-box 0.25 \
  --output-dir runs --exp-name lvis_point_large_roi256_gt2scalenet_bigbins_aligned
```

**Data.** Training uses LVIS v1 annotations on top of COCO 2017 images. Download
COCO 2017 from <https://cocodataset.org> and LVIS v1 annotations from
<https://www.lvisdataset.org>. No images are redistributed in this repository.

**Variants.** Tiny / Small / Base / Large of the refiner (~41K / 129K / 351K /
893K parameters) and Tiny / Small / Base of ScaleNet (~9K / 29K / 78K) are
implemented through the `--variant` flag in both training scripts. The released
checkpoints are refiner Large + ScaleNet Base.

---

## Repository layout

```
.
├── README.md                     ← you are here
├── LICENSE
├── requirements.txt
├── assets/
│   ├── pipeline.png              ← system pipeline figure
│   └── architecture.png          ← refiner architecture figure
├── weights/                      ← released paper checkpoints (5.2 MB total)
│   ├── README.md
│   ├── pointrefiner_large.pt     ← PointRefiner-Large refiner (3.6 MB)
│   ├── pointrefiner_base.pt      ← PointRefiner-Base refiner (1.4 MB)
│   └── scalenet_base.pt          ← ScaleNet-Base classifier (338 KB)
├── point_refiner/                ← Python package
│   ├── __init__.py
│   ├── data.py                   ← LVIS dataset + ROI crop sampling
│   ├── scalenet_data.py          ← ScaleNet dataset (bbox-sampled clicks)
│   ├── model.py                  ← Depthwise-separable U-Net
│   ├── scalenet.py               ← Crop-bin classifier
│   ├── losses.py                 ← BCE+Dice mask, edge, smooth-L1 box
│   ├── metrics.py
│   └── viz.py
├── train.py                      ← refiner training (uses pretrained ScaleNet)
├── train_scalenet.py             ← ScaleNet training
├── paper_eval.py                 ← canonical LVIS single-click evaluation
├── paper_eval_v2.py              ← v2 inference recipe (hflip TTA, top-2 fallback, selective refine)
├── baseline_eval_sam.py          ← evaluates SAM-family baselines on the same protocol
├── baseline_eval_grabcut.py      ← classical GrabCut baseline
├── sweep_paper_eval.py           ← threshold sweep on a subset
├── eval.py                       ← lightweight ROI-space evaluation (training-time)
├── eval_scalenet.py              ← ScaleNet classification accuracy on val
├── predict.py                    ← single-image inference helper
├── click_demo.py                 ← interactive click demo
├── viz_lvis.py                   ← offline LVIS visualizations
├── paper_results/                ← all result JSONs, click list, analysis scripts
│   ├── clicks_lvis_val_min10_seed0.json   ← shared click list (REPRODUCIBILITY ANCHOR)
│   ├── pointrefiner_large_uniform.json
│   ├── baseline_sam2_tiny_uniform.json
│   ├── … (all per-method, per-policy JSONs)
│   ├── make_click_list.py
│   ├── make_table_from_jsons.py
│   ├── size_breakdown.py
│   ├── RESULTS_SUMMARY.md
│   └── results_table.md
└── experiments/                  ← exact commands used per experiment
    ├── exp11_base_bigbins_fixedctx768_m130/commands.txt
    ├── exp13_large_inference_aligned/commands.txt      ← BEST RUN
    ├── exp14_base_inference_aligned/commands.txt
    ├── exp15_paper_suite/commands.txt
    ├── exp16_sam_baselines/commands.txt
    ├── exp17_clicklist_and_baselines/commands.txt
    ├── exp18_remaining_paper_runs/commands.txt
    ├── exp19_remaining_baselines_and_ablations/commands.txt
    ├── exp20_paper_remaining/commands.txt
    ├── exp21_grabcut_baseline/commands.txt
    └── exp22_cpu_latency/commands.txt
```

---

## Pretrained weights and evaluation artifacts

The three canonical paper checkpoints ship directly in the repository under
[`weights/`](weights/) (5.2 MB total, see [`weights/README.md`](weights/README.md)
for a per-file description):

| File | Params | Size | Description |
|---|---:|---:|---|
| `weights/pointrefiner_large.pt` | 893K | 3.6 MB | PointRefiner-Large refiner (paper headline) |
| `weights/pointrefiner_base.pt`  | 351K | 1.4 MB | PointRefiner-Base refiner (smaller variant) |
| `weights/scalenet_base.pt`      |  78K | 338 KB | ScaleNet-Base classifier (used by both refiners) |

Full per-instance evaluation JSONs (the per-sample IoU arrays, ~7 MB each)
and the smaller-variant ScaleNet checkpoints used in the development-history
experiments are archived on Zenodo:

> **DOI:** [10.5281/zenodo.20181122](https://doi.org/10.5281/zenodo.20181122)

The Zenodo record contains the full per-instance IoU arrays for every method
in the main results table (PointRefiner-Base/Large, SAM 1 ViT-B,
SAM 2.1-Tiny/Large, MobileSAM, EdgeSAM, EfficientSAM-Ti) plus the auxiliary
ScaleNet checkpoints referenced in [`experiments/README.md`](experiments/README.md).

---

## Citation

If you use PointRefiner, the protocol, or the click list in your work, please
cite the repository for now (this entry will be replaced with the journal
reference once the paper is published):

```bibtex
@misc{bulzan2026pointrefiner,
  title  = {PointRefiner: Sub-Million Parameter Point-Prompted Instance Segmentation},
  author = {Bulzan, Andrei-{\c{S}}tefan and Cern{\u{a}}zanu-Gl{\u{a}}van, Cosmin},
  year   = {2026},
  howpublished = {GitHub repository},
  url    = {https://github.com/AndreiBulzan/pointrefiner}
}
```

---

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)).

PointRefiner is trained on LVIS v1 annotations on top of COCO 2017 images.
Both datasets are subject to their original licenses; we redistribute neither.
The shared click list (`paper_results/clicks_lvis_val_min10_seed0.json`)
references LVIS annotation IDs and is released under the same MIT license,
but its use is conditioned on accepting the LVIS and COCO terms.
