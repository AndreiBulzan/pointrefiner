#!/usr/bin/env python3
"""Per-object-size breakdown of segmentation IoU results.

Buckets instances by ground-truth bounding box area using the COCO convention:
  small  : area < 32^2  = 1024
  medium : 1024 <= area < 96^2 = 9216
  large  : area >= 9216

Reads per-instance IoU lists from *_perinst.json files produced by
paper_eval.py / baseline_eval_sam.py with --save-per-instance.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ---- Configuration --------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent  # paper_results/
PROJECT_DIR = BASE_DIR.parent               # point_refiner/

ANNOTATIONS = PROJECT_DIR / ".." / "box_refiner_alpha" / "data" / "lvis" / "lvis_v1_val.json"
CLICK_LIST  = BASE_DIR / "clicks_lvis_val_min10_seed0.json"

# Map of display_name -> result JSON filename (with _perinst suffix)
METHODS = {
    "PointRefiner-L (no ref.)": "pointrefiner_large_uniform_norefine_perinst.json",
    "EfficientSAM-Ti":           "baseline_effsam_vitt_uniform_perinst.json",
    "PointRefiner-B":           "pointrefiner_base_uniform_perinst.json",
    "SAM 2.1 Tiny":             "baseline_sam2_tiny_uniform_perinst.json",
    "MobileSAM":                "baseline_mobilesam_uniform_perinst.json",
    "EdgeSAM":                  "baseline_edgesam_uniform_perinst.json",
    "SAM ViT-B":                "baseline_sam1_vitb_uniform_perinst.json",
    "SAM 2.1 Large":            "baseline_sam2_large_uniform_perinst.json",
}

# COCO area thresholds
SMALL_MAX = 32 ** 2   # 1024
MEDIUM_MAX = 96 ** 2  # 9216

def area_bucket(area: float) -> str:
    if area < SMALL_MAX:
        return "small"
    elif area < MEDIUM_MAX:
        return "medium"
    else:
        return "large"


def main() -> None:
    # 1. Load LVIS annotations -- build ann_id -> bbox area map
    print("Loading LVIS annotations ...", flush=True)
    with open(ANNOTATIONS) as f:
        lvis = json.load(f)

    ann_area: Dict[int, float] = {}
    for ann in lvis["annotations"]:
        # LVIS bbox is [x, y, w, h] (COCO format)
        x, y, w, h = ann["bbox"]
        ann_area[ann["id"]] = w * h

    print("  {} annotations loaded".format(len(ann_area)))

    # 2. Load click list -- gives the ordered ann_ids used during evaluation
    print("Loading click list ...", flush=True)
    with open(CLICK_LIST) as f:
        clicks = json.load(f)
    click_items = clicks["items"]
    ann_ids = [item["ann_id"] for item in click_items]
    print("  {} click items".format(len(ann_ids)))

    # Pre-compute per-item area bucket
    item_buckets = [area_bucket(ann_area.get(aid, 0.0)) for aid in ann_ids]

    # Count instances per bucket
    bucket_counts: Dict[str, int] = defaultdict(int)
    for b in item_buckets:
        bucket_counts[b] += 1

    print("\nInstances per bucket:")
    for bname in ["small", "medium", "large"]:
        print("  {}: {}".format(bname, bucket_counts[bname]))
    print()

    # 3. Load per-instance IoUs and compute per-bucket mean
    results: Dict[str, Dict[str, Tuple[float, int]]] = {}  # method -> bucket -> (mean_iou, count)

    for method_name, fname in METHODS.items():
        path = BASE_DIR / fname
        if not path.exists():
            print("WARNING: {} not found, skipping {}".format(fname, method_name))
            continue

        with open(path) as f:
            data = json.load(f)

        ious = data.get("ious")
        if ious is None:
            print("WARNING: {} has no ious key, skipping {}".format(fname, method_name))
            continue

        if len(ious) != len(ann_ids):
            print("WARNING: {} has {} ious but click list has {} items".format(
                fname, len(ious), len(ann_ids)))

        # Group IoUs by bucket
        bucket_sums: Dict[str, float] = defaultdict(float)
        bucket_ns: Dict[str, int] = defaultdict(int)

        for iou_val, bucket in zip(ious, item_buckets):
            bucket_sums[bucket] += iou_val
            bucket_ns[bucket] += 1

        method_result: Dict[str, Tuple[float, int]] = {}
        for bname in ["small", "medium", "large"]:
            n = bucket_ns[bname]
            mean = bucket_sums[bname] / max(1, n)
            method_result[bname] = (mean, n)

        # Also compute overall
        overall = sum(ious) / max(1, len(ious))
        method_result["all"] = (overall, len(ious))
        results[method_name] = method_result

    # 4. Print results table
    if not results:
        print("ERROR: No per-instance result files found. Run rerun_with_perinst.sh first.")
        sys.exit(1)

    buckets = ["small", "medium", "large", "all"]
    header_labels = {
        "small": "Small (<32^2)",
        "medium": "Medium (<96^2)",
        "large": "Large (>=96^2)",
        "all": "All",
    }

    # Pretty table
    col_w = 18
    method_w = 30
    print("=" * (method_w + col_w * len(buckets) + 4))
    print("{:<{mw}} ".format("Method", mw=method_w), end="")
    for b in buckets:
        print("{:>{cw}} ".format(header_labels[b], cw=col_w), end="")
    print()

    # Counts row
    print("{:<{mw}} ".format("(count)", mw=method_w), end="")
    for b in buckets:
        c = bucket_counts.get(b, sum(bucket_counts.values()) if b == "all" else 0)
        if b == "all":
            c = sum(bucket_counts.values())
        print("{:>{cw}} ".format("n={}".format(c), cw=col_w), end="")
    print()

    print("-" * (method_w + col_w * len(buckets) + 4))

    for method_name in METHODS:
        if method_name not in results:
            continue
        r = results[method_name]
        print("{:<{mw}} ".format(method_name, mw=method_w), end="")
        for b in buckets:
            mean_iou, n = r.get(b, (0.0, 0))
            print("{:>{cw}} ".format("{:.2f}".format(mean_iou * 100), cw=col_w), end="")
        print()

    print("=" * (method_w + col_w * len(buckets) + 4))

    # Also print LaTeX-friendly version
    print("\n\nLaTeX table rows:")
    print("% Method & Small & Medium & Large & All \\\\")
    for method_name in METHODS:
        if method_name not in results:
            continue
        r = results[method_name]
        vals = []
        for b in buckets:
            mean_iou, n = r.get(b, (0.0, 0))
            vals.append("{:.1f}".format(mean_iou * 100))
        print("{} & {} \\\\".format(method_name, " & ".join(vals)))


if __name__ == "__main__":
    main()
