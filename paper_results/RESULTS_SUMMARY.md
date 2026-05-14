# Results summary (project history)

## Canonical evaluation protocol
- Dataset: LVIS v1 val (`../box_refiner_alpha/data/lvis/lvis_v1_val.json`)
- Image root: COCO images (`../yolo_coco/datasets/coco/images`)
- Filter: `min_box_size=10` (GT bbox w/h >= 10px)
- Evaluation set: shared click list `paper_results/clicks_lvis_val_min10_seed0.json` with 187,447 instances
- Metrics: full-image mask IoU, Success@{0.5,0.75,0.9}, box IoU (box from predicted mask)

## Main results (LVIS val, 187,447 instances)
| Method | Params | Click | mean_iou | S@0.5 | S@0.75 | S@0.9 | mean_box_iou | Output |
|---|---:|---|---:|---:|---:|---:|---:|---|
| PointRefiner-Base + ScaleNet-Base | 428,892 | uniform | 0.506 | 0.512 | 0.300 | 0.115 | 0.514 | `paper_results/pointrefiner_base_uniform.json` |
| PointRefiner-Base + ScaleNet-Base | 428,892 | dt_max | 0.560 | 0.590 | 0.338 | 0.129 | 0.546 | `paper_results/pointrefiner_base_dtmax.json` |
| PointRefiner-Large + ScaleNet-Base | 970,618 | uniform | 0.563 | 0.588 | 0.376 | 0.168 | 0.570 | `paper_results/pointrefiner_large_uniform.json` |
| PointRefiner-Large + ScaleNet-Base | 970,618 | dt_max | 0.610 | 0.659 | 0.419 | 0.184 | 0.601 | `paper_results/pointrefiner_large_dtmax.json` |
| PointRefiner-Large (no auto_refine) | 970,618 | uniform | 0.577 | 0.608 | 0.390 | 0.174 | 0.586 | `paper_results/ablate_large_norefine.json` |
| PointRefiner-Large (no CC filter) | 970,618 | uniform | 0.559 | 0.582 | 0.368 | 0.161 | 0.559 | `paper_results/ablate_large_nocc.json` |
| SAM1 ViT-B | 93,735,472 | uniform | 0.615 | 0.663 | 0.496 | 0.250 | 0.615 | `paper_results/baseline_sam1_vitb_uniform.json` |
| SAM1 ViT-B | 93,735,472 | dt_max | 0.644 | 0.701 | 0.509 | 0.253 | 0.631 | `paper_results/baseline_sam1_vitb_dtmax.json` |
| SAM2.1 Tiny | 38,962,498 | uniform | 0.602 | 0.649 | 0.467 | 0.215 | 0.606 | `paper_results/baseline_sam2_tiny_uniform.json` |
| SAM2.1 Tiny | 38,962,498 | dt_max | 0.636 | 0.695 | 0.493 | 0.223 | 0.629 | `paper_results/baseline_sam2_tiny_dtmax.json` |
| SAM2.1 Large | 224,446,642 | uniform | 0.628 | 0.680 | 0.530 | 0.272 | 0.637 | `paper_results/baseline_sam2_large_uniform.json` |
| SAM2.1 Large | 224,446,642 | dt_max | 0.658 | 0.719 | 0.556 | 0.280 | 0.658 | `paper_results/baseline_sam2_large_dtmax.json` |
| MobileSAM (vit_t) | 10,130,092 | uniform | 0.523 | 0.545 | 0.365 | 0.158 | 0.529 | `paper_results/baseline_mobilesam_uniform.json` |
| MobileSAM (vit_t) | 10,130,092 | dt_max | 0.554 | 0.584 | 0.377 | 0.160 | 0.547 | `paper_results/baseline_mobilesam_dtmax.json` |
| EdgeSAM | 9,582,112 | uniform | 0.534 | 0.564 | 0.387 | 0.168 | 0.536 | `paper_results/baseline_edgesam_uniform.json` |
| EdgeSAM | 9,582,112 | dt_max | 0.564 | 0.604 | 0.399 | 0.167 | 0.552 | `paper_results/baseline_edgesam_dtmax.json` |

## Key takeaways
- PointRefiner-Large reaches ~0.56 mIoU on uniform clicks and ~0.61 on SAM-style dt_max clicks, while staying <1M refiner params (+~78k ScaleNet).
- PointRefiner-Base crosses 0.50 mIoU on uniform clicks (good “edge Pareto” size point).
- SAM2.1 Tiny/Large are higher on absolute mIoU, but are ~40M / ~224M params; this supports a strong accuracy-vs-size narrative.
- Auto-refine is not strictly necessary here: the “no-auto-refine” ablation performs slightly better than the 2-stage auto-refine setting used in the uniform run.
- Connected-component postprocess helps slightly (no-CC drops vs default).

## Quick comparison highlights (uniform clicks)
- vs MobileSAM (10.1M params): PointRefiner-Large is +0.040 mIoU (0.563 vs 0.523) at ~10× smaller model size.
- vs SAM2.1 Tiny (39.0M params): PointRefiner-Large is −0.039 mIoU (0.563 vs 0.602) at ~40× smaller model size.

## Timing note
`sec_total/sec_per_sample` include image decode + CPU pre/post + any system contention; use `sec_forward_per_sample` (+ `sec_scalenet_forward_per_sample`) for “model compute” latency.

## Earlier project history (ROI-mIoU and early paper_eval)
These are from `paper_results/chat_saved_results_2026-01-06.jsonl` (ROI mIoU is *not* directly comparable to paper_eval).

- ROI val mIoU: `runs/lvis_point_tiny` = 0.496
- ROI val mIoU: `runs/lvis_point_small` = 0.547
- paper_eval: mean_iou=0.309 ckpt=`runs/lvis_point_small/best.pt` (samples=244645)
- paper_eval: mean_iou=0.372 ckpt=`runs/lvis_point_small_fixedbins/best.pt` (samples=2000)
- paper_eval: mean_iou=0.395 ckpt=`runs/lvis_point_small_mixedcrop/best.pt` (samples=2000)
- paper_eval: mean_iou=0.405 ckpt=`runs/lvis_point_small_gt2scalenet/best.pt` (samples=2000)
- paper_eval: mean_iou=0.467 ckpt=`runs/lvis_point_base_gt2scalenet_bigbins/best.pt` (samples=2000)
- paper_eval: mean_iou=0.465 ckpt=`runs/lvis_point_base_gt2scalenet_bigbins/best.pt` (samples=244645)
- paper_eval: mean_iou=0.563 ckpt=`runs/lvis_point_large_roi256_gt2scalenet_bigbins_aligned/best.pt` (samples=187447)
