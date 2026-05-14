# Experiments

This directory contains the exact training, evaluation, and visualization
commands used during the development of PointRefiner. Each subdirectory
corresponds to one experiment and contains a `commands.txt` file listing the
shell commands executed in order. They serve as a faithful reproduction record
rather than a polished script — every command in the paper trail can be traced
back to a numbered experiment here.

**Note on paths.** The commands use the directory layout of the training
server (`/DATA/andrei/vision/...`, `../yolo_coco/datasets/coco/images`,
`../box_refiner_alpha/data/lvis/...`). Adapt these prefixes to your local
data paths before running.

---

## Experiments that produced the paper results

These are the canonical runs whose checkpoints and result JSONs underlie
the numbers in the manuscript.

| Experiment | Purpose | Key output |
|---|---|---|
| [`exp11_base_bigbins_fixedctx768_m130`](exp11_base_bigbins_fixedctx768_m130/) | Trains the released **ScaleNet-Base** (78K params, 7 crop bins, fixed 768 px context window) | `lvis_scalenet_base_bigbins_ctx160_fixed768_m130/best.pt` |
| [`exp13_large_inference_aligned`](exp13_large_inference_aligned/) | **Best run.** Trains PointRefiner-Large with the `mix_gt_scalenet` curriculum and inference-alignment knobs (`--bin-recompute-after-jitter`, `--no-scalenet-center-jitter`). Yields the 57.7 % uniform / 62.3 % centered mIoU reported in the paper. | `lvis_point_large_roi256_gt2scalenet_bigbins_aligned/best.pt` |
| [`exp14_base_inference_aligned`](exp14_base_inference_aligned/) | Same recipe applied to the Base variant; yields PointRefiner-Base (50.6 % / 56.0 %). | `lvis_point_base_roi256_gt2scalenet_bigbins_aligned/best.pt` |
| [`exp15_paper_suite`](exp15_paper_suite/) | Full paper evaluation sweep on the released checkpoints. | `paper_results/pointrefiner_*` JSONs |
| [`exp16_sam_baselines`](exp16_sam_baselines/) | Evaluates SAM 1 ViT-B, SAM 2.1-Tiny/Large, MobileSAM, and EdgeSAM on the shared click list. | `paper_results/baseline_*.json` |
| [`exp17_clicklist_and_baselines`](exp17_clicklist_and_baselines/) | Generates `clicks_lvis_val_min10_seed0.json` and runs every baseline under the shared protocol. | `paper_results/clicks_lvis_val_min10_seed0.json` + baseline JSONs |
| [`exp18_remaining_paper_runs`](exp18_remaining_paper_runs/) | dt-max click-policy passes and remaining table cells. | `paper_results/*_dtmax.json` |
| [`exp19_remaining_baselines_and_ablations`](exp19_remaining_baselines_and_ablations/) | Ablations (no-CC, no-refine, fixed-crop) and EfficientSAM-Ti baseline. | `paper_results/ablate_*` |
| [`exp20_paper_remaining`](exp20_paper_remaining/) | Per-instance re-runs for the size breakdown (Table 4) and click-jitter robustness curves. | `paper_results/*_perinst.json`, `paper_results/jitter_*_5k.json` |
| [`exp21_grabcut_baseline`](exp21_grabcut_baseline/) | Classical GrabCut baseline (reported as context). | `paper_results/baseline_grabcut_*.json` |
| [`exp22_cpu_latency`](exp22_cpu_latency/) | 4-thread CPU latency measurements on a 5 K subset. | `paper_results/cpu_*_5k.json` |

---

## Early experiments (development history, did not make it into the paper)

These are kept as a record of what was tried before the final recipe converged.
Some of the architectural and data-handling decisions used in the final
PointRefiner-Large (the 7-bin ScaleNet, the bbox-sourced ScaleNet click
sampling, the `mix_gt_scalenet` curriculum, the `bin_recompute_after_jitter`
trick, the ROI-256 choice) are easier to understand against the contrast of
these earlier attempts.

| Experiment | What it tried | Lesson learned |
|---|---|---|
| [`exp01_tiny`](exp01_tiny/) | First end-to-end run: Tiny variant (~41 K params), GT-relative continuous crop scaling (no ScaleNet), 20 epochs | Reached ~50 % ROI mIoU but ~31 % paper-eval mIoU on full val. ROI mIoU is optimistic when crops are GT-derived; full-image mIoU is the metric that matters. |
| [`exp02_small`](exp02_small/) | Same recipe with the Small variant (~129 K params), 30 epochs | ROI mIoU climbed to ~55 %; paper-eval still in the low 30 s. Capacity helps ROI mIoU but the train/inference crop mismatch dominates. |
| [`exp03_tiny_edgeboost`](exp03_tiny_edgeboost/) | Tiny + higher edge-loss weight (0.5 vs 0.25), wider scale jitter | Boundary quality marginally better in visualizations, but no measurable mIoU gain. The standard `λ_edge = 0.25` was reverted to. |
| [`exp04_small_mixedcrop`](exp04_small_mixedcrop/) | Mix of global crops, fixed-size crops (256/384/512/768), and GT-relative crops | Paper-eval mIoU climbed to ~40 % on a 2 K subset — first real signal that fixed-crop exposure helps generalize to inference-time crop sizing. Motivated the discrete-bin direction. |
| [`exp05_tiny_fixedcrop`](exp05_tiny_fixedcrop/) | Tiny + 60 % fixed-512 crop training; tests a single fixed crop policy | Confirmed that a single fixed crop loses on objects much smaller or larger than 512 px; a learned scale predictor is needed. |
| [`exp06_base_baseline`](exp06_base_baseline/) | Base variant with the original GT-relative recipe (no fixed-bin curriculum) | Establishes a Base baseline; mIoU between Tiny and what later runs reach with bins. |
| [`exp07_scalenet_autocrop`](exp07_scalenet_autocrop/) | First ScaleNet prototype: tiny ScaleNet with 5 bins (256–1024), refiner trained on fixed bins | Paper-eval mIoU ~37 % (2 K subset). Showed the **decoupling** worked end-to-end, but the bin coverage was too narrow and the refiner had not been adapted to ScaleNet errors. |
| [`exp08_small_gt2scalenet`](exp08_small_gt2scalenet/) | First **GT→ScaleNet curriculum**: refiner sees GT-derived bins early, ScaleNet bins late | Paper-eval ~40 % (2 K). The curriculum was the key insight; subsequent experiments tune its details. |
| [`exp09_scalenet_bigbins_overcover`](exp09_scalenet_bigbins_overcover/) | Extends bin set to 7 bins up to 2048 px, switches ScaleNet click source from mask → bbox, target source from mask → bbox, margin 1.25 | First run with the final-style bin spec. Cleaner ScaleNet training, but the refiner was still Small; only modest paper-eval gain on the 2 K subset. |
| [`exp10_base_bigbins_overcover`](exp10_base_bigbins_overcover/) | Pairs `exp09`'s 7-bin ScaleNet-Small with a **Base refiner** | Paper-eval climbed to **46.5 %** on the full 187 K val — the strongest pre-Large result and the recipe template for the final paper run. |
| [`exp12_large_refiner_base_scalenet`](exp12_large_refiner_base_scalenet/) | First attempt at the Large refiner: ROI 320, heatmap σ = 12, 30 epochs, batch 48 | **Failed to surpass `exp10`** despite more capacity. Diagnosed as a train/inference crop-center mismatch (centre jitter at training but not at inference for ScaleNet bins). Fixed in `exp13` via `--bin-recompute-after-jitter` and `--no-scalenet-center-jitter`. |

A few patterns are worth noting:

- **The biggest single jump** in paper-eval mIoU came from moving to the 7-bin
  ScaleNet recipe (`exp10`, ~46.5 %), not from any capacity increase. This is
  what motivated the paper's framing: where the network looks is more
  consequential than the size of the network that segments.
- **Adding capacity without aligning train/inference behaviour failed.**
  `exp12` (Large refiner, ROI 320, naïve curriculum) was *worse* than
  `exp10` (Base refiner with the aligned recipe). The eventual Large win
  (`exp13`, 56.3 % uniform mIoU pre-ablation enhancements) required both
  the larger model and the inference-alignment knobs.
- **ROI 256 outperformed ROI 320** for the Large variant once the inference
  alignment was fixed; this is why the released checkpoint uses 256.

---

## Reading order if you want the full story

1. `exp01_tiny` → `exp02_small`: baseline GT-relative recipe and the ROI vs paper-eval mIoU gap.
2. `exp04_small_mixedcrop` → `exp05_tiny_fixedcrop`: first fixed-crop exposure and why a single fixed size fails.
3. `exp07_scalenet_autocrop`: the first ScaleNet prototype.
4. `exp08_small_gt2scalenet`: the GT→ScaleNet curriculum.
5. `exp09_scalenet_bigbins_overcover` → `exp10_base_bigbins_overcover`: arrival at the 7-bin recipe.
6. `exp12_large_refiner_base_scalenet`: the failed Large attempt that motivated the inference-alignment knobs.
7. `exp11_base_bigbins_fixedctx768_m130` + `exp13_large_inference_aligned`: **the canonical paper checkpoints.**
8. `exp14`–`exp22`: paper-table sweeps, baselines, ablations, latency.
