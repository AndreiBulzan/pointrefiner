# Saved results (chat_saved_results_2026-01-06.jsonl)

| mean_iou | s@0.5 | s@0.75 | s@0.9 | mean_box_iou | variant | roi | thr | refine | keep_cc | min_box | samples | ms/sample | ckpt | scalenet |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.563 | 0.588 | 0.376 | 0.169 | 0.570 | large | 256 | 0.50 | True | True | 10 | 187447 | 10.18 | runs/lvis_point_large_roi256_gt2scalenet_bigbins_aligned/best.pt | runs/lvis_scalenet_base_bigbins_ctx160_fixed768_m130/best.pt |
| 0.467 | 0.465 | 0.264 | 0.085 | 0.478 | base | 256 | 0.50 | True | True | 0 | 2000 | 20.60 | runs/lvis_point_base_gt2scalenet_bigbins/best.pt | runs/lvis_scalenet_small_bigbins2x/best.pt |
| 0.405 | 0.367 | 0.183 | 0.057 | 0.398 | small | 256 | 0.50 | True | True | 0 | 2000 | 15.89 | runs/lvis_point_small_gt2scalenet/best.pt | runs/lvis_scalenet_tiny/best.pt |
| 0.395 | 0.364 | 0.171 | 0.055 | 0.392 | small | 256 | 0.50 | True | False | 0 | 2000 | 617.70 | runs/lvis_point_small_mixedcrop/best.pt |  |
| 0.372 | 0.321 | 0.140 | 0.035 | 0.376 | small | 256 | 0.50 | True | False | 0 | 2000 | 756.71 | runs/lvis_point_small_fixedbins/best.pt | runs/lvis_scalenet_tiny/best.pt |
| 0.309 | 0.270 | 0.133 | 0.046 | 0.292 | small | 256 | 0.50 | True | False | 0 | 244645 | 8.03 | runs/lvis_point_small/best.pt |  |
