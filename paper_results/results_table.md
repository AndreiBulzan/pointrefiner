# Results table

| mean_iou | s@0.5 | s@0.75 | s@0.9 | box_iou | params | model | baseline | policy | thr | refine | samples | ms_total | ms_fwd | ms_scale/enc/dec | file |
|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 0.658 | 0.719 | 0.556 | 0.280 | 0.658 | 224446642 | sam2 | sam2 | dt_max |  | 0 | 187447 | 13.15 | 0.00 | 10.99 | paper_results/baseline_sam2_large_dtmax.json |
| 0.644 | 0.701 | 0.509 | 0.253 | 0.631 | 93735472 | segment_anything:vit_b | segment_anything:vit_b | dt_max |  | 0 | 187447 | 10.42 | 0.00 | 8.46 | paper_results/baseline_sam1_vitb_dtmax.json |
| 0.636 | 0.695 | 0.493 | 0.223 | 0.629 | 38962498 | sam2 | sam2 | dt_max |  | 0 | 187447 | 7.16 | 0.00 | 5.05 | paper_results/baseline_sam2_tiny_dtmax.json |
| 0.628 | 0.680 | 0.530 | 0.272 | 0.637 | 224446642 | sam2 | sam2 | uniform |  | 0 | 187447 | 13.16 | 0.00 | 11.01 | paper_results/baseline_sam2_large_uniform.json |
| 0.623 | 0.679 | 0.430 | 0.187 | 0.615 | 892579 | large |  | dt_max | 0.50 | 0 | 187447 | 6.40 | 0.75 | 0.09 | paper_results/pointrefiner_large_dtmax_norefine.json |
| 0.615 | 0.663 | 0.496 | 0.250 | 0.615 | 93735472 | segment_anything:vit_b | segment_anything:vit_b | uniform |  | 0 | 187447 | 10.44 | 0.00 | 8.51 | paper_results/baseline_sam1_vitb_uniform.json |
| 0.610 | 0.659 | 0.419 | 0.184 | 0.601 | 892579 | large |  | dt_max | 0.50 | 1 | 187447 | 19.46 | 1.51 | 0.10 | paper_results/pointrefiner_large_dtmax.json |
| 0.602 | 0.649 | 0.467 | 0.215 | 0.606 | 38962498 | sam2 | sam2 | uniform |  | 0 | 187447 | 10.00 | 0.00 | 7.28 | paper_results/baseline_sam2_tiny_uniform.json |
| 0.577 | 0.608 | 0.390 | 0.174 | 0.586 | 892579 | large |  | uniform | 0.50 | 0 | 187447 | 6.38 | 0.75 | 0.10 | paper_results/ablate_large_norefine.json |
| 0.577 | 0.608 | 0.390 | 0.174 | 0.586 | 892579 | large |  | uniform | 0.50 | 0 | 187447 | 6.53 | 0.76 | 0.10 | paper_results/pointrefiner_large_uniform_norefine.json |
| 0.564 | 0.604 | 0.399 | 0.167 | 0.552 | 9582112 | edge_sam:edge_sam | edge_sam:edge_sam | dt_max |  | 0 | 187447 | 6.47 | 0.00 | 4.56 | paper_results/baseline_edgesam_dtmax.json |
| 0.563 | 0.588 | 0.376 | 0.168 | 0.570 | 892579 | large |  | uniform | 0.50 | 1 | 187447 | 363.38 | 2.52 | 0.23 | paper_results/pointrefiner_large_uniform.json |
| 0.560 | 0.590 | 0.338 | 0.129 | 0.546 | 350853 | base |  | dt_max | 0.50 | 1 | 187447 | 9.18 | 0.88 | 0.10 | paper_results/pointrefiner_base_dtmax.json |
| 0.559 | 0.582 | 0.368 | 0.161 | 0.559 | 892579 | large |  | uniform | 0.50 | 1 | 187447 | 9.14 | 1.49 | 0.10 | paper_results/ablate_large_nocc.json |
| 0.554 | 0.584 | 0.377 | 0.160 | 0.547 | 10130092 | mobile_sam:vit_t | mobile_sam:vit_t | dt_max |  | 0 | 187447 | 6.79 | 0.00 | 4.81 | paper_results/baseline_mobilesam_dtmax.json |
| 0.534 | 0.564 | 0.387 | 0.168 | 0.536 | 9582112 | edge_sam:edge_sam | edge_sam:edge_sam | uniform |  | 0 | 187447 | 6.45 | 0.00 | 4.55 | paper_results/baseline_edgesam_uniform.json |
| 0.523 | 0.545 | 0.365 | 0.158 | 0.529 | 10130092 | mobile_sam:vit_t | mobile_sam:vit_t | uniform |  | 0 | 187447 | 6.49 | 0.00 | 4.56 | paper_results/baseline_mobilesam_uniform.json |
| 0.506 | 0.512 | 0.300 | 0.115 | 0.514 | 350853 | base |  | uniform | 0.50 | 1 | 187447 | 9.28 | 0.88 | 0.10 | paper_results/pointrefiner_base_uniform.json |
| 0.478 | 0.475 | 0.275 | 0.098 | 0.499 | 892579 | large |  | uniform | 0.50 | 0 | 187447 | 5.67 | 0.76 | 0.00 | paper_results/ablate_large_fixed512_no_scalenet.json |
| 0.321 | 0.282 | 0.147 | 0.047 | 0.346 | 892579 | large |  | uniform | 0.50 | 0 | 187447 | 8.63 | 0.76 | 0.00 | paper_results/ablate_large_fixed1024_no_scalenet.json |
|  |  |  |  |  |  | result |  | None |  | 0 |  | 0.00 | 0.00 | 0.00 | paper_results/clicks_lvis_val_min10_seed0.json |
|  |  |  |  |  |  | result |  | None |  | 0 |  | 0.00 | 0.00 | 0.00 | paper_results/sweep_large_thr_5k.json |
|  |  |  |  |  |  | result |  | None |  | 0 |  | 0.00 | 0.00 | 0.00 | paper_results/sweep_large_thr_5k_min10_norefine.json |
