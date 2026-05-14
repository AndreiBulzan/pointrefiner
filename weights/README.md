# Pretrained weights

These are the released PointRefiner checkpoints, trained on LVIS v1 train
(COCO 2017 images). All three together total 5.2 MB.

| File | Source experiment | Params | Size | Description |
|---|---|---:|---:|---|
| `pointrefiner_large.pt` | `exp13_large_inference_aligned` | 893K | 3.6 MB | **PointRefiner-Large refiner.** The headline checkpoint reported in the paper (57.7 % uniform / 62.3 % centered mIoU on LVIS v1 val). Pair with `scalenet_base.pt`. |
| `pointrefiner_base.pt` | `exp14_base_inference_aligned` | 351K | 1.4 MB | **PointRefiner-Base refiner.** Smaller variant (50.6 % / 56.0 %). Pair with `scalenet_base.pt`. |
| `scalenet_base.pt` | `exp11_base_bigbins_fixedctx768_m130` | 78K | 338 KB | **ScaleNet-Base** crop-bin classifier. 7 bins (256, 384, 512, 768, 1024, 1536, 2048 px) from a fixed 768 × 768 context window resized to 160 × 160. Used by **both** refiner variants above. |

## Reproducing the main results

PointRefiner-Large, uniform clicks, full LVIS v1 val (187,447 instances):

```bash
python paper_eval.py \
  --ckpt weights/pointrefiner_large.pt \
  --scalenet-ckpt weights/scalenet_base.pt \
  --images-dir /path/to/coco/images \
  --annotations /path/to/lvis_v1_val.json \
  --min-box-size 10 --click-policy uniform --thr 0.50 \
  --batch-size 64 --device cuda \
  --out-json paper_results/pointrefiner_large_uniform.json
```

Switch to `--click-policy dt_max` for the centered (62.3 %) setting, or
`--ckpt weights/pointrefiner_base.pt` for the Base variant.

## License

MIT (see top-level [`LICENSE`](../LICENSE)).
