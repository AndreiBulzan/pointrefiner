#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _parse_int_list(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _parse_float_list(s: str) -> List[float]:
    out: List[float] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


def _run_once(cmd: List[str]) -> Dict[str, Any]:
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(r.stdout)


def main() -> None:
    p = argparse.ArgumentParser(description="Sweep crop_side / thr for paper_eval.py")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--scalenet-ckpt", type=str, default=None, help="Optional ScaleNet ckpt; sweeps only thr when set.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-box-size", type=int, default=0, help="Pass-through to paper_eval.py (keep consistent with main eval).")

    p.add_argument("--click-policy", type=str, default="uniform", choices=["uniform", "eroded", "dt_max"])
    p.add_argument("--erode-iters", type=int, default=6)
    p.add_argument("--click-jitter", type=int, default=0)
    p.add_argument("--click-list", type=str, default=None, help="Optional pre-generated click list JSON (passed to paper_eval.py).")

    p.add_argument("--crop-mode", type=str, default="fixed", choices=["fixed", "image_frac"])
    p.add_argument("--crop-sides", type=str, default="256,384,512,768")
    p.add_argument("--crop-fracs", type=str, default="1.0")
    p.add_argument("--thrs", type=str, default="0.35,0.45,0.5,0.55")
    p.add_argument("--auto-refine", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--refine-context", type=float, default=2.0)
    p.add_argument("--refine-min-side", type=int, default=128)
    p.add_argument("--refine-max-side", type=int, default=1024)
    p.add_argument("--keep-click-component", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cc-seed-thr", type=float, default=0.35)
    p.add_argument("--cc-radius", type=int, default=5)

    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    crop_sides = _parse_int_list(args.crop_sides)
    crop_fracs = _parse_float_list(args.crop_fracs)
    thrs = _parse_float_list(args.thrs)

    results: List[Dict[str, Any]] = []
    best: Tuple[float, Dict[str, Any]] | None = None

    if args.scalenet_ckpt:
        grid = [(None, None, thr) for thr in thrs]
    elif args.crop_mode == "fixed":
        grid = [(cs, None, thr) for cs in crop_sides for thr in thrs]
    else:
        grid = [(None, cf, thr) for cf in crop_fracs for thr in thrs]

    for crop_side, crop_frac, thr in grid:
        cmd = [
            "python",
            "paper_eval.py",
            "--ckpt",
            args.ckpt,
            *(["--scalenet-ckpt", args.scalenet_ckpt] if args.scalenet_ckpt else []),
            "--images-dir",
            args.images_dir,
            "--annotations",
            args.annotations,
            "--device",
            args.device,
            "--batch-size",
            str(int(args.batch_size)),
            "--min-box-size",
            str(int(args.min_box_size)),
            "--max-samples",
            str(int(args.max_samples)),
            "--seed",
            str(int(args.seed)),
            *(["--click-list", args.click_list] if args.click_list else []),
            "--thr",
            str(float(thr)),
            "--click-policy",
            args.click_policy,
            "--erode-iters",
            str(int(args.erode_iters)),
            "--click-jitter",
            str(int(args.click_jitter)),
            "--keep-click-component" if bool(args.keep_click_component) else "--no-keep-click-component",
            "--cc-seed-thr",
            str(float(args.cc_seed_thr)),
            "--cc-radius",
            str(int(args.cc_radius)),
            "--crop-mode",
            args.crop_mode,
        ]
        if (not args.scalenet_ckpt) and args.crop_mode == "fixed":
            cmd += ["--crop-side", str(int(crop_side or 512))]
        elif (not args.scalenet_ckpt) and args.crop_mode != "fixed":
            cmd += ["--crop-frac", str(float(crop_frac or 1.0))]
        if args.auto_refine:
            cmd += [
                "--auto-refine",
                "--refine-context",
                str(float(args.refine_context)),
                "--refine-min-side",
                str(int(args.refine_min_side)),
                "--refine-max-side",
                str(int(args.refine_max_side)),
            ]

        summary = _run_once(cmd)
        summary["sweep"] = {
            "thr": float(thr),
            "crop_side": int(crop_side) if crop_side is not None else None,
            "crop_frac": float(crop_frac) if crop_frac is not None else None,
            "scalenet_ckpt": str(args.scalenet_ckpt) if args.scalenet_ckpt else None,
            "auto_refine": bool(args.auto_refine),
        }
        results.append(summary)

        miou = float(summary.get("mean_iou", 0.0))
        if best is None or miou > best[0]:
            best = (miou, summary)

        tag = f"thr={thr}"
        if args.scalenet_ckpt:
            tag += " scalenet=1"
        elif args.crop_mode == "fixed":
            tag += f" crop_side={crop_side}"
        else:
            tag += f" crop_frac={crop_frac}"
        print(f"{tag}  mean_iou={miou:.4f}")

    if best is not None:
        print("\nBest:")
        print(json.dumps(best[1], indent=2))

    if args.out_json:
        out = {"best": best[1] if best else None, "results": results}
        Path(args.out_json).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
