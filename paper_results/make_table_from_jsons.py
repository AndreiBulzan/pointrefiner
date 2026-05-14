#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _safe(x: Any, default: Any = "") -> Any:
    return default if x is None else x


def _load_summary(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text())
    if isinstance(obj, dict) and "summary" in obj and isinstance(obj["summary"], dict):
        return obj["summary"]
    if isinstance(obj, dict):
        return obj
    raise ValueError(f"Unrecognized JSON format: {path}")


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _pick_name(summary: Dict[str, Any]) -> str:
    if "ckpt" in summary:
        return str(summary.get("ckpt"))
    baseline = summary.get("baseline") or {}
    if isinstance(baseline, dict) and baseline.get("model"):
        return str(baseline.get("model"))
    return "result"


def main() -> None:
    p = argparse.ArgumentParser(description="Create a small Markdown table from paper_eval/baseline_eval_sam JSON outputs.")
    p.add_argument("--inputs", type=str, required=True, help="Comma-separated paths or globs (e.g. paper_results/*.json).")
    p.add_argument("--out-md", type=str, default="paper_results/results_table.md")
    args = p.parse_args()

    paths: List[Path] = []
    for part in str(args.inputs).split(","):
        part = part.strip()
        if not part:
            continue
        if any(ch in part for ch in ["*", "?", "["]):
            paths.extend(sorted(Path(".").glob(part)))
        else:
            paths.append(Path(part))

    rows: List[Dict[str, Any]] = []
    for pth in paths:
        if not pth.exists():
            continue
        s = _load_summary(pth)
        settings = s.get("settings") or {}
        model = s.get("model") or {}
        baseline = s.get("baseline") or {}
        rows.append(
            {
                "name": _pick_name(s),
                "mean_iou": s.get("mean_iou"),
                "s@0.5": (s.get("success") or {}).get("0.5"),
                "s@0.75": (s.get("success") or {}).get("0.75"),
                "s@0.9": (s.get("success") or {}).get("0.9"),
                "mean_box_iou": s.get("mean_box_iou"),
                "params": model.get("params"),
                "model_params": s.get("model_params"),
                "variant": model.get("variant") or "",
                "roi": model.get("roi_size") or "",
                "thr": settings.get("thr"),
                "policy": settings.get("click_policy"),
                "auto_refine": settings.get("auto_refine"),
                "samples": s.get("samples"),
                "ms_total": 1000.0 * float(s.get("sec_per_sample") or 0.0),
                "ms_forward": 1000.0 * float(s.get("sec_forward_per_sample") or 0.0),
                "ms_scalenet": 1000.0 * float(s.get("sec_scalenet_forward_per_sample") or 0.0),
                "ms_enc_amort": 1000.0 * float(s.get("sec_encoder_per_sample_amortized") or 0.0),
                "ms_dec": 1000.0 * float(s.get("sec_decoder_per_sample") or 0.0),
                "baseline": (baseline.get("model") if isinstance(baseline, dict) else "") or "",
                "file": str(pth),
            }
        )

    rows.sort(key=lambda r: float(r.get("mean_iou") or 0.0), reverse=True)

    lines: List[str] = []
    lines.append("# Results table")
    lines.append("")
    lines.append("| mean_iou | s@0.5 | s@0.75 | s@0.9 | box_iou | params | model | baseline | policy | thr | refine | samples | ms_total | ms_fwd | ms_scale/enc/dec | file |")
    lines.append("|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        model_name = r["variant"] if r["variant"] else r["name"]
        extra_ms = r["ms_scalenet"] + r["ms_enc_amort"] + r["ms_dec"]
        params_val = None
        if r.get("baseline"):
            params_val = r.get("model_params")
            # Fallbacks for older baseline JSONs (run before param reporting was added).
            if not params_val:
                f = str(r.get("file") or "")
                b = str(r.get("baseline") or "")
                if b == "sam2" and ("tiny" in f or "hiera_t" in f):
                    params_val = 38962498
                elif b == "sam2" and ("large" in f or "hiera_l" in f):
                    params_val = 224446642
                elif b.startswith("mobile_sam:vit_t"):
                    params_val = 10130092
        else:
            params_val = r.get("params")
            # Fallbacks for older PointRefiner JSONs (run before param reporting was added).
            if not params_val:
                v = str(r.get("variant") or "")
                if v == "base":
                    params_val = 350853
                elif v == "large":
                    params_val = 892579
                elif v == "small":
                    params_val = 129285
                elif v == "tiny":
                    params_val = 41189
        params = "" if not params_val else str(int(params_val))
        lines.append(
            "| "
            + " | ".join(
                [
                    _fmt(r["mean_iou"]),
                    _fmt(r["s@0.5"]),
                    _fmt(r["s@0.75"]),
                    _fmt(r["s@0.9"]),
                    _fmt(r["mean_box_iou"]),
                    str(params),
                    str(model_name),
                    str(r["baseline"]),
                    str(r["policy"]),
                    _fmt(r["thr"], nd=2),
                    _fmt(bool(r["auto_refine"])),
                    _fmt(r["samples"], nd=0),
                    _fmt(r["ms_total"], nd=2),
                    _fmt(r["ms_forward"], nd=2),
                    _fmt(extra_ms, nd=2),
                    str(r["file"]),
                ]
            )
            + " |"
        )

    out = Path(args.out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
