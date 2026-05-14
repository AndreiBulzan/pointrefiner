#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _safe(x: Any, default: Any = "") -> Any:
    return default if x is None else x


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _extract_paper_eval(r: Dict[str, Any]) -> Dict[str, Any] | None:
    if r.get("type") != "paper_eval":
        return None
    out = r.get("output") or {}
    settings = out.get("settings") or {}
    model = out.get("model") or {}
    return {
        "date": r.get("date"),
        "ckpt": out.get("ckpt"),
        "samples": out.get("samples"),
        "mean_iou": out.get("mean_iou"),
        "mean_box_iou": out.get("mean_box_iou"),
        "s@0.5": (out.get("success") or {}).get("0.5"),
        "s@0.75": (out.get("success") or {}).get("0.75"),
        "s@0.9": (out.get("success") or {}).get("0.9"),
        "thr": settings.get("thr"),
        "auto_refine": settings.get("auto_refine"),
        "keep_cc": settings.get("keep_click_component"),
        "refine_context": settings.get("refine_context"),
        "refine_max_side": settings.get("refine_max_side"),
        "min_box_size": settings.get("min_box_size"),
        "variant": model.get("variant"),
        "roi_size": model.get("roi_size"),
        "scalenet_ckpt": settings.get("scalenet_ckpt"),
        "sec_per_sample": out.get("sec_per_sample"),
        "sec_fwd": out.get("sec_forward_per_sample"),
        "sec_scalenet": out.get("sec_scalenet_forward_per_sample"),
    }


def _group_best(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Keep the best (highest mean_iou) per ckpt+scalenet_ckpt (different pipelines).
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        key = (str(_safe(r.get("ckpt"))), str(_safe(r.get("scalenet_ckpt"))))
        if key not in best or float(r.get("mean_iou") or 0.0) > float(best[key].get("mean_iou") or 0.0):
            best[key] = r
    return sorted(best.values(), key=lambda x: float(x.get("mean_iou") or 0.0), reverse=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build a small Markdown table from saved paper_eval JSONL results.")
    p.add_argument("--jsonl", type=str, default="paper_results/chat_saved_results_2026-01-06.jsonl")
    p.add_argument("--out-md", type=str, default="paper_results/tables.md")
    args = p.parse_args()

    src = Path(args.jsonl)
    rows_raw = _read_jsonl(src)
    rows = [_extract_paper_eval(r) for r in rows_raw]
    rows = [r for r in rows if r is not None]
    rows_best = _group_best(rows)

    lines: List[str] = []
    lines.append(f"# Saved results ({src.name})")
    lines.append("")
    lines.append("| mean_iou | s@0.5 | s@0.75 | s@0.9 | mean_box_iou | variant | roi | thr | refine | keep_cc | min_box | samples | ms/sample | ckpt | scalenet |")
    lines.append("|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in rows_best:
        ms = 1000.0 * float(r.get("sec_per_sample") or 0.0)
        lines.append(
            "| "
            + " | ".join(
                [
                    _fmt(r.get("mean_iou")),
                    _fmt(r.get("s@0.5")),
                    _fmt(r.get("s@0.75")),
                    _fmt(r.get("s@0.9")),
                    _fmt(r.get("mean_box_iou")),
                    str(_safe(r.get("variant"))),
                    str(_safe(r.get("roi_size"))),
                    _fmt(r.get("thr"), nd=2),
                    str(bool(r.get("auto_refine"))),
                    str(bool(r.get("keep_cc"))),
                    str(_safe(r.get("min_box_size"))),
                    str(_safe(r.get("samples"))),
                    _fmt(ms, nd=2),
                    str(_safe(r.get("ckpt"))),
                    str(_safe(r.get("scalenet_ckpt"))),
                ]
            )
            + " |"
        )

    out_md = Path(args.out_md)
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()

