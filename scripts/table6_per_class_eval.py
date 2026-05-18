#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate baseline and final RT-DETR models per class using the Table 3 validation protocol."
    )
    p.add_argument(
        "--baseline-weights",
        required=True,
        help="Path to the standard RT-DETR-R18 baseline checkpoint.",
    )
    p.add_argument(
        "--final-weights",
        default="weights/rtdetr_hr_gc10_best.pt",
        help="Path to the final RT-DETR-HR checkpoint.",
    )
    p.add_argument("--data", default="dataset/gc10_net/data.yaml")
    p.add_argument("--project", default="runs/gc10-net/table6_per_class_val")
    p.add_argument("--out-csv", default="")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--expected-baseline-map50", type=float, default=71.55)
    p.add_argument("--expected-final-map50", type=float, default=73.60)
    p.add_argument("--check-tolerance", type=float, default=0.20)
    return p.parse_args()


def run_val(weights: str, data: str, imgsz: int, batch: int, device: str, split: str):
    from ultralytics import RTDETR

    model = RTDETR(weights)
    results = model.val(
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=device,
        split=split,
        plots=False,
        save_json=False,
        verbose=False,
        half=False,
        rect=False,
    )
    return results, model


def build_per_class_map(results, names: dict[int, str]):
    box = results.box
    ap50 = np.asarray(box.ap50, dtype=float)
    recall = np.asarray(box.r, dtype=float)
    cls_idx = np.asarray(box.ap_class_index, dtype=int) if len(box.ap_class_index) else np.arange(len(ap50))

    rows = {}
    for i, cid in enumerate(cls_idx):
        rows[int(cid)] = {
            "class_name": names.get(int(cid), str(int(cid))),
            "ap50": float(ap50[i]) if i < len(ap50) else float("nan"),
            "recall": float(recall[i]) if i < len(recall) else float("nan"),
        }
    return rows


def target_module_hint(class_name: str) -> str:
    name = class_name.lower()
    if any(k in name for k in ["silk", "water", "oil"]):
        return "HWD"
    if any(k in name for k in ["crease", "weld", "waist"]):
        return "LSK"
    if any(k in name for k in ["inclusion", "pit"]):
        return "P2"
    if "punch" in name:
        return "HybridSlim"
    if "crescent" in name:
        return "LSK"
    return "HybridSlim"


def main() -> None:
    args = parse_args()
    out_csv = Path(args.out_csv) if args.out_csv else Path(args.project) / "per_class_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    baseline_weights = Path(args.baseline_weights)
    final_weights = Path(args.final_weights)
    if not baseline_weights.exists():
        raise FileNotFoundError(f"Baseline weights not found: {baseline_weights}")
    if not final_weights.exists():
        raise FileNotFoundError(f"Final weights not found: {final_weights}")

    baseline_results, baseline_model = run_val(str(baseline_weights), args.data, args.imgsz, args.batch, args.device, args.split)
    final_results, final_model = run_val(str(final_weights), args.data, args.imgsz, args.batch, args.device, args.split)

    baseline_names = baseline_model.names if isinstance(baseline_model.names, dict) else dict(enumerate(baseline_model.names))
    final_names = final_model.names if isinstance(final_model.names, dict) else dict(enumerate(final_model.names))
    names = baseline_names or final_names

    baseline_map = build_per_class_map(baseline_results, names)
    final_map = build_per_class_map(final_results, names)

    all_ids = sorted(set(names.keys()) | set(baseline_map.keys()) | set(final_map.keys()))

    rows = []
    for cid in all_ids:
        b = baseline_map.get(cid, {})
        f = final_map.get(cid, {})
        class_name = names.get(cid, b.get("class_name", f.get("class_name", str(cid))))
        b_ap50 = b.get("ap50", float("nan"))
        f_ap50 = f.get("ap50", float("nan"))
        b_rec = b.get("recall", float("nan"))
        f_rec = f.get("recall", float("nan"))
        rows.append({
            "Class ID": cid,
            "Class Name": class_name,
            "Baseline AP50": round(b_ap50 * 100, 2) if np.isfinite(b_ap50) else "",
            "Ours AP50": round(f_ap50 * 100, 2) if np.isfinite(f_ap50) else "",
            "Baseline Recall": round(b_rec * 100, 2) if np.isfinite(b_rec) else "",
            "Ours Recall": round(f_rec * 100, 2) if np.isfinite(f_rec) else "",
            "Delta AP50": round((f_ap50 - b_ap50) * 100, 2) if np.isfinite(b_ap50) and np.isfinite(f_ap50) else "",
            "Delta Recall": round((f_rec - b_rec) * 100, 2) if np.isfinite(b_rec) and np.isfinite(f_rec) else "",
            "Target Module": target_module_hint(class_name),
        })

    rows.append({
        "Class ID": "Overall",
        "Class Name": "All (aggregate)",
        "Baseline AP50": round(float(baseline_results.box.map50) * 100, 2),
        "Ours AP50": round(float(final_results.box.map50) * 100, 2),
        "Baseline Recall": round(float(baseline_results.box.mr) * 100, 2),
        "Ours Recall": round(float(final_results.box.mr) * 100, 2),
        "Delta AP50": round((float(final_results.box.map50) - float(baseline_results.box.map50)) * 100, 2),
        "Delta Recall": round((float(final_results.box.mr) - float(baseline_results.box.mr)) * 100, 2),
        "Target Module": "ALL",
    })

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Wrote per-class comparison to {out_csv}")
    baseline_map50 = float(baseline_results.box.map50) * 100
    final_map50 = float(final_results.box.map50) * 100
    print(f"[SPLIT]    {args.split}")
    print(f"[BASELINE] mAP50={baseline_map50:.2f}, Recall={float(baseline_results.box.mr)*100:.2f}")
    print(f"[OURS]     mAP50={final_map50:.2f}, Recall={float(final_results.box.mr)*100:.2f}")

    baseline_gap = abs(baseline_map50 - args.expected_baseline_map50)
    final_gap = abs(final_map50 - args.expected_final_map50)
    if baseline_gap <= args.check_tolerance and final_gap <= args.check_tolerance:
        print("[CHECK] Table 6 aggregate mAP50 is aligned with Table 3.")
    else:
        print("[WARNING] Aggregate mAP50 is not aligned with Table 3.")
        print(
            f"[WARNING] Expected baseline/final mAP50: "
            f"{args.expected_baseline_map50:.2f}/{args.expected_final_map50:.2f}; "
            f"got {baseline_map50:.2f}/{final_map50:.2f}."
        )
        print("[WARNING] Check split, checkpoint paths, data.yaml, and class order before using the CSV in the paper.")


if __name__ == "__main__":
    main()
