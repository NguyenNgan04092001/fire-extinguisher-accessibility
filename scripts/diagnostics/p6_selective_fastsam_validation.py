#!/usr/bin/env python3
"""P6: one fixed, conservative multi-mask FastSAM hypothesis on v3 VAL only.

Compares original best-one candidate, indiscriminate union, and selected union.
Uses GT fire masks for zone geometry and GT obstacle masks ONLY for evaluation.
Does not change production code, model weights or dataset; never accesses test.

Prerequisite: scripts/diagnostics/audit_r_fastsam_candidates.py from P2-B.
Run from the repository root:
    python scripts/diagnostics/p6_selective_fastsam_validation.py --root .

Predeclared hypothesis, not a learned decision rule:
- Always retain top-scored mask, as in the original baseline.
- Add at most one further mask only if its score >= 70% of the leader,
  specificity >= 0.60, and intersection <= 15% of its smaller area
  with any already selected mask (to avoid duplicate FastSAM proposals).
This does NOT identify semantics and cannot reliably reject irrelevant walls.
Six validation images are too few to establish generalization.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

try:
    from scripts.diagnostics.audit_r_fastsam_candidates import (
        candidates_from_result, obstruction_score, stats, write_csv,
        overlay, panel,
    )
    from scripts.r.compute_access_obstruction import create_access_zones
    from scripts.r.evaluate_r_gt import load_gt_mask
except ImportError as exc:
    raise SystemExit(
        "Missing P2-B script or project imports. Ensure "
        "scripts/diagnostics/audit_r_fastsam_candidates.py exists "
        "and run from repository root. Original error: " + str(exc)
    )


def select_conservative(accepted, audit_rows, fire_shape,
                        relative_score=0.70, specificity_min=0.60,
                        max_small_overlap=0.15):
    """Choose using proposals only. Ground truth must NOT enter this function."""
    ordered = sorted(accepted, key=lambda row: row["score"], reverse=True)
    if not ordered:
        return np.zeros(fire_shape, dtype=np.uint8), [], []
    detail = {int(row["candidate_id"]): row for row in audit_rows}
    chosen = [ordered[0]]
    rejected = []
    best_score = float(ordered[0]["score"])
    for proposal in ordered[1:]:
        if len(chosen) >= 2:
            break
        cid = int(proposal["id"])
        info = detail[cid]
        area = int(proposal["mask"].sum())
        if float(proposal["score"]) + 1e-12 < relative_score * best_score:
            rejected.append((cid, "low_relative_score"))
            continue
        if float(info["specificity"]) < specificity_min:
            rejected.append((cid, "low_specificity"))
            continue
        overlaps = []
        for prev in chosen:
            prev_area = int(prev["mask"].sum())
            intersection = int(np.logical_and(proposal["mask"], prev["mask"]).sum())
            overlaps.append(intersection / max(1, min(area, prev_area)))
        if max(overlaps, default=0.0) > max_small_overlap:
            rejected.append((cid, "duplicate_overlap"))
            continue
        chosen.append(proposal)
    union = np.zeros(fire_shape, dtype=np.uint8)
    for c in chosen:
        union |= c["mask"]
    return union, [int(c["id"]) for c in chosen], rejected


def locate_files(root, row):
    name, split, scenario = row["file_name"], row["split"], row["scenario"]
    image_options = [
        root / "data/real_extension_v3/selected" / scenario / name,
        root / "data/fire_accessibility_source/images" / split / name,
    ]
    label_options = [
        root / "annotations/cvat_real_extension_v3" / split / "labels" / (Path(name).stem + ".txt"),
        root / "data/fire_accessibility_source/labels" / split / (Path(name).stem + ".txt"),
    ]
    image_path = next((p for p in image_options if p.is_file()), None)
    label_path = next((p for p in label_options if p.is_file()), None)
    if image_path is None or label_path is None:
        raise FileNotFoundError(f"Missing image/label for {name}. Checked {image_options} and {label_options}")
    return image_path, label_path


def visualize(image, gt_fire, gt_obst, z1, z2, single, selective, all_union,
              names, values, target):
    title = f"GT r={values['gt']:.3f} | " + names
    pieces = [
        panel(overlay(image, [(gt_obst, (255, 50, 0)), (gt_fire, (0, 220, 0))]), title),
        panel(overlay(image, [(z2, (0, 220, 220)), (z1, (0, 0, 230)), (gt_fire, (0, 220, 0))]),
              "Zones: Z1 red / Z2 yellow"),
        panel(overlay(image, [(single, (0, 220, 0))]), f"Single baseline r={values['single']:.3f}"),
        panel(overlay(image, [(selective, (230, 50, 230))]), f"Selective union r={values['selective']:.3f}"),
        panel(overlay(image, [(all_union, (230, 50, 230))]), f"All accepted union r={values['union_all']:.3f}"),
        panel(image, "Original RGB frame"),
    ]
    cv2.imwrite(str(target), np.vstack([np.hstack(pieces[:3]), np.hstack(pieces[3:])]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--fastsam", default="FastSAM-s.pt")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    model_file = root / args.fastsam
    if not model_file.is_file():
        ap.error(f"FastSAM weights missing: {model_file}. Specify --fastsam <local-file-name>.")
    manifest = root / "metadata/real_extension_v3.csv"
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == "val"]
    if len(rows) != 6:
        ap.error(f"Expected exactly 6 v3 validation images, got {len(rows)}")
    from ultralytics import FastSAM
    net = FastSAM(str(model_file))
    out = root / "results/diagnostics/p6_selective_fastsam/val"
    viz = out / "visualizations"
    viz.mkdir(parents=True, exist_ok=True)
    reports = []
    for idx, row in enumerate(rows, start=1):
        name, scenario = row["file_name"], row["scenario"]
        image_path, label_path = locate_files(root, row)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot decode {image_path}")
        fire = load_gt_mask(label_path, image.shape, class_id=0)
        gt_obst = load_gt_mask(label_path, image.shape, class_id=1)
        if not fire.any():
            raise ValueError(f"No GT extinguisher mask in {name}")
        z1, z2, info = create_access_zones(fire)
        pred = net(str(image_path), device="cpu", retina_masks=True,
                   imgsz=1024, conf=0.25, iou=0.9, verbose=False)[0]
        audited, accepted, single, all_union = candidates_from_result(pred, fire, z1, z2)
        selective, ids, rejected = select_conservative(accepted, audited, fire.shape)
        masks = {"gt": gt_obst, "single": single, "selective": selective,
                 "union_all": all_union}
        vals = {}
        for k, mask in masks.items():
            _, _, vals[k] = obstruction_score(mask, z1, z2, info["z2_valid"])
        result = {
            "file_name": name, "scenario": scenario, "gt_r": vals["gt"],
            "single_r": vals["single"], "selective_r": vals["selective"],
            "union_all_r": vals["union_all"],
            "candidate_accepted": len(accepted), "selected_count": len(ids),
            "selected_ids": ";".join(map(str, ids)),
            "excluded_reason_examples": ";".join(f"{i}:{why}" for i, why in rejected[:8]),
            "single_abs_error": abs(vals["single"] - vals["gt"]),
            "selective_abs_error": abs(vals["selective"] - vals["gt"]),
            "union_all_abs_error": abs(vals["union_all"] - vals["gt"]),
            "z2_valid": bool(info["z2_valid"]),
        }
        reports.append(result)
        visualize(image, fire, gt_obst, z1, z2, single, selective, all_union,
                  f"{name} {scenario} chosen={ids}", vals,
                  viz / f"{Path(name).stem}.png")
        print(f"[{idx:02d}/6] {name} {scenario} GT={vals['gt']:.3f} "
              f"single={vals['single']:.3f} selective={vals['selective']:.3f} "
              f"all_union={vals['union_all']:.3f} chosen={ids}")
    write_csv(out / "per_image.csv", reports, list(reports[0]))
    y = [r["gt_r"] for r in reports]
    methods = {k: stats(y, [r[f"{k}_r"] for r in reports]) for k in
               ("single", "selective", "union_all")}
    positives = [r for r in reports if r["gt_r"] > 1e-9]
    zeros = [r for r in reports if r["gt_r"] <= 1e-9]
    diagnostics = {}
    for k in methods:
        diagnostics[k] = {
            "mean_pred_on_gt_zero": float(np.mean([r[f"{k}_r"] for r in zeros])) if zeros else None,
            "mean_abs_error_on_positive": float(np.mean([r[f"{k}_abs_error"] for r in positives])) if positives else None,
            "positive_scenes_predicted_as_zero": sum(r[f"{k}_r"] <= 1e-9 for r in positives),
        }
    summary = {
        "scope": "v3 VAL only, GT fire zones; FastSAM-generated obstacles; NOT end-to-end",
        "images": len(reports), "gt_positive_images": len(positives),
        "gt_zero_images": len(zeros), "method_metrics": methods,
        "positive_negative_diagnostics": diagnostics,
        "images_with_additional_selected_masks": sum(r["selected_count"] > 1 for r in reports),
        "selection_rule": "best + at most one mask: score>=0.7*best, specificity>=0.6, duplicate-intersection/min-area<=0.15",
        "caveats": [
            "This is one predeclared exploratory hypothesis, not a validated improvement.",
            "GT obstacle masks are used for evaluation only, not selection.",
            "No test data accessed; do not tune rules on test.",
            "Six validation images do not support reliable generalization claims.",
            "GT fire mask means this is not full RGB-to-r evaluation.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nP6 FIXED SELECTIVE-UNION EXPERIMENT (validation only)")
    for k, value in methods.items():
        print(f"{k:12s} MAE={value['mae']:.4f} RMSE={value['rmse']:.4f}")
    print("Selected >1 mask in", summary["images_with_additional_selected_masks"], "of 6 images")
    print("Saved:", out)
    print("CAUTION: A lower MAE alone can hide missed positive obstacles.")


if __name__ == "__main__":
    main()
