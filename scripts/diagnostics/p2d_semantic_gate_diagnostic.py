#!/usr/bin/env python3
"""P2-D: diagnostic for class-aware r estimates. Does NOT change production code.

Hypothesis: FastSAM segments scene geometry but cannot tell a functional
obstacle from background/cabinet. Compare FastSAM candidate masks with the
trained YOLO11n-seg class-1 (`obstacle`) prediction on v3 validation images.
GT fire masks define access zones for isolation of r-stage; GT obstacle masks
are used ONLY for evaluation, never mask selection.

Run at repo root:
  python scripts/diagnostics/p2d_semantic_gate_diagnostic.py --root . --split val

Do not use test split to select a method or hyperparameters. All comparisons
are exploratory, based on just six validation images.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.diagnostics.audit_r_fastsam_candidates import (  # noqa: E402
    candidates_from_result,
    make_figure,
    obstruction_score,
    stats,
    write_csv,
)
from scripts.r.compute_access_obstruction import create_access_zones  # noqa: E402
from scripts.r.evaluate_r_gt import load_gt_mask  # noqa: E402


def find_image_and_label(root: Path, split: str, name: str, scenario: str):
    image_options = [
        root / "data/real_extension_v3/selected" / scenario / name,
        root / "data/fire_accessibility_source/images" / split / name,
    ]
    label_options = [
        root / "annotations/cvat_real_extension_v3" / split / "labels" / f"{Path(name).stem}.txt",
        root / "data/fire_accessibility_source/labels" / split / f"{Path(name).stem}.txt",
    ]
    image = next((p for p in image_options if p.is_file()), None)
    label = next((p for p in label_options if p.is_file()), None)
    if image is None or label is None:
        raise FileNotFoundError(
            f"Missing {name}: image={image_options}, label={label_options}"
        )
    return image, label


def yolo_obstacle_mask(yolo, image_path: Path, shape, conf: float):
    """Use only model inference; class 1 is potential_obstacle by project spec."""
    h, w = shape[:2]
    pred = yolo.predict(
        source=str(image_path), conf=conf, imgsz=640, retina_masks=True,
        device="cpu", verbose=False,
    )[0]
    out = np.zeros((h, w), dtype=np.uint8)
    n = 0
    if pred.masks is None or pred.boxes is None:
        return out, n
    for idx, cls in enumerate(pred.boxes.cls):
        if int(cls) != 1:
            continue
        polygon = pred.masks.xy[idx]
        if polygon is None or len(polygon) < 3:
            continue
        cv2.fillPoly(out, [np.asarray(polygon, dtype=np.int32)], 1)
        n += 1
    return out, n


def save_gate_figure(original, fire, z1, z2, gt_obst, single, union, yolo,
                     gated_union, out_path):
    from scripts.diagnostics.audit_r_fastsam_candidates import overlay, panel
    # Same BGR palette as P2-B. Each panel is a diagnostic, NOT an accuracy claim.
    panels = [
        panel(overlay(original, [(gt_obst, (240, 40, 0)), (fire, (0, 220, 0))]),
              "GT obstacle (blue) + fire (green)"),
        panel(overlay(original, [(z2, (0, 220, 220)), (z1, (0, 0, 240)),
                                 (fire, (0, 220, 0))]), "Z1 red / Z2 yellow"),
        panel(overlay(original, [(single, (0, 220, 0))]), "FastSAM single (baseline)"),
        panel(overlay(original, [(union, (220, 0, 220))]), "FastSAM union (baseline)"),
        panel(overlay(original, [(yolo, (255, 140, 0))]), "YOLO class-1 predicted obstacle"),
        panel(overlay(original, [(gated_union, (220, 0, 220))]),
              "FastSAM union INTERSECT YOLO class-1"),
    ]
    sheet = np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))
    cv2.imwrite(str(out_path), sheet)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--split", default="val", choices=["train", "val"],
                    help="Test is intentionally disabled during method development")
    ap.add_argument("--fastsam", default="FastSAM-s.pt")
    ap.add_argument("--yolo", default="models/best.pt")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="Fixed exploratory YOLO class-1 confidence; not test-optimized")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    def resolve_model(p):
        path = Path(p)
        if path.exists():
            return str(path.resolve())
        if (root / path).exists():
            return str((root / path).resolve())
        return p

    from ultralytics import FastSAM, YOLO
    yolo_path = resolve_model(args.yolo)
    if not Path(yolo_path).is_file():
        raise FileNotFoundError(f"Expected local model weights, missing: {yolo_path}")
    fastsam = FastSAM(resolve_model(args.fastsam))
    yolo = YOLO(yolo_path)
    print("YOLO class names:", yolo.names)
    # Class 1 must be the obstacle class; unexpected label maps need human review.
    if 1 not in yolo.names or "obstacle" not in str(yolo.names[1]).lower():
        raise ValueError(f"YOLO class 1 is not 'obstacle': {yolo.names}")

    manifest = root / "metadata/real_extension_v3.csv"
    with manifest.open(encoding="utf-8", newline="") as f:
        selected = [r for r in csv.DictReader(f) if r["split"] == args.split]
    outdir = root / "results/diagnostics/r_semantic_gate" / args.split
    visdir = outdir / "visualizations"
    visdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ix, sample in enumerate(selected, 1):
        name, sc = sample["file_name"], sample["scenario"]
        image_path, label_path = find_image_and_label(root, args.split, name, sc)
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Image cannot be decoded: {image_path}")
        gt_fire = load_gt_mask(label_path, image.shape, 0)
        gt_obst = load_gt_mask(label_path, image.shape, 1)
        if not gt_fire.any():
            raise RuntimeError(f"Empty GT fire mask: {name}")
        z1, z2, geometry = create_access_zones(gt_fire)
        result = fastsam(str(image_path), device="cpu", retina_masks=True,
                         imgsz=1024, conf=0.25, iou=0.9, verbose=False)[0]
        _, accepted, single, union = candidates_from_result(result, gt_fire, z1, z2)
        yolo_mask, yolo_n = yolo_obstacle_mask(yolo, image_path, image.shape, args.conf)
        gt_masked = (gt_obst > 0).astype(np.uint8)
        masks = {
            "single": single,
            "union": union,
            "yolo_only": yolo_mask,
            "gated_single": single & yolo_mask,
            "gated_union": union & yolo_mask,
        }
        _, _, gt_r = obstruction_score(gt_masked, z1, z2, geometry["z2_valid"])
        row = {"file_name": name, "scenario": sc, "split": args.split,
               "gt_r": gt_r, "yolo_obstacle_instances": yolo_n,
               "fastsam_candidates": len(accepted)}
        for name_variant, mask in masks.items():
            _, _, r = obstruction_score(mask, z1, z2, geometry["z2_valid"])
            row[f"{name_variant}_r"] = r
            row[f"{name_variant}_ae"] = abs(r-gt_r)
        rows.append(row)
        save_gate_figure(image, gt_fire, z1, z2, gt_masked, single,
                         union, yolo_mask, masks["gated_union"],
                         visdir / f"{Path(name).stem}.png")
        print(f"[{ix:02d}/{len(selected)}] {name} {sc}: GT={gt_r:.3f} "
              f"single={row['single_r']:.3f} gate={row['gated_union_r']:.3f} "
              f"YOLO obstacles={yolo_n}")

    if not rows:
        raise RuntimeError(f"No images for split={args.split}")
    fields = ["file_name", "scenario", "split", "gt_r",
              "yolo_obstacle_instances", "fastsam_candidates"]
    for name in ("single", "union", "yolo_only", "gated_single", "gated_union"):
        fields += [f"{name}_r", f"{name}_ae"]
    write_csv(outdir / "per_image.csv", rows, fields)
    summary = {"scope": "Exploratory v3 validation; GT fire geometry, NOT end-to-end",
               "split": args.split, "images": len(rows),
               "yolo_conf": args.conf,
               "methods": {}}
    gts = [r["gt_r"] for r in rows]
    for name in ("single", "union", "yolo_only", "gated_single", "gated_union"):
        summary["methods"][name] = stats(gts, [r[f"{name}_r"] for r in rows])
    summary["mean_pred_r_when_gt_zero"] = {}
    zeros = [r for r in rows if abs(r["gt_r"]) < 1e-12]
    for name in summary["methods"]:
        summary["mean_pred_r_when_gt_zero"][name] = (
            sum(r[f"{name}_r"] for r in zeros) / len(zeros) if zeros else None
        )
    summary["warnings"] = [
        "YOLO is trained on the project dataset; predictions can still be incorrect.",
        "Mask intersection with YOLO is an exploratory spatial-semantic proxy, not functional-obstacle recognition.",
        "Only validation data may guide method development. Preserve held-out test for final evaluation.",
        "GT fire segmentation is used for zones. Therefore these metrics are NOT automatic end-to-end metrics.",
        "Only six validation images are available. Interpret changes cautiously.",
    ]
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nP2-D EXPLORATORY SEMANTIC GATE")
    for k, v in summary["methods"].items():
        print(f"{k:14s} MAE={v['mae']:.4f} RMSE={v['rmse']:.4f} Pearson={v['pearson']}")
    print("Saved:", outdir)


if __name__ == "__main__":
    main()
