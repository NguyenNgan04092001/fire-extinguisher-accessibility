#!/usr/bin/env python3
"""P1-C: instance-level diagnostic of q on synthetic TRAIN images.

Purpose: separate (a) GT q, (b) predicted full-fire mask + GT obstacle,
and (c) historical visible-area-complement proxy. This is NOT an
independent test and not a fully automatic q estimator.

No dataset/model files are modified. Report CSV + JSON only.
Run from repository root:
    python scripts/diagnostics/audit_q_instance_predictions.py --root .
"""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
STEM_RE = re.compile(r"^(base_\d{4})_S[123]$", re.IGNORECASE)


def yolo_polygons(path, shape):
    h, w = shape
    result = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw.split()
        if not parts:
            continue
        if (len(parts) - 1) % 2 or len(parts) < 7:
            raise ValueError(f"Malformed YOLO polygon: {path}:{line_no}")
        cls = int(float(parts[0]))
        xy = np.asarray([float(v) for v in parts[1:]], dtype=np.float64).reshape(-1, 2)
        pts = np.column_stack([
            np.clip(np.rint(xy[:, 0] * w), 0, w - 1),
            np.clip(np.rint(xy[:, 1] * h), 0, h - 1),
        ]).astype(np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        result.append((cls, mask))
    return result


def as_masks(path, shape, cls):
    return [m for c, m in yolo_polygons(path, shape) if c == cls]


def union_masks(masks, shape):
    out = np.zeros(shape, dtype=np.uint8)
    for mask in masks:
        out |= mask
    return out


def iou(a, b):
    inter = np.count_nonzero((a > 0) & (b > 0))
    union = np.count_nonzero((a > 0) | (b > 0))
    return (inter / union) if union else 0.0


def match_masks(gt_masks, pred_masks, threshold=0.10):
    """One-to-one greedy IoU matching; no GT instance reused."""
    candidates = sorted(
        ((iou(g, p), i, j) for i, g in enumerate(gt_masks) for j, p in enumerate(pred_masks)),
        reverse=True,
    )
    matched_g, matched_p, matches = set(), set(), {}
    for overlap, i, j in candidates:
        if overlap < threshold:
            break
        if i not in matched_g and j not in matched_p:
            matches[i] = (j, overlap)
            matched_g.add(i)
            matched_p.add(j)
    return matches


def get_predicted_fire(model, path, shape, conf, imgsz, device):
    h, w = shape
    result = model.predict(
        source=str(path), imgsz=imgsz, conf=conf, device=device,
        retina_masks=True, verbose=False,
    )[0]
    if result.boxes is None or result.masks is None:
        return []
    masks = result.masks.data.cpu().numpy()
    predictions = []
    for i in range(len(result.boxes)):
        if int(result.boxes.cls[i]) != 0:
            continue
        m = (masks[i] > 0.5).astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        if m.any():
            predictions.append(m)
    return predictions


def safe_metrics(rows, column):
    pairs = [(float(r["q_gt"]), float(r[column])) for r in rows if r[column] != ""]
    if not pairs:
        return {"n": 0, "mae": None, "rmse": None, "pearson": None}
    arr = np.asarray(pairs)
    diff = arr[:, 1] - arr[:, 0]
    corr = None
    if len(pairs) >= 2 and np.std(arr[:, 0]) > 0 and np.std(arr[:, 1]) > 0:
        corr = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
    return {"n": len(pairs), "mae": float(np.mean(np.abs(diff))),
            "rmse": float(np.sqrt(np.mean(diff * diff))), "pearson": corr}


def main():
    p = argparse.ArgumentParser(description="P1-C: diagnostic, NOT independent end-to-end q evaluation")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--model", type=Path, default=Path("models/best.pt"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--min-iou", type=float, default=0.10)
    p.add_argument("--outdir", type=Path, default=Path("results/diagnostics/q_instance_predictions"))
    args = p.parse_args()
    root = args.root.expanduser().resolve()
    img_dir = root / "data/fire_accessibility_source/images/train"
    syn_lbl_dir = root / "annotations/cvat_synthetic/labels/train"
    base_lbl_dir = root / "annotations/cvat_base/labels/train"
    out = root / args.outdir
    model_path = args.model if args.model.is_absolute() else root / args.model

    missing = [str(x) for x in (img_dir, syn_lbl_dir, base_lbl_dir, model_path) if not x.exists()]
    if missing:
        raise SystemExit("Required local paths missing:\n  " + "\n  ".join(missing))

    image_by_stem = {x.stem: x for x in img_dir.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS}
    labels = sorted(syn_lbl_dir.glob("*.txt"))
    if not labels:
        raise SystemExit("No synthetic labels found: " + str(syn_lbl_dir))

    model = YOLO(str(model_path))
    rows, failures = [], []
    n_match = 0
    for k, label in enumerate(labels, 1):
        m = STEM_RE.match(label.stem)
        if not m:
            failures.append({"image": label.stem, "reason": "unexpected_synthetic_stem"})
            continue
        base_stem = m.group(1)
        image_path = image_by_stem.get(label.stem)
        base_label = base_lbl_dir / f"{base_stem}.txt"
        if image_path is None or not base_label.exists():
            failures.append({"image": label.stem, "reason": "image_or_base_label_missing"})
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            failures.append({"image": image_path.name, "reason": "imread_failed"})
            continue
        shape = image.shape[:2]
        gt_fires = as_masks(base_label, shape, 0)
        gt_obstacles = as_masks(label, shape, 1)
        if not gt_fires or not gt_obstacles:
            failures.append({"image": image_path.name, "reason": "no_gt_fire_or_obstacle"})
            continue
        obs_union = union_masks(gt_obstacles, shape)
        pred_masks = get_predicted_fire(model, image_path, shape, args.conf, args.imgsz, args.device)
        match = match_masks(gt_fires, pred_masks, args.min_iou)
        for inst, gt_full in enumerate(gt_fires, 1):
            full_area = np.count_nonzero(gt_full)
            q_gt = float(np.count_nonzero((gt_full > 0) & (obs_union > 0)) / full_area) if full_area else 0.0
            row = {"image": image_path.name, "base": base_stem, "instance_id": inst,
                   "q_gt": q_gt, "gt_full_area": full_area,
                   "num_predicted_fire": len(pred_masks), "matched": int(inst - 1 in match),
                   "match_iou": "", "q_pred_with_gt_obstacle": "", "q_legacy_gt_full_complement": ""}
            if inst - 1 in match:
                j, overlap = match[inst - 1]
                pred = pred_masks[j]
                pred_area = np.count_nonzero(pred)
                row["match_iou"] = float(overlap)
                row["q_pred_with_gt_obstacle"] = (
                    float(np.count_nonzero((pred > 0) & (obs_union > 0)) / pred_area) if pred_area else ""
                )
                row["q_legacy_gt_full_complement"] = max(
                    0.0, min(1.0, 1.0 - np.count_nonzero((gt_full > 0) & (pred > 0)) / full_area)
                ) if full_area else ""
                n_match += 1
            rows.append(row)
        print(f"[{k:02d}/{len(labels)}] {image_path.name}: GT={len(gt_fires)} pred={len(pred_masks)} matched={len(match)}")

    out.mkdir(parents=True, exist_ok=True)
    fields = ["image", "base", "instance_id", "q_gt", "gt_full_area", "num_predicted_fire",
              "matched", "match_iou", "q_pred_with_gt_obstacle", "q_legacy_gt_full_complement"]
    with (out / "instance_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "scope": "diagnostic on synthetic training images; NOT independent test",
        "images_processed": len(set(r["image"] for r in rows)),
        "instances_processed": len(rows),
        "instances_matched": n_match,
        "instances_unmatched": len(rows) - n_match,
        "q_pred_with_gt_obstacle": safe_metrics(rows, "q_pred_with_gt_obstacle"),
        "q_legacy_gt_full_complement": safe_metrics(rows, "q_legacy_gt_full_complement"),
        "failures": failures,
        "note": "q_pred_with_gt_obstacle requires ground-truth obstacle masks. q_legacy additionally requires GT full mask. Neither is automatic q.",
    }
    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nP1-C Q INSTANCE PREDICTION AUDIT")
    for key, value in summary.items():
        if key != "failures":
            print(f"{key}: {value}")
    print("Reports:", out)


if __name__ == "__main__":
    main()
