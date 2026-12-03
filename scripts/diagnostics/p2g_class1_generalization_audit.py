#!/usr/bin/env python3
"""P2-G: read-only, class-1 mask-detection diagnostic (TRAIN + VAL only).

Question: does checkpoint best.pt detect class-1 masks on its synthetic
training examples but fail on real validation photographs?

Uses all obstacle-positive *source* training images (not their photometric
augmentations), a reproducible sample of negative training images, and all
validation images. Never accesses test images and never retrains or relabels.

Outputs per_image.csv and summary.json under results/diagnostics.
Run at repository root:
  python scripts/diagnostics/p2g_class1_generalization_audit.py --root .
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLDS = (0.001, 0.05, 0.25)


def source_type(name):
    stem = Path(name).stem
    if stem.startswith("v3_"):
        return "v3"
    if stem.startswith("real_"):
        return "supplementary"
    if stem.startswith("base_") and any(stem.endswith(f"_S{k}") for k in (1, 2, 3)):
        return "synthetic"
    if stem.startswith("base_"):
        return "base"
    return "unknown"


def label_polygons(label_file):
    records = []
    for line_no, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) < 7 or (len(parts) - 1) % 2:
            raise ValueError(f"Malformed polygon at {label_file}:{line_no}")
        cl = int(float(parts[0]))
        coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        records.append((cl, coords))
    return records


def gt_obstacle_mask(records, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    for cl, coords in records:
        if cl != 1:
            continue
        points = np.rint(coords * np.array([[w, h]], dtype=np.float32)).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, w - 1)
        points[:, 1] = np.clip(points[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [points], 1)
    return mask


def discover(dataset, split):
    images = dataset / "images" / split
    labels = dataset / "labels" / split
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"Missing dataset split: {images} or {labels}")
    found = []
    for path in sorted(images.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = labels / f"{path.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing label: {label}")
        records = label_polygons(label)
        found.append((path, records))
    return found


def iou(a, b):
    inter = np.count_nonzero(np.logical_and(a, b))
    union = np.count_nonzero(np.logical_or(a, b))
    return float(inter / union) if union else 0.0


def predict_obstacles(model, image_file, shape, conf):
    h, w = shape
    res = model.predict(source=str(image_file), imgsz=640, device="cpu",
                        retina_masks=True, conf=conf, verbose=False)[0]
    if res.boxes is None or res.masks is None:
        return []
    boxes, masks = res.boxes, res.masks.data.cpu().numpy()
    found = []
    for i in range(len(boxes)):
        if int(boxes.cls[i].item()) != 1:
            continue
        score = float(boxes.conf[i].item())
        m = (masks[i] > 0.5).astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        if np.any(m):
            found.append((score, m))
    return found


def run(root, neg_sample, seed, low_conf):
    data = root / "data/fire_accessibility_source"
    model_path = root / "models/best.pt"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    rng = random.Random(seed)
    train = discover(data, "train")
    val = discover(data, "val")
    train_pos = [(p, a) for p, a in train if any(cl == 1 for cl, _ in a)]
    train_neg = [(p, a) for p, a in train if not any(cl == 1 for cl, _ in a)]
    train_neg = rng.sample(train_neg, min(neg_sample, len(train_neg)))
    selected = [("train", p, a) for p, a in train_pos + train_neg]
    selected += [("val", p, a) for p, a in val]
    selected.sort(key=lambda x: (x[0], x[1].name))

    checkpoint = YOLO(str(model_path))
    names = checkpoint.names
    print(f"Class names: {names}")
    if str(names.get(1, "")).lower() != "obstacle":
        raise ValueError(f"Class 1 is not obstacle: {names}")
    print(f"Selected: train_positive={len(train_pos)}, train_negative_sample={len(train_neg)}, val_all={len(val)}")
    print(f"Low-confidence diagnostic threshold: {low_conf} (NOT a suggested deployment threshold)")

    rows = []
    for idx, (split, image_file, labels) in enumerate(selected, 1):
        image = cv2.imread(str(image_file))
        if image is None:
            raise ValueError(f"Cannot read image: {image_file}")
        h, w = image.shape[:2]
        gt = gt_obstacle_mask(labels, h, w)
        gt_positive = bool(np.any(gt))
        preds = predict_obstacles(checkpoint, image_file, (h, w), low_conf)
        row = {
            "split": split,
            "source_type": source_type(image_file.name),
            "image": image_file.name,
            "gt_positive": int(gt_positive),
            "gt_obstacle_instances": sum(cl == 1 for cl, _ in labels),
            "n_class1_pred_low_conf": len(preds),
            "max_class1_conf": max((s for s, _ in preds), default=None),
        }
        for threshold in (0.05, 0.25):
            key = str(threshold).replace(".", "p")
            eligible = [(s, m) for s, m in preds if s >= threshold]
            best = max((iou(m, gt) for _, m in eligible), default=0.0) if gt_positive else None
            row[f"detected_at_{key}"] = int(bool(eligible))
            row[f"best_obstacle_iou_at_{key}"] = best
            row[f"gt_hit_iou01_at_{key}"] = int(best >= 0.1) if gt_positive else ""
            row[f"gt_hit_iou05_at_{key}"] = int(best >= 0.5) if gt_positive else ""
        rows.append(row)
        print(f"[{idx:03}/{len(selected)}] {split:5} {row['source_type']:13} {image_file.name:24} "
              f"GT={int(gt_positive)} c1@.25={row['detected_at_0p25']} "
              f"max_conf={row['max_class1_conf']}")

    def aggregate(items):
        positives = [r for r in items if r["gt_positive"]]
        negatives = [r for r in items if not r["gt_positive"]]
        ans = {
            "images": len(items), "gt_positive_images": len(positives),
            "gt_negative_images": len(negatives),
        }
        for thr in ("0p05", "0p25"):
            ans[f"positive_images_with_any_c1_at_{thr}"] = sum(r[f"detected_at_{thr}"] for r in positives)
            ans[f"positive_images_hit_iou_ge_0p1_at_{thr}"] = sum(r[f"gt_hit_iou01_at_{thr}"] for r in positives)
            ans[f"positive_images_hit_iou_ge_0p5_at_{thr}"] = sum(r[f"gt_hit_iou05_at_{thr}"] for r in positives)
            ans[f"negative_images_with_any_c1_at_{thr}"] = sum(r[f"detected_at_{thr}"] for r in negatives)
        return ans

    groups = defaultdict(list)
    for row in rows:
        kind = "synthetic" if row["source_type"] == "synthetic" else "real"
        key_general = f"{row['split']}_{kind}"
        key_specific = f"{row['split']}_{row['source_type']}"
        groups[key_general].append(row)
        if key_specific != key_general:
            groups[key_specific].append(row)
    summary = {
        "scope": "TRAIN source positives + sampled TRAIN negatives; all VAL; NO TEST; NOT functional-access evaluation",
        "model": str(model_path),
        "low_conf": low_conf,
        "negative_train_sample_seed": seed,
        "negative_train_sample_size": neg_sample,
        "group_results": {k: aggregate(v) for k, v in sorted(groups.items())},
        "interpretation_note": [
            "An image-level class-1 detection without mask IoU is not necessarily a correct obstacle detection.",
            "Class-1 labels mean potential obstacles, not functional access obstruction.",
            "Results on train images diagnose memorization/domain shift but are not generalization evidence.",
            "Never choose a threshold using held-out test data.",
            "Absence of predicted obstacles must not be treated as proof that access is clear."
        ],
    }
    out = root / "results/diagnostics/yolo_obstacle_generalization"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nP2-G CLASS-1 TRAIN vs VAL DIAGNOSTIC")
    for name, vals in sorted(summary["group_results"].items()):
        if name in {"train_synthetic", "train_real", "val_real"}:
            print(f"{name}: {vals}")
    print(f"Saved: {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--negative-train-sample", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low-conf", type=float, default=0.001)
    args = parser.parse_args()
    if args.negative_train_sample < 0:
        parser.error("--negative-train-sample must be >= 0")
    if not (0.0 < args.low_conf <= 0.05):
        parser.error("--low-conf must be within (0, 0.05]")
    run(args.root.resolve(), args.negative_train_sample, args.seed, args.low_conf)


if __name__ == "__main__":
    main()
