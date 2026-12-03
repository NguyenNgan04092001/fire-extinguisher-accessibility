#!/usr/bin/env python3
"""P2-E: Diagnose why YOLO11n-seg predicts no class-1 obstacles on v3 validation.

Read-only. Uses metadata/real_extension_v3.csv and original GT polygons only
for diagnostic comparisons. Does not tune or change an accessibility model.

From the repository root:
  python scripts/diagnostics/p2e_yolo_obstacle_diagnostics.py --root .

No test access is implemented intentionally. Low-confidence detections do NOT
constitute reliable obstacle predictions; they are inspected only to understand
whether model scores, category confusion, or segmentation are failing.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLDS = (0.001, 0.05, 0.25)


def find_existing(root: Path, name: str, scenario: str) -> tuple[Path, Path]:
    # Only validation samples are requested.
    images = [
        root / "data/real_extension_v3/selected" / scenario / name,
        root / "data/fire_accessibility_source/images/val" / name,
    ]
    labels = [
        root / "annotations/cvat_real_extension_v3/val/labels" / f"{Path(name).stem}.txt",
        root / "data/fire_accessibility_source/labels/val" / f"{Path(name).stem}.txt",
    ]
    ip = next((p for p in images if p.is_file()), None)
    lp = next((p for p in labels if p.is_file()), None)
    if ip is None or lp is None:
        raise FileNotFoundError(f"Missing validation pair for {name}: images={images} labels={labels}")
    return ip, lp


def read_class_mask(label: Path, shape: tuple[int, int], class_id: int) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for line_no, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.strip().split()
        if not parts:
            continue
        if int(float(parts[0])) != class_id:
            continue
        values = np.asarray([float(x) for x in parts[1:]], dtype=np.float64)
        if len(values) < 6 or len(values) % 2:
            raise ValueError(f"Malformed polygon: {label}:{line_no}")
        pts = values.reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
    return mask


def polygon_mask(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if poly is not None and len(poly) >= 3:
        cv2.fillPoly(mask, [np.rint(np.asarray(poly)).astype(np.int32)], 1)
    return mask


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(intersection / union) if union else 0.0


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root: Path, model_path: Path, outdir: Path) -> dict:
    from ultralytics import YOLO

    manifest = root / "metadata/real_extension_v3.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        val_rows = [row for row in csv.DictReader(f) if row["split"].strip() == "val"]
    if not val_rows:
        raise RuntimeError("No validation samples in metadata/real_extension_v3.csv")
    yolo = YOLO(str(model_path))
    names = {int(k): str(v) for k, v in yolo.names.items()}
    print("Classes:", names)
    if 1 not in names or "obstacle" not in names[1].lower():
        raise ValueError(f"Expected class 1 = obstacle, got {names}")

    rows, detection_rows = [], []
    for index, sample in enumerate(val_rows, 1):
        name, scenario = sample["file_name"], sample["scenario"]
        image_path, label_path = find_existing(root, name, scenario)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable image: {image_path}")
        h, w = image.shape[:2]
        gt_obstacle = read_class_mask(label_path, (h, w), 1)
        gt_fire = read_class_mask(label_path, (h, w), 0)

        # One pass at a low threshold, then report fixed retrospective cuts.
        # Low confidence is a diagnostic, not a deployment recommendation.
        result = yolo.predict(
            source=str(image_path), device="cpu", conf=min(THRESHOLDS),
            imgsz=640, retina_masks=True, verbose=False
        )[0]
        detections = []
        if result.boxes is not None and len(result.boxes):
            for idx in range(len(result.boxes)):
                cls = int(result.boxes.cls[idx].item())
                conf = float(result.boxes.conf[idx].item())
                poly = result.masks.xy[idx] if result.masks is not None else None
                mask = polygon_mask(poly, (h, w))
                detections.append({"cls": cls, "conf": conf, "mask": mask, "idx": idx})
                detection_rows.append({
                    "image": name,
                    "scenario": scenario,
                    "prediction_index": idx,
                    "class_id": cls,
                    "class_name": names.get(cls, str(cls)),
                    "confidence": round(conf, 8),
                    "mask_area": int(mask.sum()),
                    "iou_with_gt_obstacle": round(mask_iou(mask, gt_obstacle), 6),
                    "iou_with_gt_fire": round(mask_iou(mask, gt_fire), 6),
                })
        row = {"image": name, "scenario": scenario,
               "gt_obstacle_pixels": int(gt_obstacle.sum()),
               "gt_obstacle_present": int(gt_obstacle.any()),
               "all_detections_at_conf_0001": len(detections),
               "max_conf_class_0": max((d["conf"] for d in detections if d["cls"] == 0), default=None),
               "max_conf_class_1": max((d["conf"] for d in detections if d["cls"] == 1), default=None)}
        for threshold in THRESHOLDS:
            suffix = f"{threshold:g}".replace(".", "p")
            for c in (0, 1):
                selected = [d for d in detections if d["cls"] == c and d["conf"] >= threshold]
                row[f"n_class{c}_conf_{suffix}"] = len(selected)
                if c == 1:
                    union_mask = np.zeros_like(gt_obstacle)
                    for d in selected:
                        union_mask |= d["mask"]
                    row[f"class1_mask_iou_conf_{suffix}"] = round(mask_iou(union_mask, gt_obstacle), 6)
        rows.append(row)
        print(f"[{index:02d}/{len(val_rows)}] {name} {scenario}: GT obstacle={bool(gt_obstacle.any())}; "
              f"max obstacle confidence={row['max_conf_class_1']}; "
              f"obstacle masks @0.25={row['n_class1_conf_0p25']}")

    outdir.mkdir(parents=True, exist_ok=True)
    suffixes = [f"{v:g}".replace(".", "p") for v in THRESHOLDS]
    columns = ["image", "scenario", "gt_obstacle_pixels", "gt_obstacle_present",
               "all_detections_at_conf_0001", "max_conf_class_0", "max_conf_class_1"]
    for sf in suffixes:
        columns += [f"n_class0_conf_{sf}", f"n_class1_conf_{sf}", f"class1_mask_iou_conf_{sf}"]
    write_csv(outdir / "per_image.csv", rows, columns)
    det_cols = ["image", "scenario", "prediction_index", "class_id", "class_name",
                "confidence", "mask_area", "iou_with_gt_obstacle", "iou_with_gt_fire"]
    write_csv(outdir / "all_detections_at_low_conf.csv", detection_rows, det_cols)
    summary = {
        "scope": "v3 validation only; confidence and class-detection diagnostic; NOT end-to-end evaluation",
        "images": len(rows),
        "model": str(model_path),
        "class_names": names,
        "thresholds": list(THRESHOLDS),
        "gt_obstacle_positive_images": sum(r["gt_obstacle_present"] for r in rows),
        "yolo_class1_detected_images_by_conf": {
            str(t): sum(r[f"n_class1_conf_{f'{t:g}'.replace('.', 'p')}"] > 0 for r in rows)
            for t in THRESHOLDS
        },
        "yolo_class0_detected_images_at_025": sum(r["n_class0_conf_0p25"] > 0 for r in rows),
        "warnings": [
            "Predictions at confidence 0.001 are diagnostic, not reliable detections.",
            "A low all-zero MAE on four unobstructed validation images can hide failure on positives.",
            "Class-1 segmentation is not equivalent to functional access obstruction.",
            "Do not tune thresholds on the test split; validation size is only six images."
        ]
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--model", default="models/best.pt")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    path = Path(args.model)
    model_path = path if path.is_absolute() else root / path
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing YOLO model: {model_path}")
    outdir = root / "results/diagnostics/yolo_obstacle_diagnostics/val"
    report = evaluate(root, model_path, outdir)
    print("\nP2-E — YOLO OBSTACLE CONFIDENCE DIAGNOSTIC")
    print("GT obstacle-positive validation images:", report["gt_obstacle_positive_images"])
    print("Images with YOLO class-1 detections by confidence:", report["yolo_class1_detected_images_by_conf"])
    print("Saved:", outdir)


if __name__ == "__main__":
    main()
