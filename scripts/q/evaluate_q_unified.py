#!/usr/bin/env python3
"""Diagnostic q evaluation with fixed GT full extinguisher masks.

Run from the repository root:
    python -m scripts.q.evaluate_q_unified --device cpu

Both models predict obstacle masks only. The same q formula is used for
GT and predictions. Output includes instance-level and image-union results.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.q.compute_occlusion_q_instances import (
    read_image, parse_yolo_seg, polygon_mask, infer_base_stem,
)

IMAGE_DIR = Path("data/fire_accessibility_source/images/train")
LABEL_DIR = Path("annotations/cvat_synthetic/labels/train")
BASE_LABEL_DIR = Path("annotations/cvat_base/labels/train")
REFERENCE = Path("results/final/qr_synthetic_instances.csv")
PROMPTS = [
    "chair", "armchair", "sofa", "couch", "table", "desk", "bench",
    "stool", "suitcase", "luggage", "bag", "backpack", "box", "cart",
    "trolley", "vacuum cleaner", "cleaning equipment", "tool", "machine",
    "equipment", "musical instrument", "plant pot", "trash bin",
]


def compute_q(fire_mask, obstacle_mask):
    """Fraction of full extinguisher mask covered by obstacle mask."""
    fire = np.asarray(fire_mask) > 0
    obstacle = np.asarray(obstacle_mask) > 0
    if fire.shape != obstacle.shape:
        raise ValueError("Mask shapes must match")
    area = np.count_nonzero(fire)
    if area == 0:
        raise ValueError("Empty ground-truth extinguisher mask")
    return float(np.count_nonzero(fire & obstacle) / area)


def union_masks(masks, h, w):
    union = np.zeros((h, w), dtype=np.uint8)
    for mask in masks:
        union |= mask.astype(np.uint8)
    return union


def predict_obstacles(model, image_path, h, w, conf, imgsz, device,
                      obstacle_class=None):
    """Union selected masks; identical postprocessing for both models."""
    result = model.predict(
        source=str(image_path), conf=conf, imgsz=imgsz, device=device,
        retina_masks=True, verbose=False,
    )[0]
    union = np.zeros((h, w), dtype=np.uint8)
    count = 0
    if result.boxes is None or result.masks is None:
        return union, count
    masks = result.masks.data.cpu().numpy()
    if len(masks) != len(result.boxes):
        raise RuntimeError(f"Detection/mask count mismatch: {image_path}")
    for i, raw_mask in enumerate(masks):
        if obstacle_class is not None and int(result.boxes.cls[i]) != obstacle_class:
            continue
        mask = (raw_mask > 0.5).astype(np.uint8)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if not mask.any():
            continue
        union |= mask
        count += 1
    return union, count


def find_image(stem):
    matches = [p for p in IMAGE_DIR.iterdir()
               if p.stem == stem and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one image for {stem}, found {len(matches)}")
    return matches[0]


def build_row(image, instance_id, fire, gt_obs, yolo_obs, yoloe_obs, n_yolo, n_yoloe):
    gt = compute_q(fire, gt_obs)
    yolo = compute_q(fire, yolo_obs)
    yoloe = compute_q(fire, yoloe_obs)
    return dict(image=image, instance_id=instance_id,
                q_gt=gt, q_yolo11n=yolo, q_yoloe=yoloe,
                abs_error_yolo11n=abs(yolo - gt), abs_error_yoloe=abs(yoloe - gt),
                n_yolo11n_obstacles=n_yolo, n_yoloe_obstacles=n_yoloe)


def validate_reference(rows, path):
    """Check that per-instance q_gt matches the saved main experiment."""
    if not path.exists():
        print(f"Reference check skipped: {path} not found")
        return
    with path.open(encoding="utf-8", newline="") as f:
        refs = list(csv.DictReader(f))
    expected = {(Path(r["image"]).stem, int(r["instance_id"])): float(r["q"])
                for r in refs}
    actual = {(Path(r["image"]).stem, int(r["instance_id"])): r["q_gt"] for r in rows}
    if len(expected) != len(refs) or len(actual) != len(rows):
        raise RuntimeError("Duplicate instance keys in reference or evaluation")
    if expected.keys() != actual.keys():
        raise RuntimeError("Instance IDs differ from saved main experiment")
    bad = [k for k in expected if not np.isclose(expected[k], actual[k], atol=1e-8, rtol=0)]
    if bad:
        raise RuntimeError(f"q_gt differs from saved main experiment: {bad[:5]}")
    print(f"Reference check passed: {len(actual)} instance-level q_gt values match")


def metrics(rows, key):
    gt = np.array([r["q_gt"] for r in rows], dtype=float)
    pred = np.array([r[key] for r in rows], dtype=float)
    e = pred - gt
    corr = (float(np.corrcoef(gt, pred)[0, 1])
            if len(gt) > 1 and np.std(gt) > 0 and np.std(pred) > 0 else float("nan"))
    return dict(mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e**2))),
                correlation=corr)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo", default="models/best.pt")
    parser.add_argument("--yoloe", default="yoloe-11s-seg.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/q_unified"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf must be in (0, 1]")

    from ultralytics import YOLO, YOLOE

    labels = sorted(LABEL_DIR.glob("*.txt"))
    if len(labels) != 53:
        raise RuntimeError(f"Expected 53 synthetic labels, found {len(labels)}")
    if not Path(args.yolo).is_file():
        raise FileNotFoundError(args.yolo)
    yolo = YOLO(args.yolo)
    names = yolo.names
    if names[1] != "obstacle":
        raise RuntimeError(f"Expected obstacle class 1 in custom checkpoint, got {names}")
    yoloe = YOLOE(args.yoloe)
    yoloe.set_classes(PROMPTS)

    instance_rows, image_rows = [], []
    for i, label in enumerate(labels, 1):
        image_path = find_image(label.stem)
        h, w = read_image(image_path).shape[:2]
        base_label = BASE_LABEL_DIR / f"{infer_base_stem(image_path.name)}.txt"
        base_objects = parse_yolo_seg(base_label)
        synth_objects = parse_yolo_seg(label)
        fire_masks = [polygon_mask(p, h, w) for cls, p in base_objects if cls == 0]
        if not fire_masks or any(not m.any() for m in fire_masks):
            raise RuntimeError(f"Missing/empty GT fire mask: {base_label}")
        gt_obs = union_masks([polygon_mask(p, h, w) for cls, p in synth_objects if cls == 1], h, w)
        if not gt_obs.any():
            raise RuntimeError(f"Missing/empty GT obstacle mask: {label}")

        yolo_obs, n_yolo = predict_obstacles(yolo, image_path, h, w,
            args.conf, args.imgsz, args.device, obstacle_class=1)
        yoloe_obs, n_yoloe = predict_obstacles(yoloe, image_path, h, w,
            args.conf, args.imgsz, args.device)

        for instance_id, fire in enumerate(fire_masks, 1):
            instance_rows.append(build_row(image_path.name, instance_id, fire,
                gt_obs, yolo_obs, yoloe_obs, n_yolo, n_yoloe))
        image_rows.append(build_row(image_path.name, "union", union_masks(fire_masks, h, w),
            gt_obs, yolo_obs, yoloe_obs, n_yolo, n_yoloe))
        print(f"[{i:02d}/{len(labels)}] {image_path.name}: "
              f"{len(fire_masks)} fire instance(s), YOLO obstacles={n_yolo}, YOLOE obstacles={n_yoloe}")

    if len(instance_rows) != 61:
        raise RuntimeError(f"Expected 61 instances, found {len(instance_rows)}")
    validate_reference(instance_rows, args.reference)
    write_csv(args.output / "q_instances.csv", instance_rows)
    write_csv(args.output / "q_images.csv", image_rows)
    summary = []
    for unit, rows in [("instance", instance_rows), ("image_union", image_rows)]:
        for model, key in [("YOLO11n-seg", "q_yolo11n"), ("YOLOE-11s-seg", "q_yoloe")]:
            m = metrics(rows, key)
            summary.append(dict(unit=unit, model=model, n=len(rows), conf=args.conf,
                imgsz=args.imgsz, **m))
            print(f"{unit:12s} {model:14s} n={len(rows)} "
                  f"MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} Corr={m['correlation']:.4f}")
    write_csv(args.output / "q_summary.csv", summary)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
