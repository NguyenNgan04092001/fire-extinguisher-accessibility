#!/usr/bin/env python3
"""P7-E: compare original FastSAM single-mask r with post-hoc exclusion
of other YOLO-detected extinguisher pixels on the EXISTING validation split.

No retraining, threshold optimization, edits to labels, or test access.
Predicted extinguisher geometry is used for both methods. Ground-truth
extinguisher/obstacle masks are used ONLY for matching and evaluation.

Usage (from repository root):
  python scripts/diagnostics/p7e_validate_posthoc_fire_exclusion.py --root .

Outputs: results/diagnostics/p7e_posthoc_exclusion/val/{per_instance.csv,summary.json}
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def read_yolo_masks(path, shape):
    h, w = shape[:2]
    fires = []
    obstacle = np.zeros((h, w), np.uint8)
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        tokens = line.strip().split()
        if not tokens:
            continue
        cls = int(float(tokens[0]))
        xy = np.asarray([float(s) for s in tokens[1:]], dtype=np.float64)
        if len(xy) < 6 or len(xy) % 2:
            raise ValueError(f"Invalid polygon {path}:{line_no}")
        pts = xy.reshape(-1, 2)
        pts[:, 0] = np.clip(np.round(pts[:, 0] * w), 0, w - 1)
        pts[:, 1] = np.clip(np.round(pts[:, 1] * h), 0, h - 1)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
        if cls == 0:
            fires.append(mask)
        elif cls == 1:
            obstacle |= mask
    return fires, obstacle


def masks_from_prediction(result, shape):
    h, w = shape[:2]
    fires = []
    confs = []
    if result.boxes is None or result.masks is None:
        return fires, confs
    for i, cls in enumerate(result.boxes.cls):
        if int(cls.item()) != 0:
            continue
        poly = np.asarray(result.masks.xy[i], dtype=np.int32)
        if len(poly) < 3:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        if int(mask.sum()) > 0:
            fires.append(mask)
            confs.append(float(result.boxes.conf[i]))
    return fires, confs


def match_masks(preds, gts, min_iou=0.10):
    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            inter = np.count_nonzero((p > 0) & (g > 0))
            union = np.count_nonzero((p > 0) | (g > 0))
            iou = inter / union if union else 0.0
            if iou >= min_iou:
                pairs.append((iou, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, matched = set(), set(), []
    for iou, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            matched.append((pi, gi, iou))
    return matched


def best_fastsam_mask(result, fire, z1, z2):
    """Faithfully reproduce the original single-mask ranking, not a new rule."""
    h, w = fire.shape
    if result.masks is None:
        return np.zeros_like(fire), None
    image_area = h * w
    fire_area = int(fire.sum())
    zone_area = int(z1.sum() + z2.sum())
    best_score, best_id, best = -1.0, None, None
    for idx, poly in enumerate(result.masks.xy):
        pts = np.asarray(poly, np.int32)
        if len(pts) < 3:
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        area = int(mask.sum())
        if area < 250 or area / image_area > 0.35:
            continue
        if int((mask & fire).sum()) / max(fire_area, 1) > 0.40:
            continue
        z = int((mask & z1).sum()) + int((mask & z2).sum())
        if z <= 0:
            continue
        score = (z / max(area, 1)) * (z / max(zone_area, 1))
        if score > best_score:
            best_score, best_id, best = score, idx, mask
    if best is None:
        return np.zeros_like(fire), None
    return best, best_id


def compute_r(obs, z1, z2, info):
    r1 = int((obs & z1).sum()) / max(int(z1.sum()), 1)
    if bool(info["z2_valid"]):
        r2 = int((obs & z2).sum()) / max(int(z2.sum()), 1)
        return float(0.7 * r1 + 0.3 * r2)
    return float(r1)


def metrics(rows):
    if not rows:
        return {"n": 0, "mae_original": None, "mae_excluded": None,
                "rmse_original": None, "rmse_excluded": None}
    gt = np.array([r["r_gt"] for r in rows], float)
    orig = np.array([r["r_original"] for r in rows], float)
    excl = np.array([r["r_excluded"] for r in rows], float)
    return {
        "n": len(rows),
        "mae_original": float(np.mean(np.abs(orig - gt))),
        "mae_excluded": float(np.mean(np.abs(excl - gt))),
        "rmse_original": float(np.sqrt(np.mean((orig - gt) ** 2))),
        "rmse_excluded": float(np.sqrt(np.mean((excl - gt) ** 2))),
        "improved_instances": int(sum(abs(a - t) > abs(b - t) + 1e-10 for a, b, t in zip(orig, excl, gt))),
        "worsened_instances": int(sum(abs(b - t) > abs(a - t) + 1e-10 for a, b, t in zip(orig, excl, gt))),
        "unchanged_instances": int(sum(abs(abs(a - t) - abs(b - t)) <= 1e-10 for a, b, t in zip(orig, excl, gt))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "scripts/r/compute_access_obstruction.py").is_file():
        parser.error("--root must point to the project root")

    source = root / "data/fire_accessibility_source"
    img_dir = source / "images/val"
    label_dir = source / "labels/val"
    yolo_path, fastsam_path = root / "models/best.pt", root / "FastSAM-s.pt"
    for path in (img_dir, label_dir, yolo_path, fastsam_path):
        if not path.exists():
            raise FileNotFoundError(path)

    sys.path.insert(0, str(root))
    from ultralytics import YOLO, FastSAM
    from scripts.r.compute_access_obstruction import create_access_zones

    yolo = YOLO(str(yolo_path))
    fastsam = FastSAM(str(fastsam_path))
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    all_rows = []
    n_gt, n_unmatched_gt = 0, 0
    n_pred_unmatched = 0
    for i, path in enumerate(imgs, 1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Cannot read image: {path}")
        gt_file = label_dir / (path.stem + ".txt")
        if not gt_file.is_file():
            raise FileNotFoundError(gt_file)
        gt_fires, gt_obstacle = read_yolo_masks(gt_file, bgr.shape)
        n_gt += len(gt_fires)

        y = yolo.predict(source=str(path), imgsz=640, conf=0.25,
                         retina_masks=True, device="cpu", verbose=False)[0]
        pred_fires, pred_confs = masks_from_prediction(y, bgr.shape)
        matches = match_masks(pred_fires, gt_fires)
        n_unmatched_gt += len(gt_fires) - len(matches)
        n_pred_unmatched += len(pred_fires) - len(matches)
        if not matches:
            print(f"[{i:02d}/{len(imgs)}] {path.name}: GT={len(gt_fires)} pred={len(pred_fires)} matched=0")
            continue

        f = fastsam(str(path), device="cpu", retina_masks=True,
                    imgsz=1024, conf=0.25, iou=0.9, verbose=False)[0]
        for pi, gi, iou in matches:
            target = pred_fires[pi]
            z1, z2, info = create_access_zones(target)
            obs, candidate_id = best_fastsam_mask(f, target, z1, z2)
            other = np.zeros_like(target)
            for other_pi, other_mask in enumerate(pred_fires):
                if other_pi != pi:
                    other |= other_mask
            cleaned = (obs & (1 - other)).astype(np.uint8)
            # GT comparison uses GT masks and corresponding GT geometry.
            gz1, gz2, ginfo = create_access_zones(gt_fires[gi])
            gt_r = compute_r(gt_obstacle, gz1, gz2, ginfo)
            old_r = compute_r(obs, z1, z2, info)
            new_r = compute_r(cleaned, z1, z2, info)
            all_rows.append({
                "image": path.name,
                "gt_fire_id": gi + 1,
                "pred_fire_id": pi + 1,
                "fire_iou": round(iou, 6),
                "fire_conf": round(pred_confs[pi], 6),
                "gt_obstacle_positive": int(bool(gt_obstacle.any())),
                "gt_fire_count": len(gt_fires),
                "pred_fire_count": len(pred_fires),
                "fastsam_mask_id": "" if candidate_id is None else candidate_id,
                "removed_pixels": int((obs & other).sum()),
                "r_gt": gt_r,
                "r_original": old_r,
                "r_excluded": new_r,
                "abs_error_original": abs(gt_r - old_r),
                "abs_error_excluded": abs(gt_r - new_r),
            })
        print(f"[{i:02d}/{len(imgs)}] {path.name}: GT={len(gt_fires)} pred={len(pred_fires)} matched={len(matches)}")

    out = root / "results/diagnostics/p7e_posthoc_exclusion/val"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["image", "gt_fire_id", "pred_fire_id", "fire_iou", "fire_conf", "gt_obstacle_positive", "gt_fire_count", "pred_fire_count", "fastsam_mask_id", "removed_pixels", "r_gt", "r_original", "r_excluded", "abs_error_original", "abs_error_excluded"]
    with (out / "per_instance.csv").open("w", newline="", encoding="utf-8") as file:
        wr = csv.DictWriter(file, fieldnames=cols)
        wr.writeheader()
        wr.writerows(all_rows)

    multi = [r for r in all_rows if r["pred_fire_count"] > 1]
    positive = [r for r in all_rows if r["gt_obstacle_positive"]]
    touched = [r for r in all_rows if r["removed_pixels"] > 0]
    report = {
        "scope": "VAL only; predicted extinguisher geometry; GT used solely for matching/scoring; not end-to-end q or accessibility evaluation",
        "images_scanned": len(imgs),
        "gt_fire_total": n_gt,
        "matched_fire_total": len(all_rows),
        "unmatched_gt_fires": n_unmatched_gt,
        "unmatched_predicted_fires": n_pred_unmatched,
        "all_matched": metrics(all_rows),
        "multi_detected_images_only": metrics(multi),
        "gt_obstacle_positive_only": metrics(positive),
        "actually_removed_pixels_only": metrics(touched),
        "notes": [
            "Same original FastSAM candidate selected for both methods; this is post-hoc masking, NOT reranking.",
            "Excluding other extinguishers is a semantic assumption, not a universal safety rule.",
            "All results are matched-instance diagnostics; unmatched GT objects are explicitly counted.",
            "Validation data must not be reused for repeated threshold search; held-out test was never accessed.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nP7-E VALIDATION POST-HOC EXCLUSION")
    for name in ("all_matched", "multi_detected_images_only", "gt_obstacle_positive_only", "actually_removed_pixels_only"):
        print(f"{name}: {report[name]}")
    print(f"Matched {len(all_rows)}/{n_gt} GT extinguishers; other GT detections NOT counted as zero error")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
