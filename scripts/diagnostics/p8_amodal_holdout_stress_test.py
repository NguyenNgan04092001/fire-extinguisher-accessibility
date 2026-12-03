#!/usr/bin/env python3
"""P8: held-out synthetic-occlusion stress test for a fire segmentation model.

This test asks whether a model trained with full-mask synthetic labels predicts
extinguisher pixels hidden behind a NEW opaque rectangular occluder on images
in the fixed validation split (not used for training).

This is NOT an end-to-end q evaluation: the q proxy uses an oracle occluder mask
created by the experiment, not an automatically detected obstacle. It is not
proof of amodal performance on real-world occlusion. No test split is accessed.

Usage:
    python scripts/diagnostics/p8_amodal_holdout_stress_test.py --root .
    python scripts/diagnostics/p8_amodal_holdout_stress_test.py --root . --max-images 10
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

OCCLUSION_LEVELS = (0.15, 0.35)  # predeclared, not tuned on validation
COLORS_BGR = ((75, 85, 105), (90, 130, 160), (65, 100, 130))
VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def load_fire_masks(label_path: Path, height: int, width: int) -> list[np.ndarray]:
    masks = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or int(float(parts[0])) != 0:
            continue
        vals = np.asarray([float(x) for x in parts[1:]], dtype=np.float32)
        if len(vals) < 6 or len(vals) % 2:
            continue
        xy = vals.reshape(-1, 2)
        pts = np.column_stack((np.clip(np.rint(xy[:, 0] * width), 0, width - 1),
                              np.clip(np.rint(xy[:, 1] * height), 0, height - 1))).astype(np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        if mask.any():
            masks.append(mask)
    return masks


def deterministic_direction(stem: str, instance_id: int) -> str:
    digest = hashlib.sha256(f"{stem}:{instance_id}".encode()).digest()
    return ("left", "right", "bottom")[digest[0] % 3]


def create_opaque_occluder(full_mask: np.ndarray, fraction: float, direction: str):
    """Choose a rectangular occluder whose overlap approaches requested fraction.

    The rectangle covers a portion of the mask's bounding box and has a modest
    outward margin. Only the rectangle/full-mask overlap defines ground-truth q.
    """
    ys, xs = np.where(full_mask > 0)
    if len(xs) == 0:
        raise ValueError("empty fire mask")
    h, w = full_mask.shape
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    margin = max(3, int(round(0.06 * max(x2 - x1 + 1, y2 - y1 + 1))))
    area = int(full_mask.sum())
    # For each possible cut, compute the number of covered GT fire pixels.
    if direction == "left":
        choices = [(int(np.count_nonzero(full_mask[:, x1:c+1])), c) for c in range(x1, x2+1)]
    elif direction == "right":
        choices = [(int(np.count_nonzero(full_mask[:, c:x2+1])), c) for c in range(x1, x2+1)]
    else:
        choices = [(int(np.count_nonzero(full_mask[c:y2+1, :])), c) for c in range(y1, y2+1)]
    cut = min(choices, key=lambda p: (abs(p[0] / area - fraction), p[1]))[1]
    occ = np.zeros((h, w), dtype=np.uint8)
    if direction == "left":
        occ[max(0,y1-margin):min(h,y2+margin+1), max(0,x1-margin):min(w,cut+1)] = 1
    elif direction == "right":
        occ[max(0,y1-margin):min(h,y2+margin+1), max(0,cut):min(w,x2+margin+1)] = 1
    else:
        occ[max(0,cut):min(h,y2+margin+1), max(0,x1-margin):min(w,x2+margin+1)] = 1
    return occ


def infer_fire_masks(model, image: np.ndarray, confidence: float):
    result = model.predict(source=image, device="cpu", imgsz=640, conf=confidence,
                           retina_masks=True, verbose=False)[0]
    h, w = image.shape[:2]
    out = []
    if result.boxes is None or result.masks is None:
        return out
    arr = result.masks.data.cpu().numpy()
    for i, box in enumerate(result.boxes):
        if int(box.cls[0]) != 0:
            continue
        m = (arr[i] > 0.5).astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w,h), interpolation=cv2.INTER_NEAREST)
        if np.any(m):
            out.append((m, float(box.conf[0])))
    return out


def match_gt(prepared: list[tuple[np.ndarray, float]], gt: np.ndarray, occ: np.ndarray):
    """Match by IoU on non-occluded GT area to avoid credit for guessing hidden GT.

    IoU is just for correspondence; report zero if no candidate reaches IoU .10.
    No ground-truth pixels are passed into the YOLO model.
    """
    vis_gt = (gt.astype(bool) & ~occ.astype(bool))
    best = (0.0, None, None)
    for m, conf in prepared:
        mb = m.astype(bool)
        # Only compare on the unoccluded image region.
        vis_m = mb & ~occ.astype(bool)
        intersection = np.count_nonzero(vis_gt & vis_m)
        union = np.count_nonzero(vis_gt | vis_m)
        score = intersection / union if union else 0.0
        if score > best[0]:
            best = (score, m, conf)
    return best if best[0] >= 0.10 else (best[0], None, None)


def compute_stats(rows, prefix=""):
    n = len(rows)
    matched = [r for r in rows if r["matched"]]
    arr = lambda field: np.asarray([float(r[field]) for r in matched], dtype=float)
    errors = arr("absolute_q_error")
    return {"n": n, "matched": len(matched), "missed": n-len(matched),
            "mae_oracle_occluder_matched": float(np.mean(errors)) if len(errors) else None,
            "rmse_oracle_occluder_matched": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
            "hidden_pixel_recall_mean_matched": float(np.mean(arr("hidden_pixel_recall"))) if len(matched) else None,
            "gt_q_mean_all": float(np.mean([r["q_gt"] for r in rows])) if n else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--max-images", type=int, default=0, help="0 means all 36 val images")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    root = args.root.resolve()
    model_path = args.model if args.model.is_absolute() else root / args.model
    images_dir = root / "data/fire_accessibility_source/images/val"
    labels_dir = root / "data/fire_accessibility_source/labels/val"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Missing validation source: {images_dir} or {labels_dir}")

    from ultralytics import YOLO
    model = YOLO(str(model_path))
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in VALID_SUFFIXES)
    if args.max_images > 0:
        files = files[:args.max_images]
    outdir = root / "results/diagnostics/p8_amodal_holdout/val"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    count = 0
    missing_labels = []
    for idx, image_path in enumerate(files, 1):
        label = labels_dir / f"{image_path.stem}.txt"
        if not label.exists():
            missing_labels.append(image_path.name)
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot load {image_path}")
        h,w = image.shape[:2]
        fires = load_fire_masks(label,h,w)
        for fid,gt in enumerate(fires,1):
            direction = deterministic_direction(image_path.stem, fid)
            for level in OCCLUSION_LEVELS:
                occ = create_opaque_occluder(gt,level,direction)
                image_occ = image.copy()
                color_i = hashlib.md5(f"{image_path.stem}:{fid}".encode()).digest()[0] % len(COLORS_BGR)
                image_occ[occ > 0] = COLORS_BGR[color_i]
                gt_area = int(gt.sum())
                hidden = int((gt & occ).sum())
                q_gt = hidden/gt_area
                candidates = infer_fire_masks(model,image_occ,args.conf)
                match_iou,pmask,pconf = match_gt(candidates,gt,occ)
                got = pmask is not None
                if got:
                    p_area = int(pmask.sum())
                    # Oracle: known occluder mask is used. Not fully automatic!
                    q_pred = int((pmask & occ).sum())/max(1,p_area)
                    hidden_recall = int((pmask & gt & occ).sum())/max(1,hidden)
                    visible = gt.astype(bool)&~occ.astype(bool)
                    visible_recall = np.count_nonzero(pmask.astype(bool)&visible)/max(1,np.count_nonzero(visible))
                    abs_error = abs(q_pred-q_gt)
                else:
                    q_pred,hidden_recall,visible_recall,abs_error = "","","",""
                row = {"image":image_path.name,"gt_fire_id":fid,"direction":direction,
                       "target_occlusion":level,"actual_occlusion":q_gt,
                       "q_gt":q_gt,"matched":int(got),"matching_visible_iou":match_iou,
                       "fire_conf":pconf if got else "", "pred_fire_count":len(candidates),
                       "q_pred_oracle_occluder":q_pred,"absolute_q_error":abs_error,
                       "hidden_pixel_recall":hidden_recall,"visible_pixel_recall":visible_recall}
                rows.append(row)
                count += 1
        print(f"[{idx:02d}/{len(files)}] {image_path.name}: GT fire={len(fires)}; completed={count}",flush=True)
    if missing_labels:
        raise RuntimeError(f"Missing labels for {len(missing_labels)} validation files: {missing_labels[:5]}")
    if not rows:
        raise RuntimeError("no samples")
    with (outdir/"per_instance.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary={"scope":"Validation images only; newly overlaid opaque synthetic rectangles, not realistic obstacles",
             "n_validation_images":len(files),"n_instances_with_occlusion":len(rows),
             "n_gt_fire_original":len(rows)//len(OCCLUSION_LEVELS),
             "confidence":args.conf,
             "occlusion_levels":list(OCCLUSION_LEVELS),
             "overall":compute_stats(rows),
             "by_level":{str(level):compute_stats([x for x in rows if x["target_occlusion"]==level]) for level in OCCLUSION_LEVELS},
             "limitations":["Predicted fire mask + known experiment occluder mask: oracle-assisted q, not end-to-end RGB q.",
                            "Original validation polygon treated as pre-added-occlusion full mask, not independently verified real amodal GT.",
                            "Rectangular occlusion is artificial; cannot establish real-scene generalization.",
                            "Unmatched fire detections are not assigned zero q error; they are reported separately.",
                            "Do not tune this model or thresholds on test."]}
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nP8 HELD-OUT ARTIFICIAL OCCLUSION STRESS TEST")
    print("Validation images:",len(files))
    print("GT extinguisher instances:", summary["n_gt_fire_original"])
    for level, s in summary["by_level"].items():
        print(f"  target={level}: matched={s['matched']}/{s['n']}, "
              f"hidden_recall={s['hidden_pixel_recall_mean_matched']}, "
              f"oracle_q_MAE={s['mae_oracle_occluder_matched']}")
    print("Saved:",outdir)
    print("REMINDER: oracle occluder, not fully automatic q or real-world amodal validation")


if __name__ == "__main__":
    main()
