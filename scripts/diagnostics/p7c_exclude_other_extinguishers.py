#!/usr/bin/env python3
"""P7-C: isolated post-processing ablation on saved P7 masks (TRAIN only).

Why: a FastSAM object selected as an 'obstacle' may include pixels of another
fire extinguisher. Remove ALL detected fire-extinguisher pixels from the
selected mask and measure how much that changes r. No YOLO/FastSAM inference,
no candidate re-ranking, no edits to the original pipeline, and NO test data.

Run from repository root:
  python scripts/diagnostics/p7c_exclude_other_extinguishers.py --root . \
    --image data/fire_accessibility_source/images/train/base_0017_S1.png

This is a *diagnostic*, not proof of improvement: the full method still needs
semantic rejection of background/irrelevant masks and validation on new scenes.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def load_mask(path: Path, shape):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None or m.shape != shape:
        raise RuntimeError(f"Missing or wrong-size mask {path}; expected {shape}")
    return m > 0


def measure_r(obstacle, z1, z2, valid):
    if z1.sum() == 0:
        raise ValueError("Empty Z1")
    r1 = float((obstacle & z1).sum() / z1.sum())
    if bool(valid) and z2.sum() > 0:
        r2 = float((obstacle & z2).sum() / z2.sum())
        return r1, r2, 0.7 * r1 + 0.3 * r2
    return r1, None, r1


def parse_bool(value):
    return str(value).lower().strip() in ("true", "1", "yes")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--image", type=Path,
                    default=Path("data/fire_accessibility_source/images/train/base_0017_S1.png"))
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    image_path = (args.image if args.image.is_absolute() else root / args.image).resolve()

    # Prevent an accidental val/test evaluation during exploratory changes.
    allowed = (root / "data/fire_accessibility_source/images/train").resolve()
    if not image_path.is_relative_to(allowed):
        raise ValueError(f"P7-C only accepts source TRAIN images inside {allowed}")
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Cannot read {image_path}")
    shape = frame.shape[:2]

    p7_dir = root / "results/diagnostics/p7_multi_instance_r" / image_path.stem
    p7b_dir = root / "results/diagnostics/p7b_gt_instance_matching" / image_path.stem
    out_dir = root / "results/diagnostics/p7c_exclude_other_fires" / image_path.stem
    with (p7_dir / "instances.csv").open(encoding="utf-8", newline="") as f:
        pred = list(csv.DictReader(f))
    with (p7b_dir / "matched_instances.csv").open(encoding="utf-8", newline="") as f:
        matches = list(csv.DictReader(f))
    if not pred or len(matches) != len(pred):
        raise RuntimeError("P7 and P7-B records missing or counts differ")
    by_id = {int(row["p7_fire_id"]): row for row in matches}
    if len(by_id) != len(pred):
        raise RuntimeError("Duplicate P7 matching IDs")

    gt_file = root / "results/final/qr_synthetic_instances.csv"
    with gt_file.open(encoding="utf-8", newline="") as f:
        historical = [r for r in csv.DictReader(f) if r["image"] == image_path.name]
    gt_r_by_id = {int(r["instance_id"]): float(r["r"]) for r in historical}

    masks = {}
    for row in pred:
        fid = int(row["instance_id"])
        masks[fid] = load_mask(p7_dir / f"fire_{fid:02d}" / "fire_mask.png", shape)
    combined_all_fires = np.logical_or.reduce(list(masks.values()))

    out_dir.mkdir(parents=True, exist_ok=True)
    output = []
    visualization = []
    for row in pred:
        fid = int(row["instance_id"])
        one = p7_dir / f"fire_{fid:02d}"
        candidate = load_mask(one / "selected_obstacle_mask.png", shape)
        z1 = load_mask(one / "z1_mask.png", shape)
        z2 = load_mask(one / "z2_mask.png", shape)
        valid = parse_bool(row["z2_valid"])
        # This does not select a different candidate: it removes class-0 pixels
        # from the ORIGINAL FastSAM-selected candidate, and nothing else.
        other_fires = combined_all_fires & ~masks[fid]
        clean = candidate & ~combined_all_fires
        _, _, r_old = measure_r(candidate, z1, z2, valid)
        _, _, r_new = measure_r(clean, z1, z2, valid)
        if abs(r_old - float(row["r"])) > 1e-6:
            raise RuntimeError(f"P7 baseline mismatch for fire {fid}")

        rec = by_id.get(fid)
        if rec is None or not rec["gt_fire_id"]:
            raise RuntimeError(f"Missing GT matching for P7 fire {fid}")
        gt_id = int(rec["gt_fire_id"])
        if gt_id not in gt_r_by_id:
            raise RuntimeError(f"Missing historical GT r for fire {gt_id}")
        gt_r = gt_r_by_id[gt_id]
        area_others = int((candidate & other_fires).sum())
        area_others_in_zones = int((candidate & other_fires & (z1 | z2)).sum())
        record = {
            "p7_fire_id": fid, "gt_fire_id": gt_id,
            "match_iou": float(rec["fire_mask_iou_vs_full_gt"]),
            "r_gt": gt_r, "r_baseline": r_old, "r_clean_all_fire_pixels": r_new,
            "abs_error_baseline": abs(r_old - gt_r),
            "abs_error_clean": abs(r_new - gt_r),
            "selected_mask_pixels": int(candidate.sum()),
            "selected_mask_overlapping_other_fires": area_others,
            "selected_mask_overlapping_other_fires_in_zones": area_others_in_zones,
            "selected_mask_pixels_after_exclusion": int(clean.sum()),
        }
        output.append(record)
        # Left = original selected mask, right = same mask after removing ALL
        # other detected fire extinguishers. Purple = candidate, green = fire.
        tiles = []
        for m, description in ((candidate, "Original"), (clean, "Exclude fires")):
            im = frame.copy()
            im[m] = (0.60 * im[m] + 0.40 * np.array([255, 0, 255])).astype(np.uint8)
            im[masks[fid]] = (0.55 * im[masks[fid]] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
            cv2.putText(im, f"P7 {fid}->GT {gt_id}: {description}", (8, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(im)
        visualization.append(np.hstack(tiles))
        print(f"P7 fire {fid} -> GT {gt_id} | GT={gt_r:.3f} "
              f"baseline={r_old:.3f} after_excluding_fires={r_new:.3f} "
              f"other-fire overlap pixels={area_others_in_zones}")

    csv_path = out_dir / "per_instance.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0].keys()))
        writer.writeheader()
        writer.writerows(output)
    cv2.imwrite(str(out_dir / "visual_comparison.jpg"), np.vstack(visualization))
    mae_before = float(np.mean([r["abs_error_baseline"] for r in output]))
    mae_after = float(np.mean([r["abs_error_clean"] for r in output]))
    summary = {
        "scope": "One TRAIN image; post-processing only; not validation/test/end-to-end",
        "image": image_path.name,
        "instances": len(output),
        "mean_abs_error_baseline": mae_before,
        "mean_abs_error_after_excluding_fire_pixels": mae_after,
        "note": "Candidate ranking unchanged. Any remaining error may come from floors/background, unmarked objects, geometry, or incomplete obstacle labels. Do not use this to claim generalization."
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MAE on this TRAIN image: {mae_before:.4f} -> {mae_after:.4f}")
    print(f"Saved {csv_path} and visual_comparison.jpg")


if __name__ == "__main__":
    main()
