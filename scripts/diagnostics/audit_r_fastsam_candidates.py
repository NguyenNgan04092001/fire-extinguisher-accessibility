#!/usr/bin/env python3
"""P2-B diagnostic: inspect FastSAM obstacle candidates on v3 validation images.

Read-only with respect to the dataset, weights and production code. Uses GT fire
and GT obstacle masks to isolate the FastSAM/obstruction estimation stage. The
single-mask selection exactly mirrors scripts/r/compute_access_obstruction.py;
the union of all accepted masks is exploratory, NOT a validated replacement.

Run from repo root:
  python scripts/diagnostics/audit_r_fastsam_candidates.py --root .
Optional:
  python scripts/diagnostics/audit_r_fastsam_candidates.py --root . --split train
Do not select algorithm changes from --split test; reserve test for final eval.
"""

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

from scripts.r.compute_access_obstruction import create_access_zones
from scripts.r.evaluate_r_gt import load_gt_mask


def obstruction_score(mask, z1, z2, valid):
    a1 = int(z1.sum())
    if a1 == 0:
        raise ValueError("Z1 is empty")
    r1 = int((mask & z1).sum()) / a1
    if valid:
        a2 = int(z2.sum())
        if a2 == 0:
            raise ValueError("Z2 flagged valid but empty")
        r2 = int((mask & z2).sum()) / a2
        r = 0.7 * r1 + 0.3 * r2
    else:
        r2 = None
        r = r1  # Current implementation: fallback to r1, not zero.
    return r1, r2, r


def candidates_from_result(result, fire, z1, z2):
    """Exact filtering/ranking thresholds from compute_obstruction_mask()."""
    h, w = fire.shape
    img_area = h * w
    fire_area = int(fire.sum())
    zone_area = int(z1.sum() + z2.sum())
    all_rows, accepted = [], []

    polygons = [] if result.masks is None else result.masks.xy
    for idx, polygon in enumerate(polygons):
        pts = np.asarray(polygon, dtype=np.int32)
        reason = None
        if len(pts) < 3:
            reason = "invalid_polygon"
            mask = np.zeros((h, w), dtype=np.uint8)
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
        area = int(mask.sum())
        fire_inter = int((mask & fire).sum())
        z1_inter = int((mask & z1).sum())
        z2_inter = int((mask & z2).sum())
        fire_ratio = fire_inter / max(fire_area, 1)
        zone_inter = z1_inter + z2_inter
        specificity = zone_inter / max(area, 1)
        coverage = zone_inter / max(zone_area, 1)
        score = specificity * coverage
        if reason is None:
            if area < 250:
                reason = "area_under_250"
            elif area / img_area > 0.35:
                reason = "area_over_35pct"
            elif z1_inter == 0 and z2_inter == 0:
                reason = "outside_zones"
            elif fire_ratio > 0.40:
                reason = "fire_overlap_over_40pct"
            else:
                reason = "accepted"
        row = {
            "candidate_id": idx, "decision": reason, "area": area,
            "fire_overlap_ratio": fire_ratio, "z1_pixels": z1_inter,
            "z2_pixels": z2_inter, "specificity": specificity,
            "coverage": coverage, "score": score,
        }
        all_rows.append(row)
        if reason == "accepted":
            accepted.append({"id": idx, "mask": mask, "score": score})

    # Python's sort is stable, matching the production candidate order.
    accepted.sort(key=lambda c: c["score"], reverse=True)
    best = (accepted[0]["mask"] if accepted else np.zeros_like(fire))
    union = np.zeros_like(fire)
    for c in accepted:
        union |= c["mask"]
    return all_rows, accepted, best, union


def overlay(image, masks):
    out = image.copy()
    for m, color in masks:
        sel = m > 0
        if sel.any():
            out[sel] = (0.55 * out[sel] + 0.45 * np.array(color)).astype(np.uint8)
    return out


def panel(image, text, width=650, height=470):
    # Fit without changing the aspect ratio; add a label band.
    h, w = image.shape[:2]
    avail = height - 42
    k = min(width / w, avail / h)
    resized = cv2.resize(image, (max(1, round(w*k)), max(1, round(h*k))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    rh, rw = resized.shape[:2]
    yy = 42 + (avail - rh) // 2
    xx = (width - rw) // 2
    canvas[yy:yy+rh, xx:xx+rw] = resized
    cv2.putText(canvas, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (20, 20, 20), 2, cv2.LINE_AA)
    return canvas


def make_figure(image, fire, obstacle_gt, z1, z2, best, union,
                filename, gt_r, single_r, union_r):
    # BGR: GT obstacle blue; Z1 red; Z2 yellow; accepted masks green/magenta.
    p1 = panel(overlay(image, [(obstacle_gt, (255, 0, 0)), (fire, (0, 220, 0))]),
               f"GT obstacle (blue), fire (green) | r={gt_r:.3f}")
    p2 = panel(overlay(image, [(z2, (0, 220, 220)), (z1, (0, 0, 240)),
                               (fire, (0, 220, 0))]),
               "Z1 red / Z2 yellow / fire green")
    p3 = panel(overlay(image, [(best, (0, 220, 0))]),
               f"Best single candidate | r={single_r:.3f}")
    p4 = panel(overlay(image, [(union, (220, 0, 220))]),
               f"Union accepted candidates | r={union_r:.3f}")
    combined = np.vstack((np.hstack((p1, p2)), np.hstack((p3, p4))))
    cv2.imwrite(str(filename), combined)


def stats(y, yhat):
    if not y:
        return {"n": 0, "mae": None, "rmse": None, "pearson": None}
    a, b = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    corr = float(np.corrcoef(a, b)[0, 1]) if (
        len(a) > 1 and np.std(a) > 1e-12 and np.std(b) > 1e-12) else None
    return {"n": len(a), "mae": float(np.abs(a-b).mean()),
            "rmse": float(np.sqrt(np.mean((a-b)**2))), "pearson": corr}


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--fastsam", default="FastSAM-s.pt",
                        help="FastSAM checkpoint path or Ultralytics model name")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    from ultralytics import FastSAM

    manifest = root / "metadata/real_extension_v3.csv"
    if not manifest.exists():
        parser.error(f"Missing manifest: {manifest}")
    with manifest.open(encoding="utf-8", newline="") as f:
        selected = [x for x in csv.DictReader(f) if x["split"] == args.split]
    if not selected:
        parser.error(f"No {args.split} images in manifest")

    model_file = Path(args.fastsam)
    if model_file.exists():
        model_spec = str(model_file.resolve())
    elif (root / args.fastsam).exists():
        model_spec = str((root / args.fastsam).resolve())
    else:
        model_spec = args.fastsam  # May be downloaded by Ultralytics.

    if args.split == "test":
        print("CAUTION: test diagnostics are for reporting only, NOT model selection.")
    outdir = root / "results/diagnostics/r_fastsam_candidates" / args.split
    outdir.mkdir(parents=True, exist_ok=True)
    visdir = outdir / "visualizations"
    visdir.mkdir(exist_ok=True)
    model = FastSAM(model_spec)

    per_image, per_candidate = [], []
    for index, item in enumerate(selected, 1):
        name, scenario = item["file_name"], item["scenario"]
        # Prefer the original v3 location. P0 confirmed that the rebuilt
        # fire_accessibility_source also contains each v3 image in its fixed split.
        # This fallback reads existing files: it does NOT move or relabel images.
        original_image = root / "data/real_extension_v3/selected" / scenario / name
        source_image = root / "data/fire_accessibility_source/images" / args.split / name
        original_label = (root / "annotations/cvat_real_extension_v3" / args.split /
                          "labels" / f"{Path(name).stem}.txt")
        source_label = (root / "data/fire_accessibility_source/labels" / args.split /
                        f"{Path(name).stem}.txt")

        image_file = next((p for p in (original_image, source_image)
                           if p.is_file()), None)
        label_file = next((p for p in (original_label, source_label)
                           if p.is_file()), None)
        if image_file is None or label_file is None:
            raise FileNotFoundError(
                f"Missing data for {name} ({scenario}, {args.split}).\n"
                f"Image candidates: {original_image}, {source_image}\n"
                f"Label candidates: {original_label}, {source_label}"
            )
        if image_file == source_image:
            print(f"[PATH] {name}: using existing source dataset image")
        image = cv2.imread(str(image_file))
        if image is None:
            raise ValueError(f"Cannot read image: {image_file}")
        with label_file.open(encoding="utf-8") as f:
            label_classes = [int(float(line.split()[0])) for line in f if line.strip()]
        n_fire_gt = label_classes.count(0)
        n_obstacle_gt = label_classes.count(1)
        fire = load_gt_mask(label_file, image.shape, class_id=0)
        obst = load_gt_mask(label_file, image.shape, class_id=1)
        if not fire.any():
            raise ValueError(f"No GT fire mask: {label_file}")
        z1, z2, info = create_access_zones(fire)

        # Exactly one FastSAM call per image, same inference settings as baseline.
        result = model(str(image_file), device="cpu", retina_masks=True,
                       imgsz=1024, conf=0.25, iou=0.9, verbose=False)[0]
        audit, accepted, best, union = candidates_from_result(result, fire, z1, z2)
        gt_r1, gt_r2, gt_r = obstruction_score(obst, z1, z2, info["z2_valid"])
        single_r1, single_r2, single_r = obstruction_score(best, z1, z2, info["z2_valid"])
        union_r1, union_r2, union_r = obstruction_score(union, z1, z2, info["z2_valid"])
        row = {
            "file_name": name, "scenario": scenario, "split": args.split,
            "gt_fire_instances": n_fire_gt, "gt_obstacle_instances": n_obstacle_gt,
            "z2_valid": info["z2_valid"],
            "candidate_total": len(audit), "candidate_accepted": len(accepted),
            "selected_candidate_id": accepted[0]["id"] if accepted else "",
            "gt_r1": gt_r1, "gt_r2": gt_r2, "gt_r": gt_r,
            "single_r1": single_r1, "single_r2": single_r2, "single_r": single_r,
            "union_r1": union_r1, "union_r2": union_r2, "union_r": union_r,
            "single_abs_error": abs(single_r-gt_r),
            "union_abs_error": abs(union_r-gt_r),
        }
        per_image.append(row)
        for c in audit:
            per_candidate.append({"file_name": name, "scenario": scenario, **c})
        make_figure(image, fire, obst, z1, z2, best, union,
                    visdir / f"{Path(name).stem}.png", gt_r, single_r, union_r)
        print(f"[{index:02d}/{len(selected)}] {name} {scenario} "
              f"candidates={len(accepted)}/{len(audit)} "
              f"GT={gt_r:.3f} single={single_r:.3f} union={union_r:.3f}")

    fields = ["file_name", "scenario", "split", "gt_fire_instances",
              "gt_obstacle_instances", "z2_valid", "candidate_total",
              "candidate_accepted", "selected_candidate_id", "gt_r1", "gt_r2", "gt_r",
              "single_r1", "single_r2", "single_r", "union_r1", "union_r2", "union_r",
              "single_abs_error", "union_abs_error"]
    cfields = ["file_name", "scenario", "candidate_id", "decision", "area",
               "fire_overlap_ratio", "z1_pixels", "z2_pixels", "specificity",
               "coverage", "score"]
    write_csv(outdir / "per_image.csv", per_image, fields)
    write_csv(outdir / "candidate_decisions.csv", per_candidate, cfields)
    summary = {
        "scope": f"GT fire geometry + GT obstacle r, FastSAM on v3 {args.split}; NOT end-to-end",
        "split": args.split, "images": len(per_image),
        "single": stats([x["gt_r"] for x in per_image], [x["single_r"] for x in per_image]),
        "union_exploratory": stats([x["gt_r"] for x in per_image], [x["union_r"] for x in per_image]),
        "images_with_multiple_accepted_candidates": sum(x["candidate_accepted"] > 1 for x in per_image),
        "images_without_candidates": sum(x["candidate_accepted"] == 0 for x in per_image),
        "images_with_multiple_gt_fire_instances": sum(x["gt_fire_instances"] > 1 for x in per_image),
        "note": "For validation diagnostics only. Do not infer real-world safety or automatic end-to-end accuracy.",
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nP2-B FASTSAM CANDIDATE AUDIT")
    print("images:", summary["images"])
    print("single:", summary["single"])
    print("union_exploratory:", summary["union_exploratory"])
    print("multiple accepted:", summary["images_with_multiple_accepted_candidates"])
    print("no accepted candidate:", summary["images_without_candidates"])
    print("images with multiple GT extinguishers (union geometry limitation):",
          summary["images_with_multiple_gt_fire_instances"])
    print("Saved:", outdir)


if __name__ == "__main__":
    main()
