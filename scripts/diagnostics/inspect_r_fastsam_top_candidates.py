#!/usr/bin/env python3
"""P2-C: make inspectable FastSAM candidate galleries for v3 validation images.

No modifications to training, annotations, model weights, or original evaluator.
The purpose is *manual error diagnosis*, not tuning thresholds against test data.

Run from repository root (after installing the previous P2-B script):
    python scripts/diagnostics/inspect_r_fastsam_top_candidates.py --root .

Optional:
    python scripts/diagnostics/inspect_r_fastsam_top_candidates.py --root . --top 12

Outputs to results/diagnostics/r_fastsam_candidate_review/val/:
    <stem>_top_candidates.jpg   contact sheet (one panel per accepted mask)
    <stem>_overview.jpg         GT obstacle, zones, and baseline top mask
    candidate_review_template.csv   top candidates with empty review fields
    summary.json

Every image is required to be in the manifest's validation split.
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
from scripts.diagnostics.audit_r_fastsam_candidates import (
    candidates_from_result,
    obstruction_score,
)

DEFAULT_IMAGES = ("v3_0018.png", "v3_0022.png", "v3_0027.png")


def choose_existing(*paths):
    for p in paths:
        if p.is_file():
            return p
    return None


def get_paths(root, row):
    name = row["file_name"]
    split = row["split"]
    scenario = row["scenario"]
    stem = Path(name).stem
    img1 = root / "data/real_extension_v3/selected" / scenario / name
    img2 = root / "data/fire_accessibility_source/images" / split / name
    label1 = root / "annotations/cvat_real_extension_v3" / split / "labels" / (stem + ".txt")
    label2 = root / "data/fire_accessibility_source/labels" / split / (stem + ".txt")
    ip = choose_existing(img1, img2)
    lp = choose_existing(label1, label2)
    if ip is None or lp is None:
        raise FileNotFoundError(f"Missing image or label: {name}\nimages: {img1}; {img2}\nlabels: {label1}; {label2}")
    return ip, lp


def blend(out, mask, bgr, alpha):
    sel = mask.astype(bool)
    if np.any(sel):
        out[sel] = ((1-alpha) * out[sel] + alpha * np.asarray(bgr)).astype(np.uint8)


def overlay(image, fire, z1, z2, candidate=None, obstacle_gt=None):
    """BGR overlay: zones red/yellow, fire contour green, candidate magenta."""
    out = image.copy()
    blend(out, z2, (0, 215, 215), 0.22)
    blend(out, z1, (0, 0, 240), 0.22)
    if obstacle_gt is not None:
        blend(out, obstacle_gt, (255, 80, 0), 0.52)
    if candidate is not None:
        blend(out, candidate, (220, 0, 220), 0.56)
    contours, _ = cv2.findContours(fire.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 3)
    return out


def panel(image, header, subheader, width=470, height=595):
    bg = np.full((height, width, 3), 246, np.uint8)
    cv2.putText(bg, header, (10, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.61, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(bg, subheader, (10, 53), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (35, 35, 35), 1, cv2.LINE_AA)
    h, w = image.shape[:2]
    usable_h = height - 68
    scale = min(width/w, usable_h/h)
    rw = max(1, round(scale*w))
    rh = max(1, round(scale*h))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(image, (rw, rh), interpolation=interp)
    xx = (width-rw)//2
    yy = 68 + (usable_h-rh)//2
    bg[yy:yy+rh, xx:xx+rw] = small
    return bg


def make_sheet(panels, cols=4):
    if not panels:
        raise ValueError("No panels")
    h, w = panels[0].shape[:2]
    rows = (len(panels) + cols - 1)//cols
    result = np.full((rows*h, cols*w, 3), 246, np.uint8)
    for i, image in enumerate(panels):
        y, x = divmod(i, cols)
        result[y*h:(y+1)*h, x*w:(x+1)*w] = image
    return result


def write_csv(path, data, keys):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--top", type=int, default=12, help="Accepted masks shown per image")
    parser.add_argument("--names", nargs="+", default=list(DEFAULT_IMAGES), help="Validation image filenames")
    parser.add_argument("--fastsam", default="FastSAM-s.pt")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    root = args.root.expanduser().resolve()

    meta = root / "metadata/real_extension_v3.csv"
    with meta.open(encoding="utf-8", newline="") as f:
        by_name = {row["file_name"]: row for row in csv.DictReader(f)}
    for name in args.names:
        if name not in by_name:
            parser.error(f"Unknown v3 image: {name}")
        if by_name[name]["split"] != "val":
            parser.error(f"Refusing {name}: its split is not validation")

    from ultralytics import FastSAM
    checkpoint = Path(args.fastsam)
    if checkpoint.exists():
        model_spec = str(checkpoint.resolve())
    elif (root/checkpoint).exists():
        model_spec = str((root/checkpoint).resolve())
    else:
        model_spec = args.fastsam
    model = FastSAM(model_spec)
    output = root / "results/diagnostics/r_fastsam_candidate_review/val"
    output.mkdir(parents=True, exist_ok=True)

    review = []
    summaries = []
    for idx, name in enumerate(args.names, 1):
        meta_row = by_name[name]
        img_file, label_file = get_paths(root, meta_row)
        img = cv2.imread(str(img_file))
        if img is None:
            raise ValueError(f"Could not read {img_file}")
        fire = load_gt_mask(label_file, img.shape, 0)
        obs_gt = load_gt_mask(label_file, img.shape, 1)
        if not fire.any():
            raise RuntimeError(f"No extinguisher GT for {name}")
        z1, z2, info = create_access_zones(fire)
        result = model(str(img_file), device="cpu", retina_masks=True,
                       imgsz=1024, conf=0.25, iou=0.9, verbose=False)[0]
        allrows, accepted, best, union = candidates_from_result(result, fire, z1, z2)
        audits = {r["candidate_id"]: r for r in allrows}
        gt_r = obstruction_score(obs_gt, z1, z2, info["z2_valid"])[2]
        base_r = obstruction_score(best, z1, z2, info["z2_valid"])[2]

        title = f"{Path(name).stem} | {meta_row['scenario']}"
        p1 = panel(overlay(img, fire, z1, z2, obstacle_gt=obs_gt),
                   "GT obstacle blue / Z1 red / Z2 yellow", f"{title} | GT r={gt_r:.3f}")
        p2 = panel(overlay(img, fire, z1, z2, candidate=best),
                   "Baseline best mask magenta", f"{title} | single r={base_r:.3f}")
        cv2.imwrite(str(output / f"{Path(name).stem}_overview.jpg"),
                    make_sheet([p1, p2], cols=2), [cv2.IMWRITE_JPEG_QUALITY, 93])

        panels = []
        for rank, item in enumerate(accepted[:args.top], 1):
            row = audits[item["id"]]
            mask = item["mask"]
            r = obstruction_score(mask, z1, z2, info["z2_valid"])[2]
            area_pct = row["area"] / max(img.shape[0]*img.shape[1], 1) * 100
            header = f"#{rank:02d} | id={item['id']} | score={row['score']:.4f}"
            sub = f"r={r:.3f}  area={area_pct:.1f}%  fireOv={row['fire_overlap_ratio']:.2f}"
            panels.append(panel(overlay(img, fire, z1, z2, candidate=mask), header, sub))
            review.append({
                "file_name": name, "scenario": meta_row["scenario"],
                "rank": rank, "candidate_id": item["id"],
                "score": round(row["score"], 8),
                "mask_area_fraction": round(area_pct/100, 6),
                "fire_overlap_ratio": round(row["fire_overlap_ratio"], 6),
                "z1_pixels": row["z1_pixels"], "z2_pixels": row["z2_pixels"],
                "r_single_candidate": round(r, 6),
                # Leave user review fields empty: no automatic semantic conclusions.
                "visual_category": "",
                "functional_obstacle": "",
                "notes": "",
            })
        if panels:
            cv2.imwrite(str(output / f"{Path(name).stem}_top_candidates.jpg"),
                        make_sheet(panels), [cv2.IMWRITE_JPEG_QUALITY, 93])

        summaries.append({"file_name": name, "scenario": meta_row["scenario"],
                          "candidates_total": len(allrows), "accepted": len(accepted),
                          "gallery_count": len(panels), "gt_r": round(gt_r, 6),
                          "baseline_single_r": round(base_r, 6)})
        print(f"[{idx}/{len(args.names)}] {name}: total={len(allrows)} "
              f"accepted={len(accepted)} gallery={len(panels)} | "
              f"GT={gt_r:.3f}, single={base_r:.3f}")

    keys = ["file_name", "scenario", "rank", "candidate_id", "score",
            "mask_area_fraction", "fire_overlap_ratio", "z1_pixels", "z2_pixels",
            "r_single_candidate", "visual_category", "functional_obstacle", "notes"]
    write_csv(output / "candidate_review_template.csv", review, keys)
    (output / "summary.json").write_text(json.dumps({
        "purpose": "Manual audit of FastSAM accepted candidate semantics on validation",
        "not_for_model_selection_from_test": True,
        "images": summaries,
        "notes": "Masks shown for human review; no labels or score thresholds assigned automatically."
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nP2-C MASK GALLERY")
    print(f"Saved: {output}")
    print("Upload the *_top_candidates.jpg sheets and candidate_review_template.csv.")


if __name__ == "__main__":
    main()
