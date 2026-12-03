#!/usr/bin/env python3
"""P3-A: create an independent, blinded review of 61 accessibility labels.

Reads historical labels only for image/instance keys; does NOT expose labels,
q, r, or scenario to a reviewer. Does not modify training annotations/results.

Run from repository root:
    python scripts/diagnostics/prepare_accessibility_blind_review.py --root .

Outputs:
    results/diagnostics/accessibility_label_review/reviewer_sheet.csv
    results/diagnostics/accessibility_label_review/images/A001.jpg ...
    results/diagnostics/accessibility_label_review/PRIVATE_original_label_key.csv

Provide only reviewer_sheet.csv + images/ to a second reviewer, NEVER the PRIVATE key.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_image(root, name):
    paths = [
        root / "data/fire_accessibility_source/images/train" / name,
        root / "data/cvat_synthetic/images" / name,
    ]
    for p in paths:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Synthetic image missing: {name}. Tried: {paths}")


def get_fire_bboxes(root, name, width, height):
    m = re.fullmatch(r"(base_\d{4})_S[123]", Path(name).stem)
    if m is None:
        raise ValueError(f"Unrecognized synthetic image filename: {name}")
    base = m.group(1)
    label = root / "annotations/cvat_base/labels/train" / f"{base}.txt"
    if not label.is_file():
        raise FileNotFoundError(f"Base label missing: {label}")

    bboxes = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        p = line.strip().split()
        if not p or int(float(p[0])) != 0:
            continue
        coords = [float(x) for x in p[1:]]
        if len(coords) < 6 or len(coords) % 2 != 0:
            raise ValueError(f"Invalid polygon {label}:{line_number}")
        poly = np.array(coords, dtype=float).reshape(-1, 2)
        if not np.all(np.isfinite(poly)) or np.any(poly < 0) or np.any(poly > 1):
            raise ValueError(f"Invalid normalized coordinates {label}:{line_number}")
        x1 = int(np.clip(np.floor(poly[:, 0].min() * width), 0, width - 1))
        y1 = int(np.clip(np.floor(poly[:, 1].min() * height), 0, height - 1))
        x2 = int(np.clip(np.ceil(poly[:, 0].max() * width), 0, width - 1))
        y2 = int(np.clip(np.ceil(poly[:, 1].max() * height), 0, height - 1))
        bboxes.append((x1, y1, x2, y2))
    return bboxes


def make_visual(image, bbox, anonymized_id, limit=1000):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    out = image.copy()
    thickness = max(2, round(min(h, w) / 250))
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), thickness)
    # A rectangle localizes the target without overlaying GT obstacles or features.
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, anonymized_id, (max(4, x1), max(25, y1 - 7)), font,
                0.75, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, anonymized_id, (max(4, x1), max(25, y1 - 7)), font,
                0.75, (50, 240, 50), 2, cv2.LINE_AA)
    scale = min(1.0, limit / max(w, h))
    if scale < 1:
        out = cv2.resize(out, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return out


def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional output folder. Default: results/diagnostics/accessibility_label_review")
    args = ap.parse_args()
    root = args.root.resolve()
    out = (args.out if args.out is not None else
           root / "results/diagnostics/accessibility_label_review").resolve()
    out_img = out / "images"
    out_img.mkdir(parents=True, exist_ok=True)

    historical_candidates = [
        root / "results/final/accessibility_gt.csv",
        root / "outputs/accessibility_gt/accessibility_gt_template.csv",
    ]
    historical = next((p for p in historical_candidates if p.is_file()), None)
    if historical is None:
        raise FileNotFoundError(f"Historical labels not found. Tried: {historical_candidates}")
    rows = read_csv(historical)
    if len(rows) != 61:
        raise ValueError(f"Expected 61 historical instances, got {len(rows)} in {historical}")

    keys = [(r["image"], int(r["instance_id"])) for r in rows]
    if len(set(keys)) != 61:
        raise ValueError("Duplicate image/instance_id keys in historical labels")
    old_distribution = Counter(r.get("accessibility_gt", "") for r in rows)
    if any(r.get("accessibility_gt", "") not in {"0", "1", "2"} for r in rows):
        raise ValueError(f"Historical labels must be 0/1/2, observed: {old_distribution}")

    review = []
    private_key = []
    last_name = None
    bboxes = []
    image = None
    for n, row in enumerate(rows, 1):
        name = row["image"]
        iid = int(row["instance_id"])
        if name != last_name:
            impath = get_image(root, name)
            image = cv2.imread(str(impath))
            if image is None:
                raise ValueError(f"Cannot read image: {impath}")
            bboxes = get_fire_bboxes(root, name, image.shape[1], image.shape[0])
            last_name = name
        if not 1 <= iid <= len(bboxes):
            raise ValueError(f"Instance ID {iid} out of range for {name}; count={len(bboxes)}")
        anonymous_id = f"A{n:03d}"
        filename = anonymous_id + ".jpg"
        if not cv2.imwrite(str(out_img / filename),
                           make_visual(image, bboxes[iid-1], anonymous_id)):
            raise IOError(f"Failed to write image {filename}")
        # Deliberately no q/r/old label/scenario/source filename in the review sheet.
        review.append({
            "review_id": anonymous_id,
            "image_for_review": filename,
            "reviewer_label_0_1_2_U": "",
            "confidence_high_medium_low": "",
            "visible_evidence": "",
            "uncertainty_reason": "",
            "reviewer_code": "",
        })
        private_key.append({
            "review_id": anonymous_id,
            "image": name,
            "instance_id": iid,
            "original_accessibility_gt": row["accessibility_gt"],
        })

    public_csv = out / "reviewer_sheet.csv"
    private_csv = out / "PRIVATE_original_label_key.csv"
    # Never silently replace a completed human annotation sheet.
    if public_csv.exists():
        prev = read_csv(public_csv)
        if any(r.get("reviewer_label_0_1_2_U", "").strip() for r in prev):
            raise FileExistsError(f"Reviewer sheet already contains labels; refusing overwrite: {public_csv}")
    save_csv(public_csv, review, list(review[0]))
    save_csv(private_csv, private_key, list(private_key[0]))
    summary = {
        "historical_file": str(historical),
        "review_images": len(review),
        "unique_synthetic_images": len(set(name for name, iid in keys)),
        "historical_class_distribution": dict(old_distribution),
        "blinded_to_old_label_and_qr": True,
        "note": "Visual review cannot prove physical accessibility. U means indeterminate.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print("P3-A INDEPENDENT ACCESSIBILITY REVIEW PREPARATION")
    print(f"Instances: {len(review)}, source images: {summary['unique_synthetic_images']}")
    print(f"Historical class distribution: {dict(old_distribution)}")
    print(f"Reviewer sheet: {public_csv}")
    print(f"Images: {out_img}")
    print(f"PRIVATE key (do not send to reviewer): {private_csv}")
    print("IMPORTANT: Never edit original GT as part of this preparation.")


if __name__ == "__main__":
    main()
