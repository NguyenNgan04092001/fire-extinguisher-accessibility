#!/usr/bin/env python3
"""P2-A: read-only audit of the GT-derived access-zone geometry (Z1, Z2, r).

Run from repository root:
    python scripts/diagnostics/audit_r_geometry.py --root .

Requires the existing project environment (numpy, opencv, ultralytics).
Uses the project's OWN create_access_zones implementation, and never runs
model inference or changes the historical data/model.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def find_synthetic_image(root, stem):
    bases = [
        root / "data/cvat_synthetic/images",
        root / "data/fire_accessibility_source/images/train",
    ]
    for base in bases:
        for ext in IMAGE_EXTENSIONS:
            path = base / (stem + ext)
            if path.is_file():
                return path
    return None


def read_yolo_polygons(path, h, w):
    records = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        vals = raw.strip().split()
        if not vals:
            continue
        try:
            cls = int(float(vals[0]))
            coords = np.asarray([float(v) for v in vals[1:]], dtype=np.float32)
            if coords.size < 6 or coords.size % 2:
                raise ValueError("polygon needs at least 3 coordinate pairs")
            coords = coords.reshape(-1, 2)
            xy = np.empty_like(coords, dtype=np.int32)
            xy[:, 0] = np.clip(np.round(coords[:, 0] * w), 0, w - 1)
            xy[:, 1] = np.clip(np.round(coords[:, 1] * h), 0, h - 1)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [xy], 1)
            records.append((cls, mask))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Malformed label: {path}:{line_no}: {exc}") from exc
    return records


def read_history(root):
    candidates = [
        root / "results/final/qr_synthetic_instances.csv",
        root / "outputs/qr_synthetic_instances.csv",
    ]
    for path in candidates:
        if path.exists():
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                values = {(row["image"], int(row["instance_id"])): row for row in reader}
            return path, values
    return None, {}


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))

    from scripts.r.compute_access_obstruction import create_access_zones

    synthetic_dir = root / "annotations/cvat_synthetic/labels/train"
    base_label_dir = root / "annotations/cvat_base/labels/train"
    label_files = sorted(synthetic_dir.glob("*.txt"))
    if not label_files:
        raise SystemExit(f"No synthetic labels found at: {synthetic_dir}")

    history_path, history = read_history(root)
    rows = []
    issues = []
    errors = defaultdict(list)
    counts = Counter()
    max_diff = 0.0

    for synthetic_label in label_files:
        stem = synthetic_label.stem
        image_path = find_synthetic_image(root, stem)
        if image_path is None:
            issues.append({"severity": "ERROR", "image": stem, "instance_id": "", "issue": "synthetic_image_missing", "detail": "No image in known source locations"})
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            issues.append({"severity": "ERROR", "image": image_path.name, "instance_id": "", "issue": "image_unreadable", "detail": str(image_path)})
            continue

        h, w = image.shape[:2]
        base_id = stem.split("_S", 1)[0]
        base_label = base_label_dir / f"{base_id}.txt"
        if not base_label.exists():
            issues.append({"severity": "ERROR", "image": image_path.name, "instance_id": "", "issue": "base_label_missing", "detail": str(base_label)})
            continue

        fire_objects = [mask for cls, mask in read_yolo_polygons(base_label, h, w) if cls == 0]
        obs_objects = [mask for cls, mask in read_yolo_polygons(synthetic_label, h, w) if cls == 1]
        obs = np.zeros((h, w), dtype=np.uint8)
        for mask in obs_objects:
            obs |= mask

        counts["images_processed"] += 1
        for instance_id, fire in enumerate(fire_objects, 1):
            counts["instances_processed"] += 1
            if int(fire.sum()) == 0:
                issues.append({"severity": "ERROR", "image": image_path.name, "instance_id": instance_id, "issue": "empty_fire_mask", "detail": ""})
                continue

            z1, z2, info = create_access_zones(fire)
            area1 = int((z1 > 0).sum())
            area2 = int((z2 > 0).sum())
            inter_zones = int(((z1 > 0) & (z2 > 0)).sum())
            z2_valid = bool(info["z2_valid"])
            counts["z2_valid" if z2_valid else "z2_invalid"] += 1
            counts["multi_obstacle_instances" if len(obs_objects) > 1 else "single_or_zero_obstacle_instances"] += 1

            if area1 == 0:
                issues.append({"severity": "ERROR", "image": image_path.name, "instance_id": instance_id, "issue": "empty_Z1", "detail": "r1 denominator is zero"})
            if z2_valid and area2 == 0:
                issues.append({"severity": "ERROR", "image": image_path.name, "instance_id": instance_id, "issue": "valid_Z2_has_zero_area", "detail": "r2 denominator is zero"})
            if inter_zones:
                issues.append({"severity": "ERROR", "image": image_path.name, "instance_id": instance_id, "issue": "Z1_Z2_overlap", "detail": str(inter_zones)})
            if not z2_valid:
                issues.append({"severity": "INFO", "image": image_path.name, "instance_id": instance_id, "issue": "Z2_fallback_r_equals_r1", "detail": f"visibility={info['z2_visibility']:.4f}"})

            q = float((fire & obs).sum() / max(int(fire.sum()), 1))
            r1 = float((z1 & obs).sum() / max(area1, 1))
            r2 = float((z2 & obs).sum() / max(area2, 1))
            r = float(0.7 * r1 + 0.3 * r2 if z2_valid else r1)
            prior = history.get((image_path.name, instance_id))
            deviations = {}
            if prior is not None:
                counts["matched_historical"] += 1
                for field, value in (("q", q), ("r1", r1), ("r2", r2), ("r", r)):
                    try:
                        diff = abs(value - float(prior[field]))
                        deviations[field] = diff
                        errors[field].append(diff)
                        max_diff = max(max_diff, diff)
                        if diff > args.tolerance:
                            issues.append({"severity": "WARNING", "image": image_path.name, "instance_id": instance_id, "issue": f"historical_{field}_mismatch", "detail": f"current={value:.8f}; historical={prior[field]}; diff={diff:.8f}"})
                    except (ValueError, KeyError):
                        issues.append({"severity": "WARNING", "image": image_path.name, "instance_id": instance_id, "issue": f"historical_{field}_missing", "detail": ""})
            else:
                issues.append({"severity": "WARNING", "image": image_path.name, "instance_id": instance_id, "issue": "instance_missing_in_history", "detail": ""})

            rows.append({
                "image": image_path.name, "base": base_id, "instance_id": instance_id,
                "fire_area": int(fire.sum()), "obstacle_area": int(obs.sum()),
                "obstacle_object_count": len(obs_objects), "z1_area": area1,
                "z2_area": area2, "z1_z2_overlap": inter_zones,
                "z2_visibility": float(info["z2_visibility"]), "z2_valid": int(z2_valid),
                "q_gt": q, "r1": r1, "r2": r2, "r": r,
                "historical_found": int(prior is not None),
                "max_abs_diff_vs_history": max(deviations.values(), default=""),
            })

    if not rows:
        raise SystemExit("No rows processed; inspect dataset paths and labels.")
    if history:
        new_keys = {(x["image"], x["instance_id"]) for x in rows}
        absent_keys = set(history) - new_keys
        for image, instance_id in sorted(absent_keys):
            issues.append({"severity": "WARNING", "image": image, "instance_id": instance_id, "issue": "historical_instance_not_recomputed", "detail": ""})

    out = root / "results/diagnostics/r_geometry"
    instance_columns = list(rows[0].keys())
    write_csv(out / "instance_geometry.csv", rows, instance_columns)
    write_csv(out / "issues.csv", issues, ["severity", "image", "instance_id", "issue", "detail"])
    summary = {
        "scope": "GT-derived geometry on synthetic images. NOT end-to-end automatic and NOT held-out validation.",
        "synthetic_label_files": len(label_files),
        "images_processed": counts["images_processed"],
        "instances_processed": counts["instances_processed"],
        "z2_valid_instances": counts["z2_valid"],
        "z2_invalid_instances": counts["z2_invalid"],
        "multi_obstacle_instances": counts["multi_obstacle_instances"],
        "historical_csv": str(history_path) if history_path else None,
        "historical_instances": len(history),
        "matched_historical": counts["matched_historical"],
        "max_abs_diff_vs_historical": max_diff if history else None,
        "issues_by_severity": dict(Counter(x["severity"] for x in issues)),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("P2-A ACCESS ZONE / r GEOMETRY AUDIT")
    for key, val in summary.items():
        print(f"{key}: {val}")
    print(f"Reports saved at: {out}")
    print("Interpretation: verifies geometry + consistency, not whether the regions model physical access accurately.")


if __name__ == "__main__":
    main()
