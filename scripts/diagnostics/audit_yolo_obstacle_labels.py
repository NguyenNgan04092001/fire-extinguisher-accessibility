#!/usr/bin/env python3
"""P2-F: read-only audit of class-1 YOLO segmentation labels.

Run from the fire-extinguisher-accessibility repository root:
    python scripts/diagnostics/audit_yolo_obstacle_labels.py --root .

This script does not train a model, change annotations, or tune on the test set.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
DATASETS = ("fire_accessibility_source", "fire_accessibility_augmented")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
FIELDS = (
    "dataset", "split", "source_type", "image", "base_family", "augmentation",
    "fire_instances", "obstacle_instances", "other_instances", "obstacle_polygon_area_fraction_sum",
    "empty_label", "image_exists", "label_exists",
)


def source_type(stem):
    if re.match(r"^base_\d+_S\d+$", stem, re.IGNORECASE):
        return "synthetic"
    if re.match(r"^base_\d+$", stem, re.IGNORECASE):
        return "base"
    if re.match(r"^real_\d+$", stem, re.IGNORECASE):
        return "supplementary"
    if re.match(r"^v3_\d+$", stem, re.IGNORECASE):
        return "v3"
    return "unknown"


def family(stem):
    # Augmented records share a parent ID with their original sample.
    parent = re.sub(r"_aug\d+$", "", stem, flags=re.IGNORECASE)
    match = re.match(r"^(base_\d+)_S\d+$", parent, re.IGNORECASE)
    # Base and its synthetic derivatives belong to the same source family.
    return match.group(1) if match else parent


def parse_label(path, issues, dataset, split):
    counts = Counter()
    obstacle_area_sum = 0.0
    if not path.is_file():
        return counts, obstacle_area_sum, False
    lines = [l.strip() for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    for line_number, line in enumerate(lines, 1):
        parts = line.split()
        try:
            class_float = float(parts[0])
            cls = int(class_float)
            if cls != class_float:
                raise ValueError("class id is not an integer")
            values = [float(x) for x in parts[1:]]
            if len(values) < 6 or len(values) % 2:
                raise ValueError("polygon must contain at least 3 XY vertices")
            if any(not 0 <= v <= 1 for v in values):
                raise ValueError("non-normalized polygon coordinates")
            xs, ys = values[0::2], values[1::2]
            area = abs(sum(xs[i] * ys[(i+1) % len(xs)] - xs[(i+1) % len(xs)] * ys[i]
                           for i in range(len(xs))) / 2.0)
            if area < 1e-8:
                issues.append([dataset, split, path.name, "DEGENERATE_POLYGON", line_number])
            counts[cls] += 1
            if cls == 1:
                obstacle_area_sum += area
            if cls not in (0, 1):
                issues.append([dataset, split, path.name, "UNEXPECTED_CLASS", cls])
        except (ValueError, IndexError) as exc:
            issues.append([dataset, split, path.name, "INVALID_LABEL", f"line {line_number}: {exc}"])
    return counts, obstacle_area_sum, len(lines) == 0


def scan(root, dataset, split, issues):
    folder = root / "data" / dataset
    images_dir = folder / "images" / split
    labels_dir = folder / "labels" / split
    if not images_dir.is_dir() or not labels_dir.is_dir():
        issues.append([dataset, split, str(folder), "MISSING_SPLIT_FOLDER", "images or labels folder absent"])
        return []
    imgs = {p.stem: p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    labels = {p.stem: p for p in labels_dir.glob("*.txt")}
    records = []
    for stem in sorted(set(imgs) | set(labels)):
        if stem not in imgs:
            issues.append([dataset, split, stem, "MISSING_IMAGE", ""])
        if stem not in labels:
            issues.append([dataset, split, stem, "MISSING_LABEL", ""])
        parent = re.sub(r"_aug\d+$", "", stem, flags=re.IGNORECASE)
        aug = parent != stem
        cls_counts, obs_area, empty = parse_label(labels.get(stem, Path("/nonexistent")), issues, dataset, split)
        records.append({
            "dataset": dataset, "split": split, "source_type": source_type(parent),
            "image": imgs[stem].name if stem in imgs else stem,
            "base_family": family(stem), "augmentation": int(aug),
            "fire_instances": cls_counts[0], "obstacle_instances": cls_counts[1],
            "other_instances": sum(v for k, v in cls_counts.items() if k not in (0, 1)),
            "obstacle_polygon_area_fraction_sum": round(obs_area, 8),
            "empty_label": int(empty), "image_exists": int(stem in imgs),
            "label_exists": int(stem in labels),
        })
    return records


def summarize(records):
    group_stats = defaultdict(lambda: dict(images=0, fire_instances=0, obstacle_instances=0,
                                          obstacle_positive_images=0, empty_labels=0,
                                          unique_families=set()))
    for r in records:
        k = (r["dataset"], r["split"], r["source_type"])
        x = group_stats[k]
        x["images"] += r["image_exists"]
        x["fire_instances"] += r["fire_instances"]
        x["obstacle_instances"] += r["obstacle_instances"]
        x["obstacle_positive_images"] += int(r["obstacle_instances"] > 0)
        x["empty_labels"] += r["empty_label"]
        x["unique_families"].add(r["base_family"])
    out = []
    for (dataset, split, src), x in sorted(group_stats.items()):
        out.append({"dataset": dataset, "split": split, "source_type": src,
                    "images": x["images"], "fire_instances": x["fire_instances"],
                    "obstacle_instances": x["obstacle_instances"],
                    "obstacle_positive_images": x["obstacle_positive_images"],
                    "empty_labels": x["empty_labels"], "unique_families": len(x["unique_families"])})
    return out


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "results/diagnostics/yolo_obstacle_label_audit"
    out.mkdir(parents=True, exist_ok=True)

    issues = []
    records = []
    for dataset in DATASETS:
        for split in SPLITS:
            records += scan(root, dataset, split, issues)

    sums = summarize(records)
    write_csv(out / "per_image.csv", FIELDS, records)
    write_csv(out / "by_source_and_split.csv", (
        "dataset", "split", "source_type", "images", "fire_instances",
        "obstacle_instances", "obstacle_positive_images", "empty_labels", "unique_families"), sums)
    write_csv(out / "issues.csv", ("dataset", "split", "item", "issue", "detail"),
              [dict(zip(("dataset", "split", "item", "issue", "detail"), x)) for x in issues])

    summary = {
        "scope": "Read-only YOLO label audit. Counts do not establish model performance or label quality.",
        "by_source_and_split": sums,
        "issues": dict(Counter(x[3] for x in issues)),
        "files_scanned": len(records),
        "observations": [
            "Photometric augmentation increases image frequency without adding independent scenes.",
            "Positive class-1 polygon labels are potential obstacles, not automatically functional access obstructions.",
            "Inspect qualitative label accuracy and training checkpoint/class-wise metrics separately."
        ]
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("P2-F YOLO OBSTACLE TRAINING LABEL AUDIT")
    print(f"Files scanned: {len(records)}")
    for row in sums:
        print(f"{row['dataset']:30} {row['split']:5} {row['source_type']:13} "
              f"images={row['images']:4} obstacle_images={row['obstacle_positive_images']:4} "
              f"obstacle_instances={row['obstacle_instances']:4}")
    print("Issues:", summary["issues"])
    print("Saved:", out)


if __name__ == "__main__":
    main()
