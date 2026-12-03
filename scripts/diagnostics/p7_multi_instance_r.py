#!/usr/bin/env python3
"""P7: per-instance r computation for every YOLO-detected fire extinguisher.

Read-only inference experiment. Baseline FastSAM single-mask logic is imported
unchanged from scripts/r/compute_access_obstruction.py. No q estimation: q needs
an amodal/full extinguisher mask, unavailable from ordinary YOLO segmentation.

Run at the repository root:
    python scripts/diagnostics/p7_multi_instance_r.py --root . \
        --image data/fire_accessibility_source/images/train/base_0017_S1.png

This script deliberately avoids GT labels, metric claims, and test-set tuning.
"""

import argparse
import csv
import json
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root")
    parser.add_argument("--image", type=Path, required=True, help="RGB image path (relative to project root or absolute)")
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"), help="YOLO .pt path")
    parser.add_argument("--fastsam", type=Path, default=Path("FastSAM-s.pt"), help="FastSAM .pt path")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO fire detection confidence")
    parser.add_argument("--output", type=Path, default=Path("results/diagnostics/p7_multi_instance_r"))
    return parser.parse_args()


def resolve(root, p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else root / p


def main():
    args = parse_args()
    root = args.root.expanduser().resolve()
    image_path = resolve(root, args.image)
    model_path = resolve(root, args.model)
    fastsam_path = resolve(root, args.fastsam)
    output_dir = resolve(root, args.output) / image_path.stem

    for p in (image_path, model_path, fastsam_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")
    if not (0 < args.conf <= 1):
        raise ValueError("--conf must be in (0, 1]")

    sys.path.insert(0, str(root))
    import cv2
    import numpy as np
    from ultralytics import YOLO, FastSAM
    from scripts.r.compute_access_obstruction import (
        create_access_zones,
        create_visualization,
        compute_obstruction_mask,
        save_binary_mask,
    )

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    h, w = image.shape[:2]

    detector = YOLO(str(model_path))
    prediction = detector.predict(
        source=str(image_path), imgsz=640, conf=args.conf,
        device="cpu", verbose=False,
    )[0]
    if prediction.boxes is None or prediction.masks is None:
        raise RuntimeError("No segmentation masks returned; no r values were assigned")

    boxes = prediction.boxes
    polygons = prediction.masks.xy
    if len(polygons) != len(boxes):
        raise RuntimeError("Mismatch between detection boxes and segmentation masks")
    ids = [i for i, cls in enumerate(boxes.cls) if int(cls) == 0]
    if not ids:
        raise RuntimeError("No fire_extinguisher class-0 detection; no r values were assigned")

    # The original algorithm uses the original segmentation polygon, not the bbox.
    # Keep the same conversion as compute_access_obstruction.predict_fire_mask.
    ids = sorted(ids, key=lambda i: float(boxes.conf[i]), reverse=True)
    fastsam_model = FastSAM(str(fastsam_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for instance_idx, detection_id in enumerate(ids, 1):
        xy = np.asarray(polygons[detection_id], dtype=np.float32)
        if len(xy) < 3:
            print(f"[WARN] YOLO detection {detection_id}: invalid polygon, skipped")
            continue
        poly = xy.astype(np.int32)
        fire_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(fire_mask, [poly], 1)
        if int(fire_mask.sum()) == 0:
            print(f"[WARN] YOLO detection {detection_id}: empty mask, skipped")
            continue

        z1, z2, info = create_access_zones(fire_mask)
        if int(z1.sum()) == 0:
            print(f"[WARN] YOLO detection {detection_id}: empty Z1, skipped")
            continue

        # Baseline exactly as in the original pipeline. FastSAM is rerun for each
        # extinguisher; this prioritizes comparability over inference speed.
        obstacle_mask, candidate = compute_obstruction_mask(
            image_path, fire_mask, z1, z2, fastsam_model=fastsam_model
        )
        overlap1 = int((obstacle_mask & z1).sum())
        overlap2 = int((obstacle_mask & z2).sum())
        r1 = overlap1 / int(z1.sum())
        if info["z2_valid"] and int(z2.sum()) > 0:
            r2 = overlap2 / int(z2.sum())
            r = 0.7 * r1 + 0.3 * r2
        else:
            r2 = None
            r = r1  # original fallback; not proof that the approach is safe

        out_i = output_dir / f"fire_{instance_idx:02d}"
        out_i.mkdir(exist_ok=True)
        save_binary_mask(out_i / "fire_mask.png", fire_mask)
        save_binary_mask(out_i / "z1_mask.png", z1)
        save_binary_mask(out_i / "z2_mask.png", z2)
        save_binary_mask(out_i / "selected_obstacle_mask.png", obstacle_mask)

        vis = create_visualization(image, fire_mask, z1, z2)
        idxs = obstacle_mask.astype(bool)
        if idxs.any():
            # BGR purple for selected FastSAM region.
            vis[idxs] = np.clip(0.55 * vis[idxs] + 0.45 * np.array([255, 0, 255]), 0, 255).astype(np.uint8)
        cv2.putText(vis, f"Fire {instance_idx}: r={r:.3f}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, f"Fire {instance_idx}: r={r:.3f}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_i / "zones_and_obstacle.jpg"), vis)

        row = {
            "image": image_path.name,
            "instance_id": instance_idx,
            "yolo_detection_id": detection_id,
            "fire_confidence": float(boxes.conf[detection_id]),
            "r1": float(r1),
            "r2": None if r2 is None else float(r2),
            "r": float(r),
            "z1_area": int(z1.sum()),
            "z2_area": int(z2.sum()),
            "z2_valid": bool(info["z2_valid"]),
            "fastsam_mask_id": None if candidate is None else int(candidate["id"]),
            "obstacle_status": "no_mask_selected" if candidate is None else "selected_one_mask",
            "estimation_mode": "predicted_fire_and_single_fastsam_obstacle",
        }
        records.append(row)
        print(f"[fire {instance_idx}/{len(ids)}] conf={row['fire_confidence']:.3f} "
              f"r={r:.3f}, z2_valid={row['z2_valid']}, "
              f"FastSAM={row['fastsam_mask_id']}")

    if not records:
        raise RuntimeError("All fire masks invalid; no r output saved")
    keys = list(records[0].keys())
    with (output_dir / "instances.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "image": str(image_path),
        "model": str(model_path),
        "fastsam": str(fastsam_path),
        "conf": args.conf,
        "yolo_class0_detections": len(ids),
        "processed_fire_instances": len(records),
        "comparison": "P7 uses original single-mask FastSAM, not P6 selective candidate union",
        "limitations": [
            "No amodal q computed",
            "Predictions are not validated ground truth",
            "Only YOLO-detected extinguishers are processed",
            "FastSAM inference is repeated per extinguisher for code compatibility",
            "Absence of a selected obstacle mask does not prove clear access",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(records)} fire instances to: {output_dir}")


if __name__ == "__main__":
    main()
