#!/usr/bin/env python3
"""P7-B: match P7 YOLO detections to manually annotated base extinguisher instances.

Diagnostic only. Uses EXISTING P7 fire_mask.png files; no model inference,
no writes to source annotations, no test split access.

At repo root:
  python scripts/diagnostics/p7b_match_instances_to_gt.py --root . \
      --image data/fire_accessibility_source/images/train/base_0017_S1.png

GT class-0 masks are taken from annotations/cvat_base/labels/train/base_0017.txt.
Those masks are 'full' pre-synthetic polygons, whereas YOLO typically produces
visible/modal masks; IoU is diagnostic, NOT a stand-alone amodal quality score.
"""
import argparse
import csv
import itertools
import json
import re
from pathlib import Path

import cv2
import numpy as np


def mask_from_polygon(coords, shape):
    h, w = shape
    xy = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    if len(xy) < 3:
        raise ValueError('Polygon has fewer than three points')
    pts = np.stack((np.clip(np.rint(xy[:, 0] * w), 0, w - 1),
                    np.clip(np.rint(xy[:, 1] * h), 0, h - 1)), axis=1).astype(np.int32)
    out = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(out, [pts], 1)
    return out


def get_gt_masks(path, shape):
    if not path.is_file():
        raise FileNotFoundError(f'Ground truth annotation missing: {path}')
    result = []
    for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        x = line.strip().split()
        if not x or int(float(x[0])) != 0:
            continue
        if len(x[1:]) < 6 or len(x[1:]) % 2:
            raise ValueError(f'Invalid polygon at {path}:{line_no}')
        result.append(mask_from_polygon([float(s) for s in x[1:]], shape))
    if not result:
        raise RuntimeError('No GT class-0 masks found')
    return result


def iou(a, b):
    a = a > 0
    b = b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def maximum_assignment(mat):
    # Exhaustive is transparent and exact for up to 8 detections/GT instances.
    n_pred, n_gt = mat.shape
    if max(n_pred, n_gt) > 8:
        raise RuntimeError('More than 8 instances; adapt to scipy.optimize.linear_sum_assignment')
    best_pairs, best_score = [], -1.0
    if n_pred <= n_gt:
        for gt_perm in itertools.permutations(range(n_gt), n_pred):
            pairs = [(i, gt_perm[i]) for i in range(n_pred)]
            score = sum(float(mat[i, j]) for i, j in pairs)
            if score > best_score:
                best_score, best_pairs = score, pairs
    else:
        for pred_perm in itertools.permutations(range(n_pred), n_gt):
            pairs = [(pred_perm[j], j) for j in range(n_gt)]
            score = sum(float(mat[i, j]) for i, j in pairs)
            if score > best_score:
                best_score, best_pairs = score, pairs
    return best_pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--p7-dir', type=Path, default=Path('results/diagnostics/p7_multi_instance_r'))
    p.add_argument('--out-dir', type=Path, default=Path('results/diagnostics/p7b_gt_instance_matching'))
    args = p.parse_args()
    root = args.root.expanduser().resolve()
    resolve = lambda z: z if z.is_absolute() else root / z
    image_path = resolve(args.image)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f'Cannot open image: {image_path}')
    h, w = image.shape[:2]
    m = re.match(r'^(base_\d{4})_S\d+$', image_path.stem)
    if not m:
        raise ValueError('Expected a synthetic image named base_XXXX_Sn')
    gt_path = root / 'annotations/cvat_base/labels/train' / (m.group(1) + '.txt')
    gt_masks = get_gt_masks(gt_path, (h, w))
    p7_dir = resolve(args.p7_dir) / image_path.stem
    csv_path = p7_dir / 'instances.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(f'P7 predictions not found: {csv_path}')
    with csv_path.open(encoding='utf-8', newline='') as fh:
        pred_rows = list(csv.DictReader(fh))
    if not pred_rows:
        raise RuntimeError('P7 instances CSV empty')
    pred_masks = []
    for row in pred_rows:
        pred_id = int(row['instance_id'])
        path = p7_dir / f'fire_{pred_id:02d}' / 'fire_mask.png'
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (h, w):
            raise RuntimeError(f'Missing or invalid predicted fire mask: {path}')
        pred_masks.append(mask > 0)
    M = np.asarray([[iou(pm, gm) for gm in gt_masks] for pm in pred_masks], dtype=float)
    matches = maximum_assignment(M)
    matched_pred = {i for i, _ in matches}
    matched_gt = {j for _, j in matches}
    by_pred = {i: j for i, j in matches}
    out = resolve(args.out_dir) / image_path.stem
    out.mkdir(parents=True, exist_ok=True)
    results = []
    print(f'P7-B GT matching: {image_path.name} | detected={len(pred_masks)} | GT={len(gt_masks)}')
    for i, row in enumerate(pred_rows):
        j = by_pred.get(i)
        score = float(M[i, j]) if j is not None else None
        rec = {
            'p7_fire_id': int(row['instance_id']),
            'yolo_detection_id': row['yolo_detection_id'],
            'confidence': row['fire_confidence'],
            'gt_fire_id': (j + 1) if j is not None else '',
            'fire_mask_iou_vs_full_gt': score if score is not None else '',
            'predicted_r': row['r'],
            'fastsam_mask_id': row['fastsam_mask_id'],
            'note': 'IoU compares YOLO visible prediction with full base GT; cannot prove segmentation accuracy',
        }
        results.append(rec)
        print(f' P7 Fire {rec["p7_fire_id"]} -> GT Fire {rec["gt_fire_id"] or "unmatched"}: '
              f'IoU={score:.3f}' if score is not None else f' P7 Fire {rec["p7_fire_id"]}: unmatched')
    with (out / 'matched_instances.csv').open('w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0])); wr.writeheader(); wr.writerows(results)
    summary = {
        'image': image_path.name, 'gt_label_path': str(gt_path),
        'num_yolo_detections': len(pred_masks), 'num_full_gt_instances': len(gt_masks),
        'matched_gt_ids': sorted(j + 1 for j in matched_gt),
        'unmatched_gt_ids': sorted(set(range(1, len(gt_masks) + 1)) - {j+1 for j in matched_gt}),
        'unmatched_prediction_ids': sorted(int(pred_rows[i]['instance_id']) for i in range(len(pred_masks)) if i not in matched_pred),
        'iou_matrix_pred_rows_gt_columns': M.tolist(),
        'warning': 'Do not compare P7 detection IDs with historical GT instance IDs without matching; IoU is vs full/amodal GT.'
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    # A compact diagnostic visualization of source and predicted/GT mask overlaps.
    tiles = []
    for i, pm in enumerate(pred_masks):
        view = image.copy()
        j = by_pred.get(i)
        if j is not None:
            gm = gt_masks[j] > 0
            view[gm] = (0.65 * view[gm] + 0.35 * np.array([255, 0, 0])).astype(np.uint8)  # blue GT
        view[pm] = (0.55 * view[pm] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)  # green predicted
        cv2.putText(view, f'P7 #{int(pred_rows[i]["instance_id"])} -> GT #{j+1 if j is not None else "?"}',
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 2, cv2.LINE_AA)
        tiles.append(view)
    cv2.imwrite(str(out / 'match_preview.jpg'), np.hstack(tiles))
    print(f'Saved: {out}')
    print('NOTE: This validates instance correspondence, not accuracy of FastSAM obstacle masks or r.')


if __name__ == '__main__':
    main()
