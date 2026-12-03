#!/usr/bin/env python3
"""P2-H: inspect YOLO class-1 failures on VALIDATION images only.

This script is READ-ONLY with respect to images, labels and checkpoint.
It does not modify train/val/test splits and never uses test images.

Prerequisite: run p2g_class1_generalization_audit.py before this script.

Usage from repository root:
  python scripts/diagnostics/p2h_review_val_obstacle_errors.py --root .

Outputs:
  results/diagnostics/yolo_obstacle_error_review/val/
    review_template.csv
    overview.jpg
    visualizations/<image_stem>_diagnostic.jpg

The panels show: original image, class-1 GT, class-1 prediction at
confidence 0.05, and at confidence 0.25.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}


def gt_mask(path: Path, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.uint8)
    if not path.is_file():
        raise FileNotFoundError(f'Missing validation label: {path}')
    for line_number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        p = raw.split()
        if not p:
            continue
        if len(p) < 7 or (len(p) - 1) % 2:
            raise ValueError(f'Malformed segmentation annotation: {path}:{line_number}')
        if int(float(p[0])) != 1:
            continue
        xy = np.array(list(map(float, p[1:])), dtype=np.float64).reshape(-1, 2)
        points = np.rint(xy * np.array([w, h])).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, w - 1)
        points[:, 1] = np.clip(points[:, 1], 0, h - 1)
        cv2.fillPoly(out, [points], 1)
    return out


def infer_class1(model: YOLO, img_path: Path, shape: tuple[int, int], conf: float):
    h, w = shape
    result = model.predict(source=str(img_path), imgsz=640,
                           device='cpu', conf=conf,
                           retina_masks=True, verbose=False)[0]
    union = np.zeros((h, w), dtype=np.uint8)
    n = 0
    scores = []
    if result.boxes is None or result.masks is None:
        return union, n, scores
    preds = result.masks.data.cpu().numpy()
    for i in range(len(result.boxes)):
        if int(result.boxes.cls[i].item()) != 1:
            continue
        score = float(result.boxes.conf[i].item())
        mask = (preds[i] > 0.5).astype(np.uint8)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if np.any(mask):
            union |= mask
            n += 1
            scores.append(score)
    return union, n, scores


def color_overlay(img: np.ndarray, mask: np.ndarray, bgr, alpha=0.50):
    dst = img.copy()
    sel = mask > 0
    if sel.any():
        tint = np.array(bgr, dtype=np.float64)
        dst[sel] = (dst[sel].astype(np.float64) * (1 - alpha) + tint * alpha).astype(np.uint8)
        cs, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(dst, cs, -1, bgr, 2)
    return dst


def draw_header(img: np.ndarray, caption: str, image_height: int = 500,
                panel_width: int = 350) -> np.ndarray:
    ih, iw = img.shape[:2]
    ratio = min(panel_width / iw, image_height / ih)
    nw, nh = max(1, int(round(iw * ratio))), max(1, int(round(ih * ratio)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    pane = np.full((image_height + 64, panel_width, 3), 248, dtype=np.uint8)
    y0 = 64 + (image_height - nh) // 2
    x0 = (panel_width - nw) // 2
    pane[y0:y0 + nh, x0:x0 + nw] = resized
    cv2.putText(pane, caption[:42], (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    return pane


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--p2g-csv', type=Path, default=None,
                        help='Optional existing P2-G per_image.csv path')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    p2g = args.p2g_csv or (root / 'results/diagnostics/yolo_obstacle_generalization/per_image.csv')
    if not p2g.is_file():
        raise FileNotFoundError(f'Missing P2-G per_image.csv: {p2g}')
    model_path = root / 'models/best.pt'
    if not model_path.is_file():
        raise FileNotFoundError(f'Missing model: {model_path}')
    dataset = root / 'data/fire_accessibility_source'
    out = root / 'results/diagnostics/yolo_obstacle_error_review/val'
    img_out = out / 'visualizations'
    img_out.mkdir(parents=True, exist_ok=True)

    with p2g.open(newline='', encoding='utf-8') as f:
        p2g_rows = list(csv.DictReader(f))
    chosen = []
    for row in p2g_rows:
        if row.get('split') != 'val':
            continue
        if (row.get('gt_positive') == '1' or row.get('detected_at_0p25') == '1'):
            chosen.append(row)
    chosen.sort(key=lambda r: (r['source_type'], r['image']))
    if not chosen:
        raise RuntimeError('No validation errors/positives found in P2-G CSV')
    print(f'P2-H: selected {len(chosen)} validation images; never accesses test')
    model = YOLO(str(model_path))
    if str(model.names.get(1, '')).lower() != 'obstacle':
        raise ValueError(f'Unexpected model class index 1: {model.names}')

    result_rows = []
    overview_tiles = []
    for idx, r in enumerate(chosen, 1):
        name = r['image']
        image_path = dataset / 'images/val' / name
        label_path = dataset / 'labels/val' / f'{Path(name).stem}.txt'
        if image_path.suffix.lower() not in VALID_EXTS:
            raise ValueError(f'Unexpected image extension: {image_path}')
        im = cv2.imread(str(image_path))
        if im is None:
            raise FileNotFoundError(f'Unreadable validation image: {image_path}')
        h, w = im.shape[:2]
        gt = gt_mask(label_path, h, w)
        pred05, n05, scores05 = infer_class1(model, image_path, (h, w), 0.05)
        pred25, n25, scores25 = infer_class1(model, image_path, (h, w), 0.25)
        panes = [
            draw_header(im, 'RGB original'),
            draw_header(color_overlay(im, gt, (255, 0, 0)), 'GT potential obstacle (blue)'),
            draw_header(color_overlay(im, pred05, (255, 0, 255)), f'YOLO conf .05  n={n05}'),
            draw_header(color_overlay(im, pred25, (255, 0, 255)), f'YOLO conf .25  n={n25}'),
        ]
        combined = np.concatenate(panes, axis=1)
        title = np.full((54, combined.shape[1], 3), 240, dtype=np.uint8)
        cv2.putText(title, f'{name} | source={r["source_type"]} | GT obstacle={r["gt_positive"]} | '
                    f'max_conf={r["max_class1_conf"] or "NA"}',
                    (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (10, 10, 10), 1, cv2.LINE_AA)
        combined = np.concatenate([title, combined], axis=0)
        file_out = img_out / f'{Path(name).stem}_diagnostic.jpg'
        if not cv2.imwrite(str(file_out), combined):
            raise OSError(f'Unable to save {file_out}')
        mini = cv2.resize(combined, (700, 336), interpolation=cv2.INTER_AREA)
        overview_tiles.append(mini)
        issue = 'potential_false_positive_or_missing_GT' if r['gt_positive'] == '0' else (
            'not_detected_at_0p25' if not n25 else 'detected_needs_mask_review')
        result_rows.append({
            'image': name, 'source_type': r['source_type'], 'gt_obstacle_positive': r['gt_positive'],
            'n_pred_0p05': n05, 'n_pred_0p25': n25,
            'max_conf_0p05': max(scores05, default=''),
            'max_conf_0p25': max(scores25, default=''),
            'best_iou_at_0p25_from_P2G': r['best_obstacle_iou_at_0p25'],
            'reason_to_review': issue,
            'GT_annotation_correct_yes_no_uncertain': '',
            'failure_category_manual': '',
            'scene_differences_manual': '',
            'notes_manual': '',
        })
        print(f'[{idx:02}/{len(chosen)}] {name}: GT={r["gt_positive"]}, '
              f'pred@.05={n05}, pred@.25={n25}, saved={file_out.name}')

    with (out / 'review_template.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
        writer.writeheader()
        writer.writerows(result_rows)

    # Contact sheet: two half-width preview panels per row (not a metric report).
    for i in range(0, len(overview_tiles), 2):
        if i + 1 >= len(overview_tiles):
            overview_tiles.append(np.full_like(overview_tiles[0], 245))
    overview = np.concatenate([
        np.concatenate(overview_tiles[i:i + 2], axis=1)
        for i in range(0, len(overview_tiles), 2)
    ], axis=0)
    cv2.imwrite(str(out / 'overview.jpg'), overview)
    print(f'\nSaved {len(chosen)} visual diagnostics to: {out}')
    print('Review the GT annotations before interpreting detections as FP/FN.')
    print('Do NOT move validation images into the training set.')


if __name__ == '__main__':
    main()
