#!/usr/bin/env python3
"""P4: read-only audit of saved 5-fold grouped-CV accessibility predictions.

Usage (from repository root):
    python scripts/diagnostics/p4_classification_error_audit.py --root .

Produces a JSON summary, confusion matrices, changed predictions, and severe-class
errors without retraining or changing historical CSV files. Repeated-CV seeds are
not independent experimental replicates and their ranges are NOT confidence intervals.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

MODEL_COLS = {"M1_q": "pred_M1_q", "M2_r": "pred_M2_r", "M3_qr": "pred_M3_qr"}
BASE_FIELDS = ["image", "instance_id", "accessibility_gt", "q", "r", "pred_M2_r", "pred_M3_qr", "cv_fold"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def metrics(rows, field):
    mat = [[0] * 3 for _ in range(3)]
    for row in rows:
        mat[int(row["accessibility_gt"])][int(row[field])] += 1
    per_class = {}
    for cls in range(3):
        tp = mat[cls][cls]
        support = sum(mat[cls])
        predicted = sum(mat[i][cls] for i in range(3))
        fp, fn = predicted - tp, support - tp
        per_class[str(cls)] = {
            "support": support, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
    return {
        "confusion_matrix_rows_gt_cols_pred": mat,
        "accuracy": sum(mat[i][i] for i in range(3)) / len(rows),
        "balanced_accuracy": mean(v["recall"] for v in per_class.values()),
        "macro_f1": mean(v["f1"] for v in per_class.values()),
        "class_metrics": per_class,
    }


def percentile(vals, pct):
    xs = sorted(vals)
    index = (len(xs) - 1) * pct
    lo, hi = math.floor(index), math.ceil(index)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - index) + xs[hi] * (index - lo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--predictions", type=Path, default=Path("results/final/m1_m2_m3_predictions.csv"))
    parser.add_argument("--repeated", type=Path, default=Path("results/final/repeated_cv_m1_m2_m3.csv"))
    args = parser.parse_args()
    root = args.root.resolve()
    predictions = args.predictions if args.predictions.is_absolute() else root / args.predictions
    repeated = args.repeated if args.repeated.is_absolute() else root / args.repeated
    outdir = root / "results/diagnostics/p4_classification_error_audit"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(predictions)
    if not rows:
        raise ValueError(f"Empty predictions: {predictions}")
    required = set(BASE_FIELDS) | set(MODEL_COLS.values())
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    keys = [(r["image"], r["instance_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate image + instance_id keys")
    for row in rows:
        if int(row["accessibility_gt"]) not in (0, 1, 2):
            raise ValueError(f"Bad GT: {row}")
        for col in MODEL_COLS.values():
            if int(row[col]) not in (0, 1, 2):
                raise ValueError(f"Bad prediction: {row}")

    result = {
        "scope": "saved out-of-fold predictions, q/r from synthetic annotated masks; not end-to-end RGB evaluation",
        "instances": len(rows),
        "unique_images": len(set(r["image"] for r in rows)),
        "gt_distribution": dict(sorted(Counter(r["accessibility_gt"] for r in rows).items())),
        "models": {name: metrics(rows, col) for name, col in MODEL_COLS.items()},
    }
    changes = []
    severe = []
    for row in rows:
        gt = int(row["accessibility_gt"])
        m2, m3 = int(row["pred_M2_r"]), int(row["pred_M3_qr"])
        if m2 != m3:
            change = "improvement" if m3 == gt else "regression" if m2 == gt else "both_wrong"
            changes.append({**{f: row[f] for f in BASE_FIELDS}, "comparison": change})
        if gt == 2:
            severe.append({**{f: row[f] for f in BASE_FIELDS},
                           "pred_M1_q": row["pred_M1_q"],
                           "M2_missed_severe": int(m2 != 2),
                           "M3_missed_severe": int(m3 != 2),
                           "needs_visual_check": int(float(row["q"]) == 0 and float(row["r"]) == 0)})
    changed_counts = Counter(r["comparison"] for r in changes)
    better, worse = changed_counts["improvement"], changed_counts["regression"]
    discordant = better + worse
    # Exploratory McNemar exact test, individual outcomes assumed independent;
    # repeated images/related labels may violate that assumption.
    p_exact = min(1.0, 2.0 * sum(math.comb(discordant, k) for k in range(min(better, worse) + 1)) / 2**discordant) if discordant else 1.0
    result["M2_vs_M3"] = {
        "changed_instances": len(changes), "improvements": better, "regressions": worse,
        "both_wrong_different_predictions": changed_counts["both_wrong"],
        "exploratory_exact_mcnemar_p": p_exact,
        "significance_note": "Exploratory only; small dependent dataset and overlapping CV training folds."
    }
    result["class2"] = {
        "support": len(severe),
        "M2_missed": sum(v["M2_missed_severe"] for v in severe),
        "M3_missed": sum(v["M3_missed_severe"] for v in severe),
        "q_and_r_both_zero": [v["image"] for v in severe if v["needs_visual_check"]],
    }
    if repeated.exists():
        rep = read_csv(repeated)
        repeated_fields = ["M1_q_macro_f1", "M2_r_macro_f1", "M3_q_r_macro_f1", "delta_M3_M2_macro_f1"]
        if rep and all(f in rep[0] for f in repeated_fields):
            result["repeated_cv"] = {"n_repeats": len(rep), "note": "Percentiles across random CV partitions; NOT a 95% confidence interval."}
            for field in repeated_fields:
                v = [float(r[field]) for r in rep]
                result["repeated_cv"][field] = {
                    "mean": mean(v), "std": stdev(v) if len(v) > 1 else 0.0,
                    "p2_5": percentile(v, 0.025), "p97_5": percentile(v, 0.975),
                    "positive_repeats": sum(x > 0 for x in v),
                }
    # Verify against separate original human-labelled GT file if it exists.
    gt_path = root / "results/final/accessibility_gt.csv"
    if gt_path.exists():
        gt_rows = read_csv(gt_path)
        lookup = {(r["image"], r["instance_id"]): r["accessibility_gt"] for r in gt_rows}
        inconsistent = [key for key, row in zip(keys, rows) if lookup.get(key) != row["accessibility_gt"]]
        result["historical_gt_crosscheck"] = {"total": len(gt_rows), "mismatches": inconsistent}
        if inconsistent:
            raise ValueError(f"GT mismatch with archived original: {inconsistent[:5]}")
    (outdir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    save_csv(outdir / "class2_all_cases.csv", severe,
             BASE_FIELDS + ["pred_M1_q", "M2_missed_severe", "M3_missed_severe", "needs_visual_check"])
    save_csv(outdir / "m2_m3_changed_predictions.csv", changes, BASE_FIELDS + ["comparison"])
    matrix_rows = []
    for name, model in result["models"].items():
        for i, line in enumerate(model["confusion_matrix_rows_gt_cols_pred"]):
            matrix_rows.append({"model": name, "GT": i, "pred0": line[0], "pred1": line[1], "pred2": line[2]})
    save_csv(outdir / "confusion_matrices.csv", matrix_rows, ["model", "GT", "pred0", "pred1", "pred2"])
    print("P4 CLASSIFICATION ERROR AUDIT")
    print(f"Instances: {len(rows)}, unique source images: {result['unique_images']}")
    for name, m in result["models"].items():
        print(f"{name:6s} acc={m['accuracy']:.4f}, macro-F1={m['macro_f1']:.4f}, class2 recall={m['class_metrics']['2']['recall']:.4f}")
    print(f"M2 -> M3: improvements={better}, regressions={worse}; class2 misses: {result['class2']['M2_missed']} -> {result['class2']['M3_missed']}")
    print(f"Exploratory exact McNemar p={p_exact:.4f} (not proof of significance)")
    if "repeated_cv" in result:
        d = result["repeated_cv"]["delta_M3_M2_macro_f1"]
        print(f"50-CV macro-F1 delta: mean={d['mean']:+.4f}, 2.5–97.5 percentile=[{d['p2_5']:+.4f}, {d['p97_5']:+.4f}]; not a CI")
    print(f"Saved: {outdir}")


if __name__ == "__main__":
    main()
