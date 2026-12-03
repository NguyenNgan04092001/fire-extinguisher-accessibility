
#!/usr/bin/env python3
"""Sensitivity analysis for r = alpha*r1 + (1-alpha)*r2."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]

QR_PATH = ROOT / "results/final/qr_synthetic_instances.csv"
GT_PATH = ROOT / "results/final/accessibility_gt.csv"
REFERENCE_PATH = ROOT / "results/final/repeated_cv_m1_m2_m3.csv"
OUT_DIR = ROOT / "results/sensitivity"

ALPHAS = (0.3, 0.5, 0.7, 0.9)
ORIGINAL_ALPHA = 0.7
N_SPLITS = 5
N_REPEATS = 50
SEED_START = 1000

METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def make_model(seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
        )),
    ])


def compute_r(df, alpha):
    r1 = df["r1"].to_numpy(dtype=float)
    r2 = df["r2"].to_numpy(dtype=float)
    valid = df["z2_valid"].to_numpy(dtype=int).astype(bool)

    # Preserve the original fallback when Z2 is invalid.
    return np.where(
        valid,
        alpha * r1 + (1.0 - alpha) * r2,
        r1,
    )


def evaluate_on_folds(X, y, folds, seed):
    predictions = np.full(len(y), -1, dtype=int)

    for train_idx, test_idx in folds:
        model = make_model(seed)
        model.fit(X[train_idx], y[train_idx])
        predictions[test_idx] = model.predict(X[test_idx])

    if (predictions < 0).any():
        raise RuntimeError("Missing CV predictions")

    return {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro", zero_division=0
        ),
    }


def load_data():
    qr = pd.read_csv(QR_PATH)
    gt = pd.read_csv(GT_PATH)

    required_qr = {
        "image", "instance_id", "q",
        "r1", "r2", "r", "z2_valid",
    }
    required_gt = {
        "image", "instance_id", "accessibility_gt",
    }

    if not required_qr.issubset(qr.columns):
        raise ValueError(
            f"Missing QR columns: {required_qr - set(qr.columns)}"
        )

    if not required_gt.issubset(gt.columns):
        raise ValueError(
            f"Missing label columns: {required_gt - set(gt.columns)}"
        )

    keys = ["image", "instance_id"]

    if qr.duplicated(keys).any() or gt.duplicated(keys).any():
        raise ValueError("Duplicate image/instance_id keys")

    df = qr.merge(
        gt[keys + ["accessibility_gt"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    if len(df) != 61 or len(qr) != 61 or len(gt) != 61:
        raise ValueError(
            f"Expected 61 instances, got "
            f"QR={len(qr)}, GT={len(gt)}, matched={len(df)}"
        )

    numeric = [
        "q", "r1", "r2", "r",
        "z2_valid", "accessibility_gt",
    ]

    if df[numeric].isna().any().any():
        raise ValueError("Missing numeric values")

    if not df["z2_valid"].isin([0, 1]).all():
        raise ValueError("Invalid z2_valid values")

    if not df["accessibility_gt"].isin([0, 1, 2]).all():
        raise ValueError("Invalid accessibility labels")

    # Verify the original r definition.
    original_r = compute_r(df, ORIGINAL_ALPHA)

    max_error = np.max(np.abs(
        original_r - df["r"].to_numpy(dtype=float)
    ))

    if max_error > 1e-8:
        raise ValueError(
            f"Stored r does not match 0.7/0.3: {max_error}"
        )

    print(f"Verified original r, max error={max_error:.2g}")
    print(f"Instances: {len(df)}")
    print(f"Images: {df['image'].nunique()}")
    print(f"Invalid Z2: {(df['z2_valid'] == 0).sum()}")

    return df


def verify_original_cv(raw):
    if not REFERENCE_PATH.exists():
        print("Original repeated CV CSV not found.")
        return

    reference = pd.read_csv(REFERENCE_PATH)

    baseline = raw[
        np.isclose(raw["alpha_z1"], ORIGINAL_ALPHA)
    ]

    max_error = 0.0

    for model_name in ("M1_q", "M2_r", "M3_q_r"):
        current = baseline[
            baseline["model"] == model_name
        ][["seed", *METRICS]]

        reference_columns = [
            "seed",
            *(f"{model_name}_{m}" for m in METRICS),
        ]

        merged = reference[reference_columns].merge(
            current,
            on="seed",
            validate="one_to_one",
        )

        if len(merged) != N_REPEATS:
            raise RuntimeError("Unexpected reference seed count")

        for metric in METRICS:
            difference = np.max(np.abs(
                merged[f"{model_name}_{metric}"].to_numpy()
                - merged[metric].to_numpy()
            ))

            max_error = max(max_error, float(difference))

    if max_error > 1e-6:
        raise RuntimeError(
            "Original repeated-CV result was not reproduced. "
            "Check CSV files and scikit-learn version. "
            f"Maximum difference: {max_error}"
        )

    print(f"Original repeated CV reproduced: {max_error:.2g}")


def main():
    df = load_data()

    y = df["accessibility_gt"].to_numpy(dtype=int)
    groups = df["image"].to_numpy()
    x_q = df[["q"]].to_numpy(dtype=float)

    results = []

    for repeat in range(N_REPEATS):
        seed = SEED_START + repeat

        cv = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=seed,
        )

        # Same folds for all weights and models.
        folds = list(cv.split(x_q, y, groups))

        # M1 does not depend on the weighting.
        m1_metrics = evaluate_on_folds(x_q, y, folds, seed)

        results.append({
            "repeat": repeat + 1,
            "seed": seed,
            "alpha_z1": ORIGINAL_ALPHA,
            "beta_z2": 1.0 - ORIGINAL_ALPHA,
            "model": "M1_q",
            **m1_metrics,
        })

        for alpha in ALPHAS:
            r = compute_r(df, alpha)

            models = {
                "M2_r": r[:, None],
                "M3_q_r": np.column_stack((x_q[:, 0], r)),
            }

            for model_name, X in models.items():
                metrics = evaluate_on_folds(
                    X, y, folds, seed
                )

                results.append({
                    "repeat": repeat + 1,
                    "seed": seed,
                    "alpha_z1": alpha,
                    "beta_z2": 1.0 - alpha,
                    "model": model_name,
                    **metrics,
                })

        print(
            f"Finished repeat {repeat + 1:02d}/{N_REPEATS}, "
            f"seed={seed}"
        )

    raw = pd.DataFrame(results)

    # Compare the 0.7/0.3 results with existing CV results.
    verify_original_cv(raw)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw.to_csv(
        OUT_DIR / "sensitivity_repeat_metrics.csv",
        index=False,
    )

    summary = (
        raw.groupby(
            ["model", "alpha_z1", "beta_z2"],
            as_index=False,
        )
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
        )
        .sort_values(["model", "alpha_z1"])
    )

    summary.to_csv(
        OUT_DIR / "sensitivity_summary.csv",
        index=False,
    )

    # Paired comparisons using identical seeds/folds.
    comparisons = []

    for alpha in ALPHAS:
        selected = raw[
            np.isclose(raw["alpha_z1"], alpha)
        ]

        m2 = selected[
            selected["model"] == "M2_r"
        ].sort_values("seed")

        m3 = selected[
            selected["model"] == "M3_q_r"
        ].sort_values("seed")

        baseline_m2 = raw[
            (raw["model"] == "M2_r")
            & np.isclose(raw["alpha_z1"], ORIGINAL_ALPHA)
        ].sort_values("seed")

        baseline_m3 = raw[
            (raw["model"] == "M3_q_r")
            & np.isclose(raw["alpha_z1"], ORIGINAL_ALPHA)
        ].sort_values("seed")

        if not np.array_equal(
            m2["seed"].to_numpy(),
            m3["seed"].to_numpy(),
        ):
            raise RuntimeError("Seeds are not aligned")

        if not np.array_equal(
            m2["seed"].to_numpy(),
            baseline_m2["seed"].to_numpy(),
        ):
            raise RuntimeError("Baseline seeds are not aligned")

        pairs = [
            ("M3_minus_M2_same_alpha", m3, m2),
            ("M2_minus_original_0.7", m2, baseline_m2),
            ("M3_minus_original_0.7", m3, baseline_m3),
        ]

        for name, left, right in pairs:
            delta = (
                left["macro_f1"].to_numpy()
                - right["macro_f1"].to_numpy()
            )

            comparisons.append({
                "alpha_z1": alpha,
                "beta_z2": 1.0 - alpha,
                "comparison": name,
                "delta_macro_f1_mean": delta.mean(),
                "delta_macro_f1_std": delta.std(ddof=1),
                "delta_macro_f1_p2_5": np.percentile(
                    delta, 2.5
                ),
                "delta_macro_f1_p97_5": np.percentile(
                    delta, 97.5
                ),
                "fraction_repeats_delta_positive": (
                    delta > 0
                ).mean(),
            })

    comparison_df = pd.DataFrame(comparisons)

    comparison_df.to_csv(
        OUT_DIR / "sensitivity_comparisons.csv",
        index=False,
    )

    with pd.option_context(
        "display.max_rows", 30,
        "display.width", 180,
    ):
        print("\n=== SENSITIVITY SUMMARY ===")
        print(summary.round(4).to_string(index=False))

        print("\n=== PAIRED MACRO-F1 COMPARISONS ===")
        print(comparison_df.round(4).to_string(index=False))

    print(f"\nResults saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
