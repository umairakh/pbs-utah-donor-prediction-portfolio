
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    average_precision_score,
    roc_auc_score,
)

# ============================================================
# PBS UTAH — STEP 09
# PROBABILITY CONSISTENCY AND CALIBRATION VALIDATION
#
# Uses FY2026 historical holdout predictions from Step 08.
# No models are trained or modified.
#
# Checks:
# 1. Threshold probability consistency
# 2. Before/after probability accuracy
# 3. Top 100 / 500 / 1000 ranking performance
# 4. Calibration among the highest-ranked prospects
# 5. Probability-band calibration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

INPUT_PATH = (
    OUTPUT_DIR /
    "fy2026_calibrated_major_donor_predictions.csv"
)

THRESHOLDS = [1200, 2000]
TOP_N_VALUES = [100, 500, 1000]

EPS = 1e-12

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Missing Step 08 output:\n{INPUT_PATH}"
    )

df = pd.read_csv(
    INPUT_PATH,
    dtype={"constituent_id": str},
    low_memory=False,
)

required = ["constituent_id", "target_total"]

for threshold in THRESHOLDS:
    required.extend([
        f"actual_{threshold}_plus",
        f"calibrated_probability_{threshold}_plus",
    ])

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["constituent_id"].duplicated().any():
    raise ValueError("Duplicate donor IDs found.")

for threshold in THRESHOLDS:
    actual_col = f"actual_{threshold}_plus"
    prob_col = f"calibrated_probability_{threshold}_plus"

    df[actual_col] = pd.to_numeric(
        df[actual_col], errors="raise"
    ).astype(int)

    df[prob_col] = pd.to_numeric(
        df[prob_col], errors="raise"
    )

    if not df[actual_col].isin([0, 1]).all():
        raise ValueError(f"Invalid binary labels: {actual_col}")

    if not df[prob_col].between(0, 1).all():
        raise ValueError(f"Invalid probabilities: {prob_col}")

# Check that historical outcome labels are also consistent.
if (
    df["actual_2000_plus"] >
    df["actual_1200_plus"]
).any():
    raise ValueError(
        "Actual giving threshold labels are inconsistent."
    )

print("\n" + "=" * 75)
print("PBS UTAH — PROBABILITY CONSISTENCY VALIDATION")
print("=" * 75)
print(f"FY2026 donors: {len(df):,}")

# ============================================================
# 1. ORIGINAL PROBABILITY CONSISTENCY
# ============================================================

p1200 = df[
    "calibrated_probability_1200_plus"
].to_numpy(dtype=float)

p2000 = df[
    "calibrated_probability_2000_plus"
].to_numpy(dtype=float)

violations = p2000 > p1200 + EPS

print("\n1. ORIGINAL CONSISTENCY CHECK")
print("-" * 75)
print(f"Inconsistent donors: {violations.sum():,}")
print(f"Share of donors: {violations.mean() * 100:.2f}%")

# ============================================================
# 2. CONSISTENCY ADJUSTMENT
# ============================================================

# Preserve the $1,200+ probabilities.
# Cap the $2,000+ probabilities at the $1,200+ level.
#
# This guarantees threshold ordering but DOES NOT
# automatically guarantee good probability calibration.

df["adjusted_probability_1200_plus"] = p1200

df["adjusted_probability_2000_plus"] = np.minimum(
    p2000, p1200
)

adjusted_p2000 = df[
    "adjusted_probability_2000_plus"
].to_numpy()

remaining = np.sum(
    adjusted_p2000 >
    df["adjusted_probability_1200_plus"].to_numpy() + EPS
)

print("\n2. AFTER ADJUSTMENT")
print("-" * 75)
print(f"Remaining inconsistencies: {remaining:,}")
print(f"Adjusted $2,000+ probabilities: {violations.sum():,}")

# ============================================================
# 3. PROBABILITY QUALITY METRICS
# ============================================================

def calculate_metrics(actual, probability):
    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)

    safe_p = np.clip(probability, 1e-10, 1 - 1e-10)

    result = {
        "actual_rate_pct": actual.mean() * 100,
        "mean_probability_pct": probability.mean() * 100,
        "brier_score": brier_score_loss(
            actual, probability
        ),
        "log_loss": log_loss(
            actual, safe_p, labels=[0, 1]
        ),
    }

    if np.unique(actual).size == 2:
        result["average_precision"] = (
            average_precision_score(actual, probability)
        )
        result["roc_auc"] = roc_auc_score(
            actual, probability
        )
    else:
        result["average_precision"] = np.nan
        result["roc_auc"] = np.nan

    return result


metric_rows = []

for threshold in THRESHOLDS:
    actual = df[
        f"actual_{threshold}_plus"
    ].to_numpy()

    for version, column in [
        (
            "Original Calibrated",
            f"calibrated_probability_{threshold}_plus"
        ),
        (
            "Consistency Adjusted",
            f"adjusted_probability_{threshold}_plus"
        ),
    ]:
        metrics = calculate_metrics(
            actual, df[column].to_numpy()
        )

        metric_rows.append({
            "threshold": threshold,
            "version": version,
            **metrics,
        })

metrics_df = pd.DataFrame(metric_rows)

print("\n3. OVERALL PROBABILITY QUALITY")
print("-" * 75)

print(
    metrics_df[[
        "threshold",
        "version",
        "actual_rate_pct",
        "mean_probability_pct",
        "brier_score",
        "log_loss",
        "average_precision",
    ]].to_string(index=False)
)

# ============================================================
# 4. TOP-N RANKING COMPARISON
# ============================================================

ranking_rows = []
top_group_rows = []

for threshold in THRESHOLDS:
    actual_col = f"actual_{threshold}_plus"

    total_positives = int(df[actual_col].sum())
    base_rate = df[actual_col].mean()

    for version, column in [
        (
            "Original Calibrated",
            f"calibrated_probability_{threshold}_plus"
        ),
        (
            "Consistency Adjusted",
            f"adjusted_probability_{threshold}_plus"
        ),
    ]:
        ranked = df.sort_values(
            [column, "constituent_id"],
            ascending=[False, True],
            kind="stable",
        ).copy()

        for n in TOP_N_VALUES:
            top = ranked.head(n)

            found = int(top[actual_col].sum())
            precision = found / len(top)
            recall = (
                found / total_positives
                if total_positives else 0
            )
            lift = (
                precision / base_rate
                if base_rate else 0
            )

            ranking_rows.append({
                "threshold": threshold,
                "version": version,
                "top_n": n,
                "major_donors_found": found,
                "precision_pct": precision * 100,
                "recall_pct": recall * 100,
                "lift_vs_random": lift,
            })

            # Compare the average probability against the
            # actual rate specifically among selected donors.
            top_group_rows.append({
                "threshold": threshold,
                "version": version,
                "top_n": n,
                "mean_predicted_pct": (
                    top[column].mean() * 100
                ),
                "actual_major_donor_rate_pct": (
                    top[actual_col].mean() * 100
                ),
                "predicted_major_donor_count": (
                    top[column].sum()
                ),
                "actual_major_donor_count": found,
            })

ranking_df = pd.DataFrame(ranking_rows)
top_groups_df = pd.DataFrame(top_group_rows)

print("\n4. TOP 500 RANKING COMPARISON")
print("-" * 75)

print(
    ranking_df[
        ranking_df["top_n"] == 500
    ][[
        "threshold",
        "version",
        "major_donors_found",
        "precision_pct",
        "recall_pct",
    ]].to_string(index=False)
)

print("\n5. TOP 500 CALIBRATION")
print("-" * 75)

print(
    top_groups_df[
        top_groups_df["top_n"] == 500
    ][[
        "threshold",
        "version",
        "mean_predicted_pct",
        "actual_major_donor_rate_pct",
        "predicted_major_donor_count",
        "actual_major_donor_count",
    ]].to_string(index=False)
)

# ============================================================
# 5. CALIBRATION BY PROBABILITY BAND
# ============================================================

# Fixed probability ranges help us inspect whether donors
# assigned similar probabilities actually give at that rate.
#
# Rare events may leave some bands with very few donors.
# Small groups should not be treated as reliable estimates.

BINS = [
    0,
    0.0001,
    0.001,
    0.005,
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    1.0000001,
]

LABELS = [
    "0–0.01%",
    "0.01–0.1%",
    "0.1–0.5%",
    "0.5–1%",
    "1–5%",
    "5–10%",
    "10–25%",
    "25–50%",
    "50–100%",
]

band_rows = []

for threshold in THRESHOLDS:
    actual_col = f"actual_{threshold}_plus"

    for version, column in [
        (
            "Original Calibrated",
            f"calibrated_probability_{threshold}_plus"
        ),
        (
            "Consistency Adjusted",
            f"adjusted_probability_{threshold}_plus"
        ),
    ]:
        temp = df[[
            actual_col, column
        ]].copy()

        temp["probability_band"] = pd.cut(
            temp[column],
            bins=BINS,
            labels=LABELS,
            include_lowest=True,
            right=False,
        )

        grouped = temp.groupby(
            "probability_band",
            observed=True,
        )

        for band, group in grouped:
            band_rows.append({
                "threshold": threshold,
                "version": version,
                "probability_band": str(band),
                "donors": len(group),
                "actual_major_donors": int(
                    group[actual_col].sum()
                ),
                "mean_predicted_pct": (
                    group[column].mean() * 100
                ),
                "actual_rate_pct": (
                    group[actual_col].mean() * 100
                ),
            })

bands_df = pd.DataFrame(band_rows)

# ============================================================
# 6. SAVE RESULTS
# ============================================================

paths = {
    "consistency_metrics":
        OUTPUT_DIR / "probability_consistency_metrics.csv",
    "ranking_comparison":
        OUTPUT_DIR / "probability_adjustment_ranking_comparison.csv",
    "top_group_calibration":
        OUTPUT_DIR / "major_donor_top_group_calibration.csv",
    "probability_bands":
        OUTPUT_DIR / "major_donor_probability_bands.csv",
    "adjusted_predictions":
        OUTPUT_DIR / "fy2026_consistency_adjusted_predictions.csv",
}

metrics_df.to_csv(
    paths["consistency_metrics"], index=False
)
ranking_df.to_csv(
    paths["ranking_comparison"], index=False
)
top_groups_df.to_csv(
    paths["top_group_calibration"], index=False
)
bands_df.to_csv(
    paths["probability_bands"], index=False
)
df.to_csv(
    paths["adjusted_predictions"], index=False
)

print("\n" + "=" * 75)
print("FILES CREATED")
print("=" * 75)

for path in paths.values():
    print(path)

print("\nIMPORTANT:")
print(
    "Threshold consistency is a necessary condition, "
    "not proof of probability calibration."
)
print(
    "Evaluate Top-N calibration before publishing "
    "individual donor probabilities."
)
print(
    "The adjustment was evaluated on FY2026; "
    "additional historical validation is advisable."
)

print("\nSTEP 09 COMPLETED")
