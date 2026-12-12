
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

# ============================================================
# PBS UTAH — MAJOR DONOR PROBABILITY CALIBRATION
#
# Train:       FY2022–FY2024
# Calibrate:   FY2025
# Final test:  FY2026
#
# Targets: annual giving >= $1,200 and >= $2,000
#
# No FY2026 labels are used to fit either model.
# Existing scripts and files are not overwritten.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR.parent / "outputs"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = SOURCE_DIR / "regression_modeling_dataset.csv"
RANKINGS_PATH = SOURCE_DIR / "fy2026_donor_rankings.csv"

FEATURES = [
    "prior_year_total",
    "prior_2_year_total",
    "prior_3_year_total",
    "prior_year_gift_count",
    "prior_2_year_gift_count",
    "prior_3_year_gift_count",
    "days_since_last_donation",
    "historical_giving_trend",
]

THRESHOLDS = [1200, 2000]
TOP_N_VALUES = [100, 500, 1000]

TRAIN_YEARS = [2022, 2023, 2024]
CALIBRATION_YEAR = 2025
TEST_YEAR = 2026

EPS = 1e-7


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def make_classifier():
    return HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=42,
    )


def calculate_metrics(actual, probabilities):
    actual = np.asarray(actual, dtype=int)
    probabilities = np.clip(
        np.asarray(probabilities, dtype=float), EPS, 1 - EPS
    )

    results = {
        "actual_rate_pct": actual.mean() * 100,
        "mean_predicted_pct": probabilities.mean() * 100,
        "brier_score": brier_score_loss(actual, probabilities),
        "log_loss": log_loss(actual, probabilities, labels=[0, 1]),
    }

    if len(np.unique(actual)) == 2:
        results["roc_auc"] = roc_auc_score(
            actual, probabilities
        )
        results["average_precision"] = average_precision_score(
            actual, probabilities
        )
    else:
        results["roc_auc"] = np.nan
        results["average_precision"] = np.nan

    return results


def evaluate_top_k(ids, actual, scores, method, threshold):
    ranked = pd.DataFrame({
        "constituent_id": np.asarray(ids).astype(str),
        "actual": np.asarray(actual, dtype=int),
        "score": np.asarray(scores, dtype=float),
    })

    ranked = ranked.sort_values(
        ["score", "constituent_id"],
        ascending=[False, True],
        kind="stable",
    )

    total_positive = int(ranked["actual"].sum())
    base_rate = ranked["actual"].mean()
    rows = []

    for k in TOP_N_VALUES:
        selected = ranked.head(k)
        found = int(selected["actual"].sum())
        precision = found / len(selected)
        recall = found / total_positive if total_positive else 0
        lift = precision / base_rate if base_rate else 0

        rows.append({
            "threshold": threshold,
            "method": method,
            "top_n": k,
            "major_donors_found": found,
            "total_major_donors": total_positive,
            "precision_pct": precision * 100,
            "recall_pct": recall * 100,
            "lift_vs_random": lift,
        })

    return rows


# ============================================================
# 1. LOAD AND VALIDATE DATA
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Missing dataset: {DATA_PATH}")

if not RANKINGS_PATH.exists():
    raise FileNotFoundError(
        f"Missing FY2026 rankings: {RANKINGS_PATH}"
    )

df = pd.read_csv(
    DATA_PATH,
    low_memory=False,
    dtype={"constituent_id": str},
)

required = [
    "constituent_id", "prediction_fy", "target_total"
] + FEATURES

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["prediction_fy"] = pd.to_numeric(
    df["prediction_fy"], errors="raise"
).astype(int)

df = df[
    df["prediction_fy"].isin(
        TRAIN_YEARS + [CALIBRATION_YEAR, TEST_YEAR]
    )
].copy()

for col in FEATURES + ["target_total"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)

if df.duplicated(["constituent_id", "prediction_fy"]).any():
    raise ValueError("Duplicate donor-year rows detected.")

if df["target_total"].isna().any():
    raise ValueError("Missing target_total values detected.")

if (df["target_total"] < 0).any():
    raise ValueError("Negative target_total values detected.")

train = df[df["prediction_fy"].isin(TRAIN_YEARS)].copy()
calibration = df[
    df["prediction_fy"] == CALIBRATION_YEAR
].copy()
test = df[df["prediction_fy"] == TEST_YEAR].copy()

if train.empty or calibration.empty or test.empty:
    raise ValueError("One or more fiscal-year splits are empty.")

# Ensure the same FY2026 population as the existing model.
existing = pd.read_csv(
    RANKINGS_PATH,
    low_memory=False,
    dtype={"constituent_id": str},
)

if existing["constituent_id"].duplicated().any():
    raise ValueError("Duplicate IDs in existing rankings.")

existing = existing[[
    "constituent_id",
    "predicted_expected_giving",
]].copy()

test = test.merge(
    existing,
    on="constituent_id",
    how="left",
    validate="one_to_one",
)

if test["predicted_expected_giving"].isna().any():
    raise ValueError(
        "Some FY2026 donors are missing existing predictions."
    )

if len(test) != len(existing):
    raise ValueError(
        "FY2026 test population differs from existing rankings."
    )

print("\n" + "=" * 70)
print("PBS UTAH — MAJOR DONOR PROBABILITY CALIBRATION")
print("=" * 70)

print(f"Training rows (FY2022–FY2024): {len(train):,}")
print(f"Calibration rows (FY2025): {len(calibration):,}")
print(f"Test donors (FY2026): {len(test):,}")

# ============================================================
# 2. PREPARE HISTORICAL FEATURES
# ============================================================

usable_features = [
    col for col in FEATURES
    if train[col].notna().any()
]

if not usable_features:
    raise ValueError("No usable features.")

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(train[usable_features])
X_cal = imputer.transform(calibration[usable_features])
X_test = imputer.transform(test[usable_features])

print(f"Features used: {len(usable_features)}")

# ============================================================
# 3. TRAIN, CALIBRATE AND TEST
# ============================================================

metric_rows = []
ranking_rows = []

predictions = test[[
    "constituent_id",
    "prediction_fy",
    "target_total",
    "prior_year_total",
    "predicted_expected_giving",
]].copy()

for threshold in THRESHOLDS:

    y_train = (
        train["target_total"] >= threshold
    ).astype(int).to_numpy()

    y_cal = (
        calibration["target_total"] >= threshold
    ).astype(int).to_numpy()

    y_test = (
        test["target_total"] >= threshold
    ).astype(int).to_numpy()

    print("\n" + "=" * 70)
    print(f"THRESHOLD: ${threshold:,}+")
    print("=" * 70)

    print(f"Training positives: {y_train.sum():,}")
    print(f"Calibration positives: {y_cal.sum():,}")
    print(f"FY2026 positives: {y_test.sum():,}")

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            f"Insufficient training classes for ${threshold:,}"
        )

    if len(np.unique(y_cal)) < 2:
        raise ValueError(
            f"Insufficient calibration classes for ${threshold:,}"
        )

    model = make_classifier()
    model.fit(X_train, y_train)

    raw_cal = model.predict_proba(X_cal)[:, 1]
    raw_test = model.predict_proba(X_test)[:, 1]

    # Platt/sigmoid calibration:
    # Fit a logistic regression to the classifier's log-odds
    # using FY2025 outcomes only.
    #
    # No class weighting is applied to the calibrator.

    calibrator = LogisticRegression(
        class_weight=None,
        C=1.0,
        max_iter=2000,
        solver="lbfgs",
        random_state=42,
    )

    calibrator.fit(
        logit(raw_cal).reshape(-1, 1),
        y_cal,
    )

    calibrated_test = calibrator.predict_proba(
        logit(raw_test).reshape(-1, 1)
    )[:, 1]

    # Constant historical-rate baseline, using FY2025 only.
    historical_rate = float(y_cal.mean())

    baseline_test = np.full(
        len(y_test), historical_rate, dtype=float
    )

    predictions[f"actual_{threshold}_plus"] = y_test
    predictions[f"raw_probability_{threshold}_plus"] = raw_test
    predictions[
        f"calibrated_probability_{threshold}_plus"
    ] = calibrated_test

    for name, probs in [
        ("Raw Classifier", raw_test),
        ("Calibrated Classifier", calibrated_test),
        ("FY2025 Historical Rate", baseline_test),
    ]:
        metrics = calculate_metrics(y_test, probs)
        metrics["threshold"] = threshold
        metrics["method"] = name
        metric_rows.append(metrics)

    ranking_methods = {
        "Calibrated Classifier": calibrated_test,
        "Existing Predictive Model":
            test["predicted_expected_giving"].to_numpy(),
        "Prior-Year Giving":
            test["prior_year_total"].fillna(0).to_numpy(),
    }

    for method_name, scores in ranking_methods.items():
        ranking_rows.extend(
            evaluate_top_k(
                test["constituent_id"],
                y_test,
                scores,
                method_name,
                threshold,
            )
        )

    print("\nPROBABILITY QUALITY:")
    print(
        f"Actual FY2026 rate: "
        f"{y_test.mean() * 100:.4f}%"
    )
    print(
        f"Mean raw probability: "
        f"{raw_test.mean() * 100:.4f}%"
    )
    print(
        f"Mean calibrated probability: "
        f"{calibrated_test.mean() * 100:.4f}%"
    )
    print(
        f"FY2025 historical rate: "
        f"{historical_rate * 100:.4f}%"
    )

    raw_metrics = calculate_metrics(y_test, raw_test)
    cal_metrics = calculate_metrics(y_test, calibrated_test)
    base_metrics = calculate_metrics(y_test, baseline_test)

    print("\nBRIER SCORE (LOWER IS BETTER):")
    print(f"Raw classifier:        {raw_metrics['brier_score']:.8f}")
    print(f"Calibrated classifier: {cal_metrics['brier_score']:.8f}")
    print(f"Historical-rate base:  {base_metrics['brier_score']:.8f}")

    print("\nAVERAGE PRECISION (HIGHER IS BETTER):")
    print(
        f"Raw classifier:        "
        f"{raw_metrics['average_precision']:.6f}"
    )
    print(
        f"Calibrated classifier: "
        f"{cal_metrics['average_precision']:.6f}"
    )

# ============================================================
# 4. CHECK THRESHOLD CONSISTENCY
# ============================================================

# The probability of giving $2,000+ should never exceed
# the probability of giving $1,200+ for the same donor.

p1200 = predictions[
    "calibrated_probability_1200_plus"
].to_numpy()

p2000 = predictions[
    "calibrated_probability_2000_plus"
].to_numpy()

inconsistent = int(np.sum(p2000 > p1200 + 1e-12))

print("\n" + "=" * 70)
print("PROBABILITY CONSISTENCY CHECK")
print("=" * 70)

print(
    "Donors where P($2,000+) > P($1,200+): "
    f"{inconsistent:,}"
)

if inconsistent:
    print(
        "WARNING: Separate models produce some inconsistent "
        "threshold probabilities. Do not publish them yet."
    )
else:
    print("PASS: No threshold-order violations.")

# ============================================================
# 5. SAVE RESULTS
# ============================================================

metrics_df = pd.DataFrame(metric_rows)
rankings_df = pd.DataFrame(ranking_rows)

metrics_path = (
    OUTPUT_DIR / "major_donor_calibration_metrics.csv"
)

rankings_path = (
    OUTPUT_DIR / "major_donor_calibrated_ranking_comparison.csv"
)

predictions_path = (
    OUTPUT_DIR / "fy2026_calibrated_major_donor_predictions.csv"
)

metrics_df.to_csv(metrics_path, index=False)
rankings_df.to_csv(rankings_path, index=False)
predictions.to_csv(predictions_path, index=False)

# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL COMPARISON — TOP 500")
print("=" * 70)

summary = rankings_df[
    rankings_df["top_n"] == 500
][[
    "threshold",
    "method",
    "major_donors_found",
    "recall_pct",
    "lift_vs_random",
]]

print(summary.to_string(index=False))

print("\n" + "=" * 70)
print("CALIBRATION METRICS")
print("=" * 70)

print(
    metrics_df[[
        "threshold",
        "method",
        "actual_rate_pct",
        "mean_predicted_pct",
        "brier_score",
        "log_loss",
        "average_precision",
    ]].to_string(index=False)
)

print("\nFILES CREATED:")
print(metrics_path)
print(rankings_path)
print(predictions_path)

print("\nIMPORTANT NOTES:")
print(
    "- FY2026 was not used to train or calibrate models."
)
print(
    "- Better average calibration does not guarantee "
    "accurate probabilities for individual donors."
)
print(
    "- This evaluation uses the existing attributed-giving "
    "target, which may include soft credits."
)
print(
    "- The models remain experimental until the results "
    "and threshold consistency are reviewed."
)

print("\nCALIBRATION TEST COMPLETED")
