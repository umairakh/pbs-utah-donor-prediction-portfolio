
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)

# ==========================================================
# PBS UTAH — MAJOR DONOR CLASSIFICATION
#
# Train: FY2022–FY2025
# Test:  FY2026
#
# Targets:
#   Annual giving >= $1,200
#   Annual giving >= $2,000
#
# This script does not change the existing predictive model.
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

SOURCE_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = SOURCE_DIR / "regression_modeling_dataset.csv"
RANKINGS_PATH = SOURCE_DIR / "fy2026_donor_rankings.csv"

TRAIN_YEARS = [2022, 2023, 2024, 2025]
TEST_YEAR = 2026

THRESHOLDS = [1200, 2000]
TOP_N_VALUES = [100, 500, 1000, 5000]

# Established donor-history features used in earlier modeling.
# No information from the prediction year is used here.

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

# ==========================================================
# 1. LOAD DATA
# ==========================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Missing modeling dataset:\n{DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH, low_memory=False)

required = [
    "constituent_id",
    "prediction_fy",
    "target_total",
] + FEATURES

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["constituent_id"] = df["constituent_id"].astype(str)
df["prediction_fy"] = pd.to_numeric(
    df["prediction_fy"], errors="raise"
).astype(int)

for col in FEATURES + ["target_total"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)

df = df[
    df["prediction_fy"].isin(TRAIN_YEARS + [TEST_YEAR])
].copy()

if df.duplicated(
    ["constituent_id", "prediction_fy"]
).any():
    raise ValueError(
        "Duplicate donor-year records found."
    )

if df["target_total"].isna().any():
    raise ValueError(
        "Missing annual giving targets found."
    )

if (df["target_total"] < 0).any():
    raise ValueError(
        "Negative annual giving targets found."
    )

train = df[
    df["prediction_fy"].isin(TRAIN_YEARS)
].copy()

test = df[
    df["prediction_fy"] == TEST_YEAR
].copy()

if train.empty or test.empty:
    raise ValueError("Training or testing data is empty.")

print("\n" + "=" * 65)
print("PBS UTAH — MAJOR DONOR CLASSIFIER")
print("=" * 65)

print(f"Training records: {len(train):,}")
print(f"FY2026 test donors: {len(test):,}")
print(f"Features used: {len(FEATURES)}")

# ==========================================================
# 2. PREPARE FEATURES
# ==========================================================

# Drop features that contain no usable training values.
usable_features = [
    col for col in FEATURES
    if train[col].notna().any()
]

if not usable_features:
    raise ValueError("No usable training features found.")

print("\nFeatures:")
for feature in usable_features:
    print(f"  - {feature}")

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(
    train[usable_features]
)

X_test = imputer.transform(
    test[usable_features]
)

# ==========================================================
# 3. LOAD EXISTING MODEL FOR COMPARISON
# ==========================================================

if not RANKINGS_PATH.exists():
    raise FileNotFoundError(
        f"Missing FY2026 rankings:\n{RANKINGS_PATH}"
    )

existing = pd.read_csv(
    RANKINGS_PATH,
    low_memory=False,
    dtype={"constituent_id": str},
)

needed = [
    "constituent_id",
    "predicted_expected_giving",
]

if any(c not in existing.columns for c in needed):
    raise ValueError(
        "Existing rankings are missing required columns."
    )

if existing["constituent_id"].duplicated().any():
    raise ValueError(
        "Duplicate IDs in existing rankings."
    )

existing = existing[needed].copy()

test = test.merge(
    existing,
    on="constituent_id",
    how="left",
    validate="one_to_one",
)

if test["predicted_expected_giving"].isna().any():
    raise ValueError(
        "Some FY2026 donors have no existing prediction."
    )

# ==========================================================
# 4. TRAIN SEPARATE MAJOR DONOR MODELS
# ==========================================================

all_results = []
predictions = test[[
    "constituent_id",
    "prediction_fy",
    "target_total",
    "prior_year_total",
    "predicted_expected_giving",
]].copy()

for threshold in THRESHOLDS:

    print("\n" + "=" * 65)
    print(f"MAJOR DONOR THRESHOLD: ${threshold:,}+")
    print("=" * 65)

    y_train = (
        train["target_total"] >= threshold
    ).astype(int)

    y_test = (
        test["target_total"] >= threshold
    ).astype(int)

    train_positives = int(y_train.sum())
    test_positives = int(y_test.sum())

    print(f"Training qualifying records: {train_positives:,}")
    print(f"FY2026 qualifying donors: {test_positives:,}")
    print(f"FY2026 qualifying rate: {y_test.mean() * 100:.4f}%")

    if y_train.nunique() < 2:
        print("Insufficient classes. Skipping threshold.")
        continue

    # Balanced weighting helps the model learn about
    # rare major donors. Probabilities must still be
    # evaluated for calibration before client use.

    model = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=42,
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions[
        f"experimental_probability_{threshold}_plus"
    ] = probabilities

    predictions[
        f"actual_{threshold}_plus"
    ] = y_test.to_numpy()

    if y_test.nunique() == 2:
        auc = roc_auc_score(y_test, probabilities)
        ap = average_precision_score(y_test, probabilities)
    else:
        auc = np.nan
        ap = np.nan

    brier = brier_score_loss(y_test, probabilities)

    print(f"\nROC AUC: {auc:.4f}")
    print(f"Average precision: {ap:.6f}")
    print(f"Brier score: {brier:.6f}")
    print(
        "Mean experimental probability: "
        f"{probabilities.mean() * 100:.3f}%"
    )
    print(
        "Actual qualifying rate: "
        f"{y_test.mean() * 100:.3f}%"
    )

    methods = {
        "New Major Donor Classifier": probabilities,
        "Existing Predictive Model":
            test["predicted_expected_giving"].to_numpy(),
        "Prior-Year Giving":
            test["prior_year_total"].fillna(0).to_numpy(),
    }

    for method_name, scores in methods.items():

        ranking = pd.DataFrame({
            "constituent_id":
                test["constituent_id"].to_numpy(),
            "score": np.asarray(scores),
            "actual_major": y_test.to_numpy(),
        })

        ranking = ranking.sort_values(
            ["score", "constituent_id"],
            ascending=[False, True],
            kind="stable",
        )

        for top_n in TOP_N_VALUES:

            selected = ranking.head(top_n)
            found = int(selected["actual_major"].sum())

            recall = (
                found / test_positives
                if test_positives else 0
            )

            precision = (
                found / len(selected)
                if len(selected) else 0
            )

            base_rate = y_test.mean()

            lift = (
                precision / base_rate
                if base_rate > 0 else 0
            )

            all_results.append({
                "giving_threshold": threshold,
                "method": method_name,
                "top_n": top_n,
                "major_donors_found": found,
                "total_major_donors": test_positives,
                "precision_pct": precision * 100,
                "recall_pct": recall * 100,
                "lift_vs_random": lift,
                "roc_auc": auc if
                    method_name == "New Major Donor Classifier"
                    else np.nan,
                "average_precision": ap if
                    method_name == "New Major Donor Classifier"
                    else np.nan,
            })

# ==========================================================
# 5. SAVE RESULTS
# ==========================================================

results_df = pd.DataFrame(all_results)

results_path = (
    OUTPUT_DIR / "major_donor_classifier_comparison.csv"
)

predictions_path = (
    OUTPUT_DIR / "fy2026_major_donor_classifier_predictions.csv"
)

results_df.to_csv(results_path, index=False)
predictions.to_csv(predictions_path, index=False)

# ==========================================================
# 6. PRINT KEY COMPARISON
# ==========================================================

print("\n" + "=" * 75)
print("FINAL COMPARISON — TOP 500 DONORS")
print("=" * 75)

comparison = results_df[
    results_df["top_n"] == 500
][[
    "giving_threshold",
    "method",
    "major_donors_found",
    "recall_pct",
    "lift_vs_random",
]]

print(comparison.to_string(index=False))

print("\nFILES CREATED:")
print(results_path)
print(predictions_path)

print("\nIMPORTANT:")
print(
    "These are experimental classification probabilities."
)
print(
    "Do not treat them as calibrated donor probabilities "
    "until additional validation is completed."
)

print("\nMAJOR DONOR CLASSIFIER TEST COMPLETED")
