import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "individual_modeling" / "outputs"
TRAIN_PATH = OUTPUT / "regression_modeling_dataset.csv"
SCORE_PATH = OUTPUT / "fy2027_scoring_dataset.csv"

def load_training_module():
    path = ROOT / "individual_modeling" / "train_regression_models.py"
    spec = importlib.util.spec_from_file_location("training_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    start = time.perf_counter()
    training = load_training_module()

    historical = pd.read_csv(TRAIN_PATH, low_memory=False)
    scoring = pd.read_csv(SCORE_PATH, low_memory=False)

    training.validate_dataset(historical)
    features = training.audit_feature_columns(historical)

    assert features == training.REQUIRED_SOURCE_FEATURES
    assert historical["prediction_fy"].isin([2022, 2023, 2024, 2025, 2026]).all()
    assert scoring["prediction_fy"].eq(2027).all()
    assert scoring["target_total"].isna().all()
    assert not scoring["constituent_id"].duplicated().any()

    missing = [c for c in features if c not in scoring.columns]
    if missing:
        raise KeyError(f"Missing scoring features: {missing}")

    X_train = training.prepare_feature_frame(
        historical[features + ["constituent_id", "prediction_fy", "target_total"]]
    )[features]

    X_score = training.prepare_feature_frame(
        scoring[features + ["constituent_id", "prediction_fy", "target_total"]]
    )[features]

    y = historical["target_total"].astype(float)

    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_score_imp = imputer.transform(X_score)

    params = dict(
        random_state=42,
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=20,
    )

    print(f"TRAINING_ROWS={len(historical):,}", flush=True)
    print(f"SCORING_ROWS={len(scoring):,}", flush=True)
    print(f"FEATURES={features}", flush=True)

    print("Training Stage 1: giving probability ...", flush=True)
    stage1 = HistGradientBoostingClassifier(**params)
    stage1.fit(X_train_imp, (y > 0).astype(int))

    print("Training Stage 2: positive giving amount ...", flush=True)
    positive = y > 0
    stage2 = HistGradientBoostingRegressor(**params)
    stage2.fit(X_train_imp[positive], y[positive])

    print("Generating FY2027 predictions ...", flush=True)
    probability = stage1.predict_proba(X_score_imp)[:, 1]
    conditional_amount = np.maximum(stage2.predict(X_score_imp), 0.0)
    expected = probability * conditional_amount

    results = pd.DataFrame({
        "constituent_id": scoring["constituent_id"],
        "prediction_fy": 2027,
        "giving_probability": probability,
        "predicted_amount_if_giving": conditional_amount,
        "predicted_expected_giving": expected,
        "prior_year_giving": scoring["prior_year_total"],
    })

    results = results.sort_values(
        ["predicted_expected_giving", "constituent_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    results.insert(0, "rank", np.arange(1, len(results) + 1))

    # A potential upgrade is someone who gave below $1,000 in FY2026.
    results["potential_1000_upgrade"] = (
        results["prior_year_giving"] < 1000
    )

    upgrade_candidates = (
        results[results["potential_1000_upgrade"]]
        .sort_values(
            ["predicted_expected_giving", "constituent_id"],
            ascending=[False, True]
        )
        .copy()
    )
    upgrade_candidates.insert(
        0, "upgrade_candidate_rank",
        np.arange(1, len(upgrade_candidates) + 1)
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT / "fy2027_donor_predictions.csv", index=False)
    results.head(100).to_csv(OUTPUT / "fy2027_top100_donors.csv", index=False)
    results.head(500).to_csv(OUTPUT / "fy2027_top500_donors.csv", index=False)
    upgrade_candidates.head(500).to_csv(
        OUTPUT / "fy2027_top500_upgrade_candidates.csv", index=False
    )

    print(f"TOTAL_PREDICTED_EXPECTED_GIVING=${expected.sum():,.2f}")
    print(f"TOP100_PREDICTED_GIVING=${results.head(100)['predicted_expected_giving'].sum():,.2f}")
    print(f"TOP500_PREDICTED_GIVING=${results.head(500)['predicted_expected_giving'].sum():,.2f}")
    print(f"UPGRADE_CANDIDATES={len(upgrade_candidates):,}")
    print(f"ELAPSED_SECONDS={time.perf_counter() - start:.1f}")
    print("OUTPUTS_SAVED=4 CSV files")

if __name__ == "__main__":
    main()
