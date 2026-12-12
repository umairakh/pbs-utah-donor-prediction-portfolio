from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / 'individual_modeling' / 'outputs'
DATASET_PATH = OUTPUT_DIR / 'regression_modeling_dataset.csv'
METRICS_PATH = OUTPUT_DIR / 'fy2026_final_holdout_metrics.csv'
REPORT_PATH = OUTPUT_DIR / 'fy2026_final_holdout_report.md'
RANKING_PATH = OUTPUT_DIR / 'fy2026_donor_rankings.csv'
TRAIN_SCRIPT_PATH = REPO_ROOT / 'individual_modeling' / 'train_regression_models.py'

ID_COL = 'constituent_id'
FY_COL = 'prediction_fy'
TARGET_COL = 'target_total'
HOLDOUT_FY = 2026
TRAIN_FYS = [2022, 2023, 2024, 2025]


def load_training_module():
    spec = importlib.util.spec_from_file_location('train_regression_models', TRAIN_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f'Could not load training module from {TRAIN_SCRIPT_PATH}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    actual_arr = actual.to_numpy(dtype=float)
    return {
        'mae': float(mean_absolute_error(actual_arr, predicted)),
        'rmse': float(np.sqrt(mean_squared_error(actual_arr, predicted))),
        'r2': float(r2_score(actual_arr, predicted)),
    }


def compute_rank_summary(actual: pd.Series, predicted: np.ndarray, top_k: int) -> dict:
    ranked = pd.DataFrame({
        'actual': actual.reset_index(drop=True),
        'predicted': predicted,
    }).sort_values('predicted', ascending=False).reset_index(drop=True)
    top = ranked.head(top_k)
    return {
        f'top_{top_k}_actual_giving': float(top['actual'].sum()),
        f'top_{top_k}_250_plus': int(top['actual'].ge(250).sum()),
        f'top_{top_k}_500_plus': int(top['actual'].ge(500).sum()),
        f'top_{top_k}_1000_plus': int(top['actual'].ge(1000).sum()),
    }



def compute_upgrade_metrics(holdout_df, predictions, top_k):
    prospects = holdout_df[
        holdout_df["prior_year_total"] < 1000
    ].copy()

    prospects["prediction"] = predictions[
        (holdout_df["prior_year_total"] < 1000).to_numpy()
    ]

    prospects["upgraded"] = prospects["target_total"] >= 1000

    ranked = prospects.sort_values(
        ["prediction", "constituent_id"],
        ascending=[False, True]
    )

    selected = ranked.head(top_k)

    identified = int(selected["upgraded"].sum())
    total_upgrades = int(prospects["upgraded"].sum())

    precision = identified / len(selected) if len(selected) else 0
    recall = identified / total_upgrades if total_upgrades else 0

    base_rate = prospects["upgraded"].mean()
    lift = precision / base_rate if base_rate else 0

    return {
        f"upgrade_top_{top_k}_identified": identified,
        f"upgrade_top_{top_k}_precision": precision,
        f"upgrade_top_{top_k}_recall": recall,
        f"upgrade_top_{top_k}_lift": lift,
        "total_upgrade_prospects": len(prospects),
        "total_actual_upgrades": total_upgrades,
    }


def percent_improvement_vs_baseline(model_value: float, baseline_value: float) -> float:
    if baseline_value == 0:
        return 0.0 if model_value == 0 else 100.0
    return float(((model_value - baseline_value) / abs(baseline_value)) * 100.0)


def summarize_results(model_actual: pd.Series, model_pred: np.ndarray, baseline_actual: pd.Series, baseline_pred: np.ndarray) -> dict:
    result = compute_metrics(model_actual, model_pred)
    result.update({'model': 'two_stage_expected_giving'})
    result.update(compute_rank_summary(model_actual, model_pred, 100))
    result.update(compute_rank_summary(model_actual, model_pred, 500))

    base_summary = compute_metrics(baseline_actual, baseline_pred)
    result['baseline_mae'] = base_summary['mae']
    result['baseline_rmse'] = base_summary['rmse']
    result['baseline_r2'] = base_summary['r2']

    baseline_top100 = compute_rank_summary(baseline_actual, baseline_pred, 100)
    baseline_top500 = compute_rank_summary(baseline_actual, baseline_pred, 500)
    result['baseline_top_100_actual_giving'] = baseline_top100['top_100_actual_giving']
    result['baseline_top_500_actual_giving'] = baseline_top500['top_500_actual_giving']

    result['top_100_percent_improvement_vs_baseline'] = percent_improvement_vs_baseline(
        result['top_100_actual_giving'],
        baseline_top100['top_100_actual_giving'],
    )
    result['top_500_percent_improvement_vs_baseline'] = percent_improvement_vs_baseline(
        result['top_500_actual_giving'],
        baseline_top500['top_500_actual_giving'],
    )

    total_eligible_giving = float(baseline_actual.sum())
    result['eligible_total_fy2026_giving'] = total_eligible_giving
    result['top_100_share_of_total'] = float(result['top_100_actual_giving'] / total_eligible_giving) if total_eligible_giving else 0.0
    result['top_500_share_of_total'] = float(result['top_500_actual_giving'] / total_eligible_giving) if total_eligible_giving else 0.0

    result['baseline_top_100_share_of_total'] = float(baseline_top100['top_100_actual_giving'] / total_eligible_giving) if total_eligible_giving else 0.0
    result['baseline_top_500_share_of_total'] = float(baseline_top500['top_500_actual_giving'] / total_eligible_giving) if total_eligible_giving else 0.0

    return result


def build_holdout_rankings(holdout_df: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    ranking = pd.DataFrame({
        'constituent_id': holdout_df[ID_COL].astype(str),
        'prediction_fy': holdout_df[FY_COL].astype(int),
        'predicted_expected_giving': predicted.astype(float),
        'actual_fy2026_giving': holdout_df[TARGET_COL].astype(float),
        'prior_year_total': holdout_df['prior_year_total'].fillna(0.0).astype(float),
    }).sort_values('predicted_expected_giving', ascending=False).reset_index(drop=True)
    ranking['rank'] = np.arange(1, len(ranking) + 1)
    ranking = ranking[['rank', 'constituent_id', 'prediction_fy', 'predicted_expected_giving', 'actual_fy2026_giving', 'prior_year_total']]
    return ranking


def build_report(metrics_df: pd.DataFrame) -> str:
    lines = [
        '# PBS Utah donor final holdout evaluation',
        '',
        '## Scope',
        '',
        '- Train years: FY2022–FY2025',
        '- Final holdout: FY2026 only',
        '- Selected model: two-stage expected-giving model using the validated preprocessing and feature set from `train_regression_models.py`',
        '- Benchmark: prior-year giving baseline',
        '- Goal: evaluate ranked expected giving for eligible FY2026 donors',
        '',
        '## Held-out validation summary',
        '',
        metrics_df.to_markdown(index=False),
        '',
        '## Operational notes',
        '',
        '- FY2026 was not used for tuning or model selection.',
        '- Rankings were generated only on saveable eligible FY2026 donor-year rows.',
        '- The holdout evaluation is intentionally one-time and final.',
    ]
    return '\n'.join(lines) + '\n'


def main() -> None:
    start_total = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_module = load_training_module()
    validate_dataset = training_module.validate_dataset
    audit_feature_columns = training_module.audit_feature_columns
    prepare_feature_frame = training_module.prepare_feature_frame
    REQUIRED_FEATURES = training_module.REQUIRED_SOURCE_FEATURES

    print('[INFO] Loading regression modeling dataset ...')
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    print(f'[INFO] Dataset loaded in {time.perf_counter() - start_total:.2f}s; rows={len(df)}, columns={len(df.columns)}')

    validate_dataset(df)

    feature_cols = audit_feature_columns(df)
    missing_required = [c for c in REQUIRED_FEATURES if c not in feature_cols]
    if missing_required:
        raise KeyError(f'Modeling dataset is missing required features for holdout evaluation: {missing_required}')

    train_df = df[df[FY_COL].isin(TRAIN_FYS)].copy()
    holdout_df = df[df[FY_COL] == HOLDOUT_FY].copy()

    assert not train_df.duplicated(subset=[ID_COL, FY_COL]).any(), 'Training donor-year keys must be unique.'
    assert not holdout_df.duplicated(subset=[ID_COL, FY_COL]).any(), 'FY2026 donor-year keys must be unique.'
    assert not holdout_df.empty, 'FY2026 holdout subset is empty.'

    print('[INFO] Training two-stage expected-giving model on FY2022–FY2025 ...')
    model_start = time.perf_counter()
    X_train = prepare_feature_frame(train_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]])[feature_cols].copy()
    X_holdout = prepare_feature_frame(holdout_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]])[feature_cols].copy()

    y_train = train_df[TARGET_COL].astype(float)
    y_holdout = holdout_df[TARGET_COL].astype(float)

    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_holdout_imp = imputer.transform(X_holdout)

    stage1 = HistGradientBoostingClassifier(
        random_state=42,
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=20,
    )
    stage1.fit(X_train_imp, (y_train > 0).astype(int))

    positive_mask = y_train > 0
    stage2 = HistGradientBoostingRegressor(
        random_state=42,
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=20,
    )
    stage2.fit(X_train_imp[positive_mask], y_train[positive_mask])

    give_prob = stage1.predict_proba(X_holdout_imp)[:, 1]
    amount_pred = stage2.predict(X_holdout_imp)
    holdout_pred = give_prob * amount_pred

    baseline_pred = holdout_df['prior_year_total'].fillna(0.0).astype(float).to_numpy()
    baseline_metrics = summarize_results(y_holdout, baseline_pred, y_holdout, baseline_pred)
    model_metrics = summarize_results(y_holdout, holdout_pred, y_holdout, baseline_pred)
    metrics_df = pd.DataFrame([
        {
            'model': 'prior_year_baseline',
            'fy': HOLDOUT_FY,
            **{k: v for k, v in baseline_metrics.items() if not k.startswith('baseline_') and k not in {'model', 'fy'}},
            'baseline_top_100_actual_giving': baseline_metrics['baseline_top_100_actual_giving'],
            'baseline_top_500_actual_giving': baseline_metrics['baseline_top_500_actual_giving'],
            'top_100_percent_improvement_vs_baseline': 0.0,
            'top_500_percent_improvement_vs_baseline': 0.0,
            'eligible_total_fy2026_giving': baseline_metrics['eligible_total_fy2026_giving'],
            'top_100_share_of_total': baseline_metrics['top_100_share_of_total'],
            'top_500_share_of_total': baseline_metrics['top_500_share_of_total'],
        },
        {
            'model': 'two_stage_expected_giving',
            'fy': HOLDOUT_FY,
            'mae': model_metrics['mae'],
            'rmse': model_metrics['rmse'],
            'r2': model_metrics['r2'],
            'top_100_actual_giving': model_metrics['top_100_actual_giving'],
            'top_500_actual_giving': model_metrics['top_500_actual_giving'],
            'top_100_250_plus': model_metrics['top_100_250_plus'],
            'top_100_500_plus': model_metrics['top_100_500_plus'],
            'top_100_1000_plus': model_metrics['top_100_1000_plus'],
            'top_500_250_plus': model_metrics['top_500_250_plus'],
            'top_500_500_plus': model_metrics['top_500_500_plus'],
            'top_500_1000_plus': model_metrics['top_500_1000_plus'],
            'baseline_top_100_actual_giving': model_metrics['baseline_top_100_actual_giving'],
            'baseline_top_500_actual_giving': model_metrics['baseline_top_500_actual_giving'],
            'top_100_percent_improvement_vs_baseline': model_metrics['top_100_percent_improvement_vs_baseline'],
            'top_500_percent_improvement_vs_baseline': model_metrics['top_500_percent_improvement_vs_baseline'],
            'eligible_total_fy2026_giving': model_metrics['eligible_total_fy2026_giving'],
            'top_100_share_of_total': model_metrics['top_100_share_of_total'],
            'top_500_share_of_total': model_metrics['top_500_share_of_total'],
        },
    ])

    for model_name, predictions in [
        ("prior_year_baseline", baseline_pred),
        ("two_stage_expected_giving", holdout_pred),
    ]:
        row_mask = metrics_df["model"] == model_name

        for k in [100, 500]:
            upgrade_metrics = compute_upgrade_metrics(
                holdout_df, predictions, k
            )

            for metric, value in upgrade_metrics.items():
                metrics_df.loc[row_mask, metric] = value

    metrics_df = metrics_df.sort_values('model').reset_index(drop=True)
    metrics_df.to_csv(METRICS_PATH, index=False)
    print(f'[INFO] Final holdout model trained in {time.perf_counter() - model_start:.2f}s')

    ranking_df = build_holdout_rankings(holdout_df, holdout_pred)
    ranking_df.to_csv(RANKING_PATH, index=False)

    report = build_report(metrics_df)
    REPORT_PATH.write_text(report, encoding='utf-8')

    print(f'[INFO] Final holdout metrics saved to: {METRICS_PATH}')
    print(f'[INFO] Final holdout ranking saved to: {RANKING_PATH}')
    print(f'[INFO] Final holdout report saved to: {REPORT_PATH}')
    print(f'[INFO] Total elapsed time: {time.perf_counter() - start_total:.2f}s')
    print(metrics_df.to_string(index=False))


if __name__ == '__main__':
    main()
