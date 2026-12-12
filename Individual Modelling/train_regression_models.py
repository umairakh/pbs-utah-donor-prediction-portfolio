from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / 'individual_modeling' / 'outputs'
DATASET_PATH = OUTPUT_DIR / 'regression_modeling_dataset.csv'
METRICS_PATH = OUTPUT_DIR / 'regression_model_validation_metrics.csv'
REPORT_PATH = OUTPUT_DIR / 'regression_model_validation_report.md'

VALIDATION_FYS = [2024, 2025]
TARGET_COL = 'target_total'
ID_COL = 'constituent_id'
FY_COL = 'prediction_fy'
HOLDOUT_FY = 2026
REQUIRED_SOURCE_FEATURES = [
    'prior_year_total',
    'prior_2_year_total',
    'prior_3_year_total',
    'prior_year_gift_count',
    'prior_2_year_gift_count',
    'prior_3_year_gift_count',
    'days_since_last_donation',
    'historical_giving_trend',
]

MODEL_FEATURES = REQUIRED_SOURCE_FEATURES.copy()



def validate_dataset(df: pd.DataFrame) -> None:
    required = [ID_COL, FY_COL, TARGET_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f'Modeling dataset is missing required columns: {missing}')

    assert not df.duplicated(subset=[ID_COL, FY_COL]).any(), 'Duplicate donor-year keys remain.'
    assert pd.api.types.is_numeric_dtype(df[TARGET_COL]), 'target_total must be numeric.'
    assert (df[TARGET_COL] >= 0).all(), 'target_total contains negative values.'
    assert df[TARGET_COL].notna().all(), 'target_total contains missing values.'

    feature_cols = [c for c in df.columns if c not in {ID_COL, FY_COL, TARGET_COL}]
    assert len(feature_cols) > 0, 'No feature columns were found in the modeling dataset.'

    if 'eligible' in df.columns:
        assert df['eligible'].notna().all(), 'eligible contains missing values.'

    if 'prediction_fy' in df.columns:
        assert df['prediction_fy'].isin([2022, 2023, 2024, 2025, 2026]).all(), 'Unexpected fiscal years found.'

    missing_required = [c for c in REQUIRED_SOURCE_FEATURES if c not in df.columns]
    if missing_required:
        raise KeyError(f'Modeling dataset is missing required source features: {missing_required}')


def audit_feature_columns(df: pd.DataFrame) -> list[str]:
    missing = [c for c in MODEL_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f'Missing model features: {missing}')

    nonnumeric = [
        c for c in MODEL_FEATURES
        if not pd.api.types.is_numeric_dtype(df[c])
    ]
    if nonnumeric:
        raise TypeError(f'Model features must be numeric: {nonnumeric}')

    return MODEL_FEATURES.copy()



def make_missingness_indicator(frame: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    frame = frame.copy()
    frame[f'{feature_name}_missing'] = frame[feature_name].isna().astype(int)
    return frame


def build_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    feature_cols = audit_feature_columns(df)
    model_df = df[feature_cols].copy()

    if 'historical_giving_trend' in model_df.columns:
        model_df = make_missingness_indicator(model_df, 'historical_giving_trend')
        feature_cols = list(model_df.columns)

    feature_cols = [c for c in feature_cols if c not in {ID_COL, FY_COL, TARGET_COL}]
    model_df = model_df[feature_cols]
    return model_df, feature_cols, [c for c in feature_cols if c.endswith('_missing')]


def safe_imputer(feature_df: pd.DataFrame) -> Pipeline:
    num_cols = [c for c in feature_df.columns if pd.api.types.is_numeric_dtype(feature_df[c])]
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
    ])


def evaluate_rank_metrics(actual: pd.Series, predicted: np.ndarray, top_k: int) -> dict:
    ranked = pd.DataFrame({'target_total': actual.reset_index(drop=True), 'predicted': predicted}).sort_values('predicted', ascending=False).reset_index(drop=True)
    top = ranked.head(top_k)
    return {
        f'top_{top_k}_actual_giving': float(top['target_total'].sum()),
        f'top_{top_k}_250_plus': int(top['target_total'].ge(250).sum()),
        f'top_{top_k}_500_plus': int(top['target_total'].ge(500).sum()),
        f'top_{top_k}_1000_plus': int(top['target_total'].ge(1000).sum()),
    }


def compute_baseline_predictions(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    train_prior = train_df['prior_year_total'].fillna(0.0)
    valid_prior = valid_df['prior_year_total'].fillna(0.0)
    train_avg3 = (train_df['prior_3_year_total'].fillna(0.0) / 3.0)
    valid_avg3 = (valid_df['prior_3_year_total'].fillna(0.0) / 3.0)
    return train_prior.to_numpy(), valid_prior.to_numpy(), train_avg3.to_numpy(), valid_avg3.to_numpy()


def compute_metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    actual = actual.to_numpy()
    return {
        'mae': float(mean_absolute_error(actual, predicted)),
        'rmse': float(np.sqrt(mean_squared_error(actual, predicted))),
        'r2': float(r2_score(actual, predicted)),
    }


def fit_regressor(train_X: pd.DataFrame, train_y: pd.Series) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        random_state=42,
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=20,
        loss='squared_error',
    )
    model.fit(train_X, train_y)
    return model


def fit_classifier(train_X: pd.DataFrame, train_y_indicator: pd.Series) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        random_state=42,
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=20,
    )
    model.fit(train_X, train_y_indicator)
    return model


def fit_positive_regressor(train_X: pd.DataFrame, train_y: pd.Series) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        random_state=42,
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=20,
        loss='squared_error',
    )
    model.fit(train_X, train_y)
    return model


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    if 'historical_giving_trend' in frame.columns:
        frame['historical_giving_trend_missing'] = frame['historical_giving_trend'].isna().astype(int)
    return frame


def summarize_model_metrics(y_valid: pd.Series, pred: np.ndarray, fy: int, model_name: str) -> dict:
    metrics = compute_metrics(y_valid, pred)
    metrics.update({
        'fy': int(fy),
        'model': model_name,
    })
    metrics.update(evaluate_rank_metrics(y_valid, pred, 100))
    metrics.update(evaluate_rank_metrics(y_valid, pred, 500))
    return metrics


def train_and_evaluate_year(train_df: pd.DataFrame, valid_df: pd.DataFrame, feature_cols: list[str], model_name: str) -> dict:
    X_train = prepare_feature_frame(train_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]]).loc[:, feature_cols]
    X_valid = prepare_feature_frame(valid_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]]).loc[:, feature_cols]

    y_train = train_df[TARGET_COL].astype(float)
    y_valid = valid_df[TARGET_COL].astype(float)

    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_valid_imp = imputer.transform(X_valid)

    if model_name == 'direct_hgb':
        model = HistGradientBoostingRegressor(
            random_state=42,
            max_depth=6,
            learning_rate=0.05,
            max_iter=300,
            min_samples_leaf=20,
        )
        model.fit(X_train_imp, y_train)
        pred = model.predict(X_valid_imp)
    elif model_name == 'two_stage':
        if X_train_imp.shape[1] == 0:
            raise ValueError('No valid features remain after filtering.')

        pos_indicator = (y_train > 0).astype(int)
        clf = HistGradientBoostingClassifier(
            random_state=42,
            max_depth=6,
            learning_rate=0.05,
            max_iter=300,
            min_samples_leaf=20,
        )
        clf.fit(X_train_imp, pos_indicator)

        positive_mask = y_train > 0
        reg = HistGradientBoostingRegressor(
            random_state=42,
            max_depth=6,
            learning_rate=0.05,
            max_iter=300,
            min_samples_leaf=20,
        )
        reg.fit(X_train_imp[positive_mask], y_train[positive_mask])

        give_prob = clf.predict_proba(X_valid_imp)[:, 1]
        amount_pred = reg.predict(X_valid_imp)
        pred = give_prob * amount_pred
    else:
        raise ValueError(f'Unknown model_name: {model_name}')

    return summarize_model_metrics(y_valid, pred, int(valid_df[FY_COL].iloc[0]), model_name)


def baseline_performance(train_df: pd.DataFrame, valid_df: pd.DataFrame, baseline_type: str) -> dict:
    y_valid = valid_df[TARGET_COL].astype(float)
    if baseline_type == 'prior_year_total':
        pred = valid_df['prior_year_total'].fillna(0.0).to_numpy()
    elif baseline_type == 'avg_3yr':
        pred = (valid_df['prior_3_year_total'].fillna(0.0) / 3.0).to_numpy()
    else:
        raise ValueError(f'Unknown baseline type: {baseline_type}')

    return summarize_model_metrics(y_valid, pred, int(valid_df[FY_COL].iloc[0]), baseline_type)


def summarize_results(results: list[dict]) -> pd.DataFrame:
    summary = pd.DataFrame(results)
    return summary


def build_report(summary: pd.DataFrame) -> str:
    lines = [
        '# PBS Utah donor regression model validation',
        '',
        '## Scope',
        '',
        '- Dataset: `individual_modeling/outputs/regression_modeling_dataset.csv`',
        '- Target: `target_total`',
        '- Unit: donor-year panel at the start of the prediction fiscal year',
        '- Holdout: FY2026 is reserved and not used for model selection or tuning.',
        '- Validation years: FY2024 and FY2025 using expanding windows.',
        '',
        '## Validation plan',
        '',
        '- Train FY2022–FY2023; validate FY2024.',
        '- Train FY2022–FY2024; validate FY2025.',
        '- Rank eligible donors within each validation year by predicted giving.',
        '- Evaluate baseline and candidate models on MAE, RMSE, R-squared, top-100/top-500 giving captured, and actual $250+/ $500+ donors identified.',
        '',
        '## Results',
        '',
        summary.to_markdown(index=False),
        '',
        '## Recommendation',
        '',
        '- Model selection emphasizes out-of-sample top-500 giving captured and stability, not just MAE or R-squared alone.',
        '- FY2026 remains untouched for final holdout evaluation after the recommended model is chosen.',
        '',
    ]
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description='Train and validate PBS Utah donor regression models.')
    parser.add_argument('--quick', action='store_true', help='Run only FY2024 validation with baselines and the direct HGB model.')
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_fys = [2024] if args.quick else VALIDATION_FYS

    print('[INFO] Loading dataset ...')
    start = time.perf_counter()
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    print(f'[INFO] Data loaded in {time.perf_counter() - start:.2f}s; rows={len(df)}, cols={len(df.columns)}')

    validate_dataset(df)

    feature_cols = audit_feature_columns(df)
    required_feature_checks = REQUIRED_SOURCE_FEATURES
    missing_required = [c for c in required_feature_checks if c not in feature_cols]
    if missing_required:
        raise KeyError(f'Modeling dataset is missing required features after duplicate-feature audit: {missing_required}')

    print('[INFO] Feature audit complete; selected feature columns:')
    print(', '.join(feature_cols))
    results = []

    for fy in validation_fys:
        print(f'\n[INFO] Beginning validation for FY{fy} ...')
        fy_start = time.perf_counter()
        valid_df = df[df[FY_COL] == fy].copy()
        train_df = df[df[FY_COL] < fy].copy()

        if train_df.empty or valid_df.empty:
            raise ValueError(f'No train/validation rows available for FY{fy}.')

        train_df = train_df.sort_values([ID_COL, FY_COL]).reset_index(drop=True)
        valid_df = valid_df.sort_values([ID_COL, FY_COL]).reset_index(drop=True)

        assert not train_df.duplicated(subset=[ID_COL, FY_COL]).any(), f'Train frame contains duplicate donor-year rows for FY{fy}.'
        assert not valid_df.duplicated(subset=[ID_COL, FY_COL]).any(), f'Validation frame contains duplicate donor-year rows for FY{fy}.'

        print('[INFO] Evaluating prior-year and 3-year baselines ...')
        base_start = time.perf_counter()
        baseline_1 = baseline_performance(train_df, valid_df, 'prior_year_total')
        baseline_2 = baseline_performance(train_df, valid_df, 'avg_3yr')
        results.extend([baseline_1, baseline_2])
        print(f'[INFO] Baselines finished in {time.perf_counter() - base_start:.2f}s')

        if args.quick:
            model_name = 'direct_hgb'
            print('[INFO] Training direct HGB model on FY2022–FY2023 ...')
            model_start = time.perf_counter()
            X_train = prepare_feature_frame(train_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]])[feature_cols]
            X_valid = prepare_feature_frame(valid_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]])[feature_cols]
            y_train = train_df[TARGET_COL].astype(float)
            y_valid = valid_df[TARGET_COL].astype(float)
            imputer = SimpleImputer(strategy='median')
            X_train_imp = imputer.fit_transform(X_train)
            X_valid_imp = imputer.transform(X_valid)
            direct_model = HistGradientBoostingRegressor(
                random_state=42,
                max_depth=6,
                learning_rate=0.05,
                max_iter=300,
                min_samples_leaf=20,
            )
            direct_model.fit(X_train_imp, y_train)
            direct_pred = direct_model.predict(X_valid_imp)
            metrics = summarize_model_metrics(y_valid, direct_pred, fy, model_name)
            results.append(metrics)
            metrics_df = pd.DataFrame(results)
            metrics_df = metrics_df.sort_values(['fy', 'model']).reset_index(drop=True)
            metrics_df.to_csv(METRICS_PATH, index=False)
            print(f'[INFO] Direct HGB model finished in {time.perf_counter() - model_start:.2f}s')
        else:
            print('[INFO] Training direct HGB model ...')
            model_start = time.perf_counter()
            X_train = prepare_feature_frame(train_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]])[feature_cols]
            X_valid = prepare_feature_frame(valid_df[feature_cols + [ID_COL, FY_COL, TARGET_COL]])[feature_cols]
            y_train = train_df[TARGET_COL].astype(float)
            y_valid = valid_df[TARGET_COL].astype(float)
            imputer = SimpleImputer(strategy='median')
            X_train_imp = imputer.fit_transform(X_train)
            X_valid_imp = imputer.transform(X_valid)
            direct_model = HistGradientBoostingRegressor(
                random_state=42,
                max_depth=6,
                learning_rate=0.05,
                max_iter=300,
                min_samples_leaf=20,
            )
            direct_model.fit(X_train_imp, y_train)
            direct_pred = direct_model.predict(X_valid_imp)
            direct_metrics = summarize_model_metrics(y_valid, direct_pred, fy, 'direct_hgb')
            results.append(direct_metrics)
            metrics_df = pd.DataFrame(results)
            metrics_df = metrics_df.sort_values(['fy', 'model']).reset_index(drop=True)
            metrics_df.to_csv(METRICS_PATH, index=False)
            print(f'[INFO] Direct HGB model finished in {time.perf_counter() - model_start:.2f}s')

            print('[INFO] Training two-stage model ...')
            two_stage_start = time.perf_counter()
            pos_mask = y_train > 0
            stage1 = HistGradientBoostingClassifier(
                random_state=42,
                max_depth=6,
                learning_rate=0.05,
                max_iter=300,
                min_samples_leaf=20,
            )
            stage1.fit(X_train_imp, (y_train > 0).astype(int))
            stage2 = HistGradientBoostingRegressor(
                random_state=42,
                max_depth=6,
                learning_rate=0.05,
                max_iter=300,
                min_samples_leaf=20,
            )
            stage2.fit(X_train_imp[pos_mask], y_train[pos_mask])
            give_prob = stage1.predict_proba(X_valid_imp)[:, 1]
            stage2_pred = stage2.predict(X_valid_imp)
            two_stage_pred = give_prob * stage2_pred
            two_stage_metrics = summarize_model_metrics(y_valid, two_stage_pred, fy, 'two_stage')
            results.append(two_stage_metrics)
            metrics_df = pd.DataFrame(results)
            metrics_df = metrics_df.sort_values(['fy', 'model']).reset_index(drop=True)
            metrics_df.to_csv(METRICS_PATH, index=False)
            print(f'[INFO] Two-stage model finished in {time.perf_counter() - two_stage_start:.2f}s')

        print(f'[INFO] FY{fy} validation completed in {time.perf_counter() - fy_start:.2f}s')

    metrics_df = pd.DataFrame(results)
    metrics_df = metrics_df.sort_values(['fy', 'model']).reset_index(drop=True)
    metrics_df.to_csv(METRICS_PATH, index=False)

    report = build_report(metrics_df)
    REPORT_PATH.write_text(report, encoding='utf-8')

    print(f'VALIDATION_RESULTS_PATH={METRICS_PATH}')
    print(f'REPORT_PATH={REPORT_PATH}')
    print(metrics_df.to_string(index=False))


if __name__ == '__main__':
    main()
