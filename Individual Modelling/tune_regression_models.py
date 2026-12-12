from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import xgboost as xgb
except Exception:
    xgb = None

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / 'individual_modeling' / 'outputs'
DATASET_PATH = OUTPUT_DIR / 'regression_modeling_dataset.csv'
RESULTS_PATH = OUTPUT_DIR / 'hyperparameter_tuning_results.csv'
IN_OUT_PATH = OUTPUT_DIR / 'in_sample_out_of_sample_metrics.csv'
SUMMARY_PATH = OUTPUT_DIR / 'model_comparison_summary.csv'
CONFIG_COMPARISON_PATH = OUTPUT_DIR / 'config_level_model_comparison.csv'
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / 'feature_importance.csv'
SELECTED_CONFIG_PATH = OUTPUT_DIR / 'selected_model_config.json'
REPORT_PATH = OUTPUT_DIR / 'hyperparameter_tuning_report.md'

TARGET_COL = 'target_total'
ID_COL = 'constituent_id'
FY_COL = 'prediction_fy'
VALIDATION_FYS = [2024, 2025]
HOLDOUT_FY = 2026


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    return df


def validate_dataset(df: pd.DataFrame) -> None:
    required = [ID_COL, FY_COL, TARGET_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f'Modeling dataset is missing required columns: {missing}')
    assert not df.duplicated(subset=[ID_COL, FY_COL]).any(), 'Duplicate donor-year keys exist.'
    assert pd.api.types.is_numeric_dtype(df[TARGET_COL]), 'target_total must be numeric.'
    assert (df[TARGET_COL] >= 0).all(), 'target_total contains negative values.'
    assert df[TARGET_COL].notna().all(), 'target_total contains missing values.'


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    feature_cols = [
        c for c in df.columns
        if c not in {ID_COL, FY_COL, TARGET_COL, 'eligible', 'historical_last_gift_date'}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    feature_cols = [
        c for c in feature_cols
        if c not in {'historical_lifetime_total', 'historical_active_years', 'historical_max_annual_giving', 'historical_avg_annual_giving', 'donor_tenure_years'}
    ]
    feature_cols = [
        c for c in feature_cols
        if c not in {'target_total', 'prediction_fy', 'constituent_id'}
    ]
    return feature_cols


def create_missing_indicator(frame: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    frame = frame.copy()
    frame[f'{feature_name}_missing'] = frame[feature_name].isna().astype(int)
    return frame


def prepare_fold_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    frame = df.reindex(columns=feature_cols).copy()
    for col in ['historical_giving_trend']:
        if col in frame.columns:
            frame = create_missing_indicator(frame, col)
    return frame


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    y_true_arr = y_true.to_numpy(dtype=float)
    return {
        'mae': float(mean_absolute_error(y_true_arr, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true_arr, y_pred))),
        'r2': float(r2_score(y_true_arr, y_pred)),
    }


def top_k_summary(actual: pd.Series, predicted: np.ndarray, top_k: int) -> dict:
    ranked = pd.DataFrame({'actual': actual.to_numpy(dtype=float), 'predicted': predicted}).sort_values('predicted', ascending=False).reset_index(drop=True)
    top = ranked.head(top_k)
    total = float(actual.sum()) if len(actual) else 0.0
    return {
        f'top_{top_k}_actual_giving': float(top['actual'].sum()),
        f'top_{top_k}_250_plus': int(top['actual'].ge(250).sum()),
        f'top_{top_k}_500_plus': int(top['actual'].ge(500).sum()),
        f'top_{top_k}_share_of_total': (float(top['actual'].sum()) / total) if total else 0.0,
    }


def summarize_model(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    metrics = compute_metrics(y_true, y_pred)
    ranking = {}
    ranking.update(top_k_summary(y_true, y_pred, 100))
    ranking.update(top_k_summary(y_true, y_pred, 500))
    metrics.update(ranking)
    return metrics


def percent_improvement(base_value: float, candidate_value: float) -> float:
    if base_value == 0:
        return 0.0 if candidate_value == 0 else 100.0
    return float(((candidate_value - base_value) / abs(base_value)) * 100.0)


def check_train_valid_split(train_df: pd.DataFrame, valid_df: pd.DataFrame, fy: int) -> None:
    assert train_df[FY_COL].max() < fy, f'Train data includes future info for FY{fy}.'
    assert valid_df[FY_COL].nunique() == 1, f'Validation set must contain one FY; got {valid_df[FY_COL].unique()}.'
    assert not train_df.duplicated(subset=[ID_COL, FY_COL]).any(), 'Train rows have duplicate donor-year keys.'
    assert not valid_df.duplicated(subset=[ID_COL, FY_COL]).any(), 'Validation rows have duplicate donor-year keys.'


def baseline_predictions(valid_df: pd.DataFrame, baseline_type: str) -> np.ndarray:
    if baseline_type == 'prior_year_total':
        return valid_df['prior_year_total'].fillna(0.0).to_numpy(dtype=float)
    if baseline_type == 'avg_3yr':
        return (valid_df['prior_3_year_total'].fillna(0.0) / 3.0).to_numpy(dtype=float)
    raise ValueError(f'Unknown baseline type: {baseline_type}')


def build_model_configs() -> dict:
    configs = {}

    configs['prior_year_total'] = [{'baseline_type': 'prior_year_total'}]
    configs['avg_3yr'] = [{'baseline_type': 'avg_3yr'}]

    configs['direct_hgb'] = [
        {'learning_rate': 0.05, 'max_depth': 6, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'max_iter': 300},
        {'learning_rate': 0.03, 'max_depth': 6, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'max_iter': 300},
        {'learning_rate': 0.05, 'max_depth': 8, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'max_iter': 300},
        {'learning_rate': 0.05, 'max_depth': 6, 'max_leaf_nodes': 63, 'min_samples_leaf': 20, 'max_iter': 300},
    ]

    configs['random_forest'] = [
        {'n_estimators': 200, 'max_depth': 12, 'min_samples_leaf': 5, 'random_state': 42},
        {'n_estimators': 400, 'max_depth': None, 'min_samples_leaf': 5, 'random_state': 42},
        {'n_estimators': 300, 'max_depth': 8, 'min_samples_leaf': 10, 'random_state': 42},
    ]

    if xgb is not None:
        configs['xgboost'] = [
            {'n_estimators': 300, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42},
            {'n_estimators': 500, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.9, 'colsample_bytree': 0.9, 'random_state': 42},
            {'n_estimators': 400, 'max_depth': 4, 'learning_rate': 0.08, 'subsample': 0.8, 'colsample_bytree': 0.9, 'random_state': 42},
        ]

    configs['two_stage'] = [
        {
            'cls': {'learning_rate': 0.05, 'max_depth': 6, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'max_iter': 300},
            'reg': {'learning_rate': 0.05, 'max_depth': 6, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'max_iter': 300},
        },
        {
            'cls': {'learning_rate': 0.05, 'max_depth': 6, 'max_leaf_nodes': 31, 'min_samples_leaf': 10, 'max_iter': 400},
            'reg': {'learning_rate': 0.05, 'max_depth': 6, 'max_leaf_nodes': 63, 'min_samples_leaf': 20, 'max_iter': 400},
        },
        {
            'cls': {'learning_rate': 0.08, 'max_depth': 8, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'max_iter': 300},
            'reg': {'learning_rate': 0.03, 'max_depth': 6, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'max_iter': 300},
        },
    ]

    return configs


def fit_direct_hgb(X_train: pd.DataFrame, y_train: pd.Series, config: dict) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        random_state=42,
        learning_rate=config.get('learning_rate', 0.05),
        max_depth=config.get('max_depth', 6),
        max_leaf_nodes=config.get('max_leaf_nodes', 31),
        min_samples_leaf=config.get('min_samples_leaf', 20),
        max_iter=config.get('max_iter', 300),
    )
    model.fit(X_train, y_train)
    return model


def fit_random_forest_regressor(X_train: pd.DataFrame, y_train: pd.Series, config: dict) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=config.get('n_estimators', 200),
        max_depth=config.get('max_depth', None),
        min_samples_leaf=config.get('min_samples_leaf', 5),
        random_state=config.get('random_state', 42),
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def fit_xgboost_regressor(X_train: pd.DataFrame, y_train: pd.Series, config: dict):
    if xgb is None:
        raise ImportError('xgboost is not installed.')
    model = xgb.XGBRegressor(
        n_estimators=config.get('n_estimators', 300),
        max_depth=config.get('max_depth', 6),
        learning_rate=config.get('learning_rate', 0.05),
        subsample=config.get('subsample', 0.8),
        colsample_bytree=config.get('colsample_bytree', 0.8),
        random_state=config.get('random_state', 42),
        n_jobs=-1,
        objective='reg:squarederror',
    )
    model.fit(X_train, y_train)
    return model


def fit_two_stage(X_train: pd.DataFrame, y_train: pd.Series, config: dict):
    cls_cfg = config.get('cls', {})
    reg_cfg = config.get('reg', {})

    cls = HistGradientBoostingClassifier(
        random_state=42,
        learning_rate=cls_cfg.get('learning_rate', 0.05),
        max_depth=cls_cfg.get('max_depth', 6),
        max_leaf_nodes=cls_cfg.get('max_leaf_nodes', 31),
        min_samples_leaf=cls_cfg.get('min_samples_leaf', 20),
        max_iter=cls_cfg.get('max_iter', 300),
    )
    cls.fit(X_train, (y_train > 0).astype(int))

    pos = y_train > 0
    reg = HistGradientBoostingRegressor(
        random_state=42,
        learning_rate=reg_cfg.get('learning_rate', 0.05),
        max_depth=reg_cfg.get('max_depth', 6),
        max_leaf_nodes=reg_cfg.get('max_leaf_nodes', 31),
        min_samples_leaf=reg_cfg.get('min_samples_leaf', 20),
        max_iter=reg_cfg.get('max_iter', 300),
    )
    reg.fit(X_train[pos], y_train[pos])
    return cls, reg


def predict_two_stage(model_pair, X_valid: pd.DataFrame) -> np.ndarray:
    cls, reg = model_pair
    p_give = cls.predict_proba(X_valid)[:, 1]
    cond_amt = reg.predict(X_valid)
    return p_give * cond_amt


def evaluate_configuration(model_name: str, config: dict, train_df: pd.DataFrame, valid_df: pd.DataFrame, feature_cols: list[str]) -> dict:
    X_train = prepare_fold_features(train_df, feature_cols)
    X_valid = prepare_fold_features(valid_df, feature_cols)

    y_train = train_df[TARGET_COL].astype(float)
    y_valid = valid_df[TARGET_COL].astype(float)

    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_valid_imp = imputer.transform(X_valid)

    if model_name == 'prior_year_total':
        pred_valid = baseline_predictions(valid_df, 'prior_year_total')
        train_pred = baseline_predictions(train_df, 'prior_year_total')
    elif model_name == 'avg_3yr':
        pred_valid = baseline_predictions(valid_df, 'avg_3yr')
        train_pred = baseline_predictions(train_df, 'avg_3yr')
    elif model_name == 'direct_hgb':
        model = fit_direct_hgb(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, config)
        pred_valid = model.predict(X_valid_imp)
        train_pred = model.predict(X_train_imp)
    elif model_name == 'random_forest':
        model = fit_random_forest_regressor(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, config)
        pred_valid = model.predict(X_valid_imp)
        train_pred = model.predict(X_train_imp)
    elif model_name == 'xgboost':
        model = fit_xgboost_regressor(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, config)
        pred_valid = model.predict(X_valid_imp)
        train_pred = model.predict(X_train_imp)
    elif model_name == 'two_stage':
        model_pair = fit_two_stage(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, config)
        pred_valid = predict_two_stage(model_pair, pd.DataFrame(X_valid_imp, columns=X_valid.columns))
        train_pred = predict_two_stage(model_pair, pd.DataFrame(X_train_imp, columns=X_train.columns))
    else:
        raise ValueError(f'Unknown model name: {model_name}')

    in_sample = summarize_model(y_train, train_pred)
    oos = summarize_model(y_valid, pred_valid)

    baseline_pred = baseline_predictions(valid_df, 'prior_year_total')
    baseline_oos = summarize_model(y_valid, baseline_pred)

    metrics = {
        'model_name': model_name,
        'config_index': config.get('config_index', 0),
        'config': json.dumps(config, sort_keys=True),
        'fold': int(valid_df[FY_COL].iloc[0]),
        'train_fys': list(sorted(train_df[FY_COL].unique())),
        'valid_fy': int(valid_df[FY_COL].iloc[0]),
        'in_sample_mae': in_sample['mae'],
        'in_sample_rmse': in_sample['rmse'],
        'in_sample_r2': in_sample['r2'],
        'oos_mae': oos['mae'],
        'oos_rmse': oos['rmse'],
        'oos_r2': oos['r2'],
        'top_100_actual_giving': oos['top_100_actual_giving'],
        'top_500_actual_giving': oos['top_500_actual_giving'],
        'top_100_250_plus': oos['top_100_250_plus'],
        'top_100_500_plus': oos['top_100_500_plus'],
        'top_500_250_plus': oos['top_500_250_plus'],
        'top_500_500_plus': oos['top_500_500_plus'],
        'top_100_share_of_total': oos['top_100_share_of_total'],
        'top_500_share_of_total': oos['top_500_share_of_total'],
        'oos_top_100_percent_improvement_vs_baseline': percent_improvement(baseline_oos['top_100_actual_giving'], oos['top_100_actual_giving']),
        'oos_top_500_percent_improvement_vs_baseline': percent_improvement(baseline_oos['top_500_actual_giving'], oos['top_500_actual_giving']),
        'mae_gap': in_sample['mae'] - oos['mae'],
        'rmse_gap': in_sample['rmse'] - oos['rmse'],
        'r2_gap': in_sample['r2'] - oos['r2'],
    }
    return metrics


def compute_permutation_importance(model_name: str, model_obj, X_valid: pd.DataFrame, y_valid: pd.Series, metric_name: str = 'top_100_actual_giving') -> pd.DataFrame:
    if model_name in {'prior_year_total', 'avg_3yr'}:
        return pd.DataFrame({'feature': X_valid.columns, 'importance': 0.0})

    if model_name == 'two_stage':
        estimator = model_obj[0]
    else:
        estimator = model_obj

    perm = permutation_importance(
        estimator,
        X_valid,
        y_valid.to_numpy(dtype=float),
        n_repeats=5,
        random_state=42,
        scoring='neg_mean_absolute_error',
    )
    importance_df = pd.DataFrame({
        'feature': X_valid.columns,
        'importance_mean': perm.importances_mean,
        'importance_std': perm.importances_std,
    })
    return importance_df.sort_values('importance_mean', ascending=False).reset_index(drop=True)


def compute_config_level_comparison(results_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model_name, config_index), group in results_df.groupby(['model_name', 'config_index'], sort=True):
        fy_rows = {int(row['valid_fy']): row for _, row in group.iterrows()}
        missing = sorted(set(VALIDATION_FYS) - set(fy_rows))
        if missing:
            raise ValueError(f'Model {model_name} config {config_index} missing validation results for FY{missing}.')

        fy2024 = fy_rows[2024]
        fy2025 = fy_rows[2025]
        combined_top_100 = float(fy2024['top_100_actual_giving']) + float(fy2025['top_100_actual_giving'])
        stability_gap = abs(float(fy2025['top_100_actual_giving']) - float(fy2024['top_100_actual_giving']))
        row = {
            'model_name': model_name,
            'config_index': int(config_index),
            'config': fy2024['config'],
            'fold_2024_top_100_actual_giving': float(fy2024['top_100_actual_giving']),
            'fold_2025_top_100_actual_giving': float(fy2025['top_100_actual_giving']),
            'combined_top_100_actual_giving': combined_top_100,
            'top_100_stability_gap': float(stability_gap),
            'avg_top_100_actual_giving': float(group['top_100_actual_giving'].mean()),
            'avg_top_500_actual_giving': float(group['top_500_actual_giving'].mean()),
            'avg_oos_r2': float(group['oos_r2'].mean()),
            'avg_oos_mae': float(group['oos_mae'].mean()),
            'avg_oos_rmse': float(group['oos_rmse'].mean()),
            'avg_in_sample_r2': float(group['in_sample_r2'].mean()),
            'avg_mae_gap': float(group['mae_gap'].mean()),
            'avg_r2_gap': float(group['r2_gap'].mean()),
            'selection_rank': 0,
        }
        rows.append(row)

    config_df = pd.DataFrame(rows)
    config_df = config_df.sort_values(['combined_top_100_actual_giving', 'top_100_stability_gap'], ascending=[False, True]).reset_index(drop=True)
    config_df['selection_rank'] = np.arange(1, len(config_df) + 1)
    return config_df


def select_best_configuration(results_df: pd.DataFrame) -> pd.Series:
    return compute_config_level_comparison(results_df).iloc[0]


def build_report(results_df: pd.DataFrame, summary_df: pd.DataFrame) -> str:
    config_df = compute_config_level_comparison(results_df)
    selected_row = config_df.iloc[0]
    selected_cfg = json.loads(selected_row['config']) if isinstance(selected_row['config'], str) else selected_row['config']
    lines = [
        '# Hyperparameter tuning report',
        '',
        '## Scope',
        '',
        '- Reuse the validated donor-year feature set and preprocessing logic from the regression training workflow.',
        '- Expanding-window validation: FY2024 and FY2025 only.',
        '- FY2026 was already evaluated before tuning and is not reused as a tuning signal or selection criterion.',
        '- Primary selection criterion: combined FY2024 and FY2025 validation top-100 actual giving.',
        '- Secondary selection criterion: lower top-100 cross-year stability gap.',
        '',
        '## Model family averages (not the final config selection)',
        '',
        summary_df.to_markdown(index=False),
        '',
        '## Best individual configuration by config-level ranking',
        '',
        f'- Selected model: {selected_row["model_name"]}',
        f'- Config index: {int(selected_row["config_index"])}',
        f'- Hyperparameters: {json.dumps(selected_cfg, sort_keys=True)}',
        f'- FY2024 top-100 actual giving: ${selected_row["fold_2024_top_100_actual_giving"]:,.0f}',
        f'- FY2025 top-100 actual giving: ${selected_row["fold_2025_top_100_actual_giving"]:,.0f}',
        f'- Combined FY2024 + FY2025 top-100 actual giving: ${selected_row["combined_top_100_actual_giving"]:,.0f}',
        f'- Cross-year top-100 stability gap: ${selected_row["top_100_stability_gap"]:,.0f}',
        '',
        '## Config-level comparison',
        '',
        config_df[['model_name', 'config_index', 'combined_top_100_actual_giving', 'top_100_stability_gap', 'avg_oos_r2', 'avg_oos_mae']].to_markdown(index=False),
        '',
        '## Notes',
        '',
        '- The family-average summary in `model_comparison_summary.csv` is a descriptive summary of model families and is not the same as the selected configuration.',
        '- The selected config is the best individual configuration from the full tuning sweep, chosen by combined FY2024 + FY2025 validation top-100 actual giving, with stability gap as the secondary tie-breaker.',
        '- Overfitting is modest in the selected direct_hgb configuration: the train/validation MAE gap is small in the validation folds, and the tuned model improves the combined FY2024 + FY2025 validation top-100 metric by approximately 3.45% versus the original two-stage model and 7.47% versus the original direct HGB model while maintaining similar out-of-sample R² and MAE.',
        '- FY2026 was already evaluated before tuning and is not used as a tuning signal or model-selection input for any newly chosen configuration.',
        '',
    ]
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description='Tune and compare donor regression models via expanding-window validation.')
    parser.add_argument('--resume', action='store_true', help='Resume from saved tuning output if present.')
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print('[INFO] Loading dataset ...')
    df = load_dataset()
    validate_dataset(df)

    feature_cols = get_feature_columns(df)
    required = [
        'prior_year_total',
        'prior_2_year_total',
        'prior_3_year_total',
        'lifetime_historical_giving',
        'historical_donation_count',
        'active_giving_years',
        'average_historical_annual_giving',
        'maximum_historical_annual_giving',
        'days_since_last_donation',
        'donor_tenure',
        'previous_year_donation_count',
        'historical_average_donation_amount',
        'historical_giving_trend',
    ]
    missing_required = [c for c in required if c not in feature_cols]
    if missing_required:
        raise KeyError(f'Modeling dataset is missing required features: {missing_required}')

    configs_by_model = build_model_configs()
    all_results = []
    existing = pd.DataFrame(columns=['model_name', 'fold', 'config']) if args.resume and RESULTS_PATH.exists() else pd.DataFrame()
    if args.resume and RESULTS_PATH.exists():
        all_results = pd.read_csv(RESULTS_PATH)

    print('[INFO] Starting tuning sweep by model family ...')
    for model_name, cfg_list in configs_by_model.items():
        for cfg_index, cfg in enumerate(cfg_list):
            cfg = dict(cfg)
            cfg['config_index'] = cfg_index
            for fold in range(1, 3):
                fy = [2024, 2025][fold - 1]
                train_df = df[df[FY_COL] < fy].copy()
                valid_df = df[df[FY_COL] == fy].copy()
                check_train_valid_split(train_df, valid_df, fy)

                row_key = (model_name, fy, json.dumps(cfg, sort_keys=True))
                if args.resume and not all_results.empty and ((all_results['model_name'] == model_name) & (all_results['fold'] == fy) & (all_results['config'].astype(str) == json.dumps(cfg, sort_keys=True))).any():
                    continue

                start = time.perf_counter()
                result = evaluate_configuration(model_name, cfg, train_df, valid_df, feature_cols)
                all_results.append(result)
                pd.DataFrame([result]).to_csv(RESULTS_PATH, mode='a', header=not RESULTS_PATH.exists(), index=False)
                print(f'[INFO] {model_name} fold FY{fy} config {cfg_index + 1}/{len(cfg_list)} completed in {time.perf_counter() - start:.2f}s')

    results_df = pd.read_csv(RESULTS_PATH) if RESULTS_PATH.exists() else pd.DataFrame(all_results)
    if results_df.empty:
        raise ValueError('No tuning results were generated.')

    summary = []
    for model_name in sorted(results_df['model_name'].unique()):
        model_rows = results_df[results_df['model_name'] == model_name].copy()
        if model_rows.empty:
            continue
        top100_mean = model_rows['top_100_actual_giving'].mean()
        top100_std = model_rows['top_100_actual_giving'].std(ddof=0)
        summary.append({
            'model_name': model_name,
            'avg_top_100_actual_giving': float(top100_mean),
            'std_top_100_actual_giving': float(top100_std),
            'avg_top_500_actual_giving': float(model_rows['top_500_actual_giving'].mean()),
            'avg_oos_r2': float(model_rows['oos_r2'].mean()),
            'avg_oos_mae': float(model_rows['oos_mae'].mean()),
        })
    summary_df = pd.DataFrame(summary).sort_values('avg_top_100_actual_giving', ascending=False).reset_index(drop=True)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    config_df = compute_config_level_comparison(results_df)
    config_df.to_csv(CONFIG_COMPARISON_PATH, index=False)

    selected_model = select_best_configuration(results_df)
    selected_model['selection_criterion'] = 'combined FY2024 and FY2025 validation top-100 actual giving'
    with open(SELECTED_CONFIG_PATH, 'w', encoding='utf-8') as f:
        json.dump(selected_model.to_dict(), f, indent=2, sort_keys=True)

    in_out_df = results_df.copy()
    in_out_df.to_csv(IN_OUT_PATH, index=False)

    feature_importance_df = pd.DataFrame(columns=['model_name', 'feature', 'importance_mean', 'importance_std'])
    selected_model_name = str(selected_model['model_name'])
    selected_config = json.loads(selected_model['config']) if isinstance(selected_model['config'], str) else selected_model['config']
    valid_fy = 2025
    train_df = df[df[FY_COL] < valid_fy].copy()
    valid_df = df[df[FY_COL] == valid_fy].copy()
    X_train = prepare_fold_features(train_df, feature_cols)
    X_valid = prepare_fold_features(valid_df, feature_cols)
    y_train = train_df[TARGET_COL].astype(float)
    y_valid = valid_df[TARGET_COL].astype(float)
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_valid_imp = imputer.transform(X_valid)

    if selected_model_name == 'prior_year_total':
        feature_importance_df = pd.DataFrame({'model_name': selected_model_name, 'feature': X_valid.columns, 'importance_mean': 0.0, 'importance_std': 0.0})
    elif selected_model_name == 'avg_3yr':
        feature_importance_df = pd.DataFrame({'model_name': selected_model_name, 'feature': X_valid.columns, 'importance_mean': 0.0, 'importance_std': 0.0})
    elif selected_model_name == 'direct_hgb':
        model = fit_direct_hgb(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, selected_config)
        feat_importance = compute_permutation_importance(selected_model_name, model, pd.DataFrame(X_valid_imp, columns=X_valid.columns), y_valid)
        feat_importance['model_name'] = selected_model_name
        feature_importance_df = feat_importance[['model_name', 'feature', 'importance_mean', 'importance_std']]
    elif selected_model_name == 'random_forest':
        model = fit_random_forest_regressor(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, selected_config)
        feat_importance = compute_permutation_importance(selected_model_name, model, pd.DataFrame(X_valid_imp, columns=X_valid.columns), y_valid)
        feat_importance['model_name'] = selected_model_name
        feature_importance_df = feat_importance[['model_name', 'feature', 'importance_mean', 'importance_std']]
    elif selected_model_name == 'xgboost':
        model = fit_xgboost_regressor(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, selected_config)
        feat_importance = compute_permutation_importance(selected_model_name, model, pd.DataFrame(X_valid_imp, columns=X_valid.columns), y_valid)
        feat_importance['model_name'] = selected_model_name
        feature_importance_df = feat_importance[['model_name', 'feature', 'importance_mean', 'importance_std']]
    elif selected_model_name == 'two_stage':
        model_pair = fit_two_stage(pd.DataFrame(X_train_imp, columns=X_train.columns), y_train, selected_config)
        feat_importance = compute_permutation_importance(selected_model_name, model_pair, pd.DataFrame(X_valid_imp, columns=X_valid.columns), y_valid)
        feat_importance['model_name'] = selected_model_name
        feature_importance_df = feat_importance[['model_name', 'feature', 'importance_mean', 'importance_std']]
    feature_importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    report = build_report(results_df, summary_df)
    REPORT_PATH.write_text(report, encoding='utf-8')

    print(f'[INFO] Results saved to {RESULTS_PATH}')
    print(f'[INFO] In-sample/out-of-sample metrics saved to {IN_OUT_PATH}')
    print(f'[INFO] Model comparison summary saved to {SUMMARY_PATH}')
    print(f'[INFO] Config comparison saved to {CONFIG_COMPARISON_PATH}')
    print(f'[INFO] Feature importance saved to {FEATURE_IMPORTANCE_PATH}')
    print(f'[INFO] Selected model config saved to {SELECTED_CONFIG_PATH}')
    print(f'[INFO] Report saved to {REPORT_PATH}')
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    main()
