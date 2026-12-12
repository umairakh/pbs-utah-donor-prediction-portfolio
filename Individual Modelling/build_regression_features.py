from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / 'individual_modeling' / 'outputs'
TARGET_PANEL_PATH = OUTPUT_DIR / 'regression_target_panel.csv'
DATASET_PATH = OUTPUT_DIR / 'regression_modeling_dataset.csv'
REPORT_PATH = OUTPUT_DIR / 'regression_feature_quality_report.md'
PREDICTION_FYS = [2022, 2023, 2024, 2025, 2026]


def fiscal_year_from_ts(ts):
    if pd.isna(ts):
        return np.nan
    return int(ts.year + (1 if ts.month >= 7 else 0))


def load_valid_individual_donors(root: Path) -> set[str]:
    constituents = pd.read_csv(root / 'tables' / 'constituents_w_memberships.csv', low_memory=False)
    constituents = constituents.copy()
    constituents['Constituent ID'] = constituents['Constituent ID'].astype(str)
    constituents['Primary Constituent Type'] = constituents['Primary Constituent Type'].fillna('').astype(str).str.strip()
    constituents['Constituent Type'] = constituents['Constituent Type'].fillna('').astype(str).str.strip()

    org_mask = (
        constituents['Constituent ID'].str.startswith('SYN-ORG', na=False)
        | constituents['Primary Constituent Type'].str.lower().eq('organization')
        | constituents['Constituent Type'].str.lower().str.contains('organization', na=False)
    )
    valid = constituents[~org_mask].copy()
    valid_ids = valid['Constituent ID'].astype(str).drop_duplicates().tolist()
    return set(valid_ids)


def build_clean_gift_history(root: Path, valid_donors: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse the same gift cleaning and annual aggregation logic used for the corrected target panel."""
    unite = pd.read_csv(root / 'tables' / 'unite_payments.csv', low_memory=False)
    unite['donor_id'] = unite['donor_id'].astype(str)
    unite['payment_amount'] = pd.to_numeric(unite['payment_amount'], errors='coerce')
    unite['credit_date'] = pd.to_datetime(unite['credit_date'], errors='coerce')
    unite = unite[unite['payment_amount'] > 0].copy()
    unite = unite[unite['credit_date'].notna()].copy()
    unite = unite[~unite['donor_id'].str.contains('SYN-ORPHAN', na=False)].copy()
    unite = unite[~unite['marketing_code'].astype(str).str.contains('SYN-ORPHAN', na=False)].copy()
    unite = unite[unite['donor_id'].isin(valid_donors)].copy()
    unite = unite.drop_duplicates(subset=['payment_id'], keep='first').copy()
    unite = unite[['donor_id', 'credit_date', 'payment_amount']].rename(columns={'donor_id': 'constituent_id', 'credit_date': 'gift_date'})

    legacy = pd.read_csv(root / 'tables' / 'team_approach_legacy_payments.csv', low_memory=False)
    legacy_cols = [f'constituent_id_{i}' for i in range(1, 8)]
    legacy['matched_constituent_id'] = legacy[legacy_cols].bfill(axis=1).iloc[:, 0]
    legacy['payment_amount'] = pd.to_numeric(legacy['payment_amount'], errors='coerce')
    legacy['gift_date'] = pd.to_datetime(legacy['gift_date'], errors='coerce')
    legacy = legacy[legacy['payment_amount'] > 0].copy()
    legacy = legacy[legacy['gift_date'].notna()].copy()
    legacy = legacy[legacy['matched_constituent_id'].notna()].copy()
    legacy = legacy[legacy['matched_constituent_id'].astype(str).isin(valid_donors)].copy()
    legacy = legacy[['matched_constituent_id', 'gift_date', 'payment_amount']].rename(columns={'matched_constituent_id': 'constituent_id'})
    legacy = legacy.drop_duplicates().copy()

    gift_history = pd.concat([
        unite[['constituent_id', 'gift_date', 'payment_amount']],
        legacy[['constituent_id', 'gift_date', 'payment_amount']],
    ], ignore_index=True)
    # Add individual donor-attributed soft credits.
    # These are attribution records, not additional PBS revenue.
    soft = pd.read_csv(root / 'tables' / 'soft_credits.csv', low_memory=False)
    soft = soft.drop_duplicates().copy()

    soft['constituent_id'] = soft['Soft Credit Constituent ID'].astype(str)
    soft['gift_date'] = pd.to_datetime(soft['Credit Date'], errors='coerce')
    soft['payment_amount'] = pd.to_numeric(soft['Credit Amount'], errors='coerce')

    soft = soft[
        soft['constituent_id'].isin(valid_donors)
        & soft['gift_date'].notna()
        & (soft['payment_amount'] > 0)
        & soft['Credit Type'].astype(str).str.strip().str.lower().eq('soft')
        & soft['Credit Gift Type'].astype(str).str.strip().str.lower().eq('payment')
    ].copy()

    print(
        f"SOFT_CREDIT_ROWS={len(soft)} "
        f"SOFT_CREDIT_TOTAL={soft['payment_amount'].sum():.2f}",
        flush=True
    )

    gift_history = pd.concat(
        [
            gift_history,
            soft[['constituent_id', 'gift_date', 'payment_amount']]
        ],
        ignore_index=True
    )

    gift_history['gift_date'] = pd.to_datetime(gift_history['gift_date'], errors='coerce')
    gift_history = gift_history[gift_history['gift_date'].notna()].copy()
    gift_history['fiscal_year'] = gift_history['gift_date'].map(fiscal_year_from_ts)
    gift_history = gift_history[~gift_history['fiscal_year'].isna()].copy()
    gift_history['constituent_id'] = gift_history['constituent_id'].astype(str)
    gift_history['payment_amount'] = pd.to_numeric(gift_history['payment_amount'], errors='coerce')

    annual_totals = (
        gift_history.groupby(['constituent_id', 'fiscal_year'], as_index=False)
        .agg(
            target_total=('payment_amount', 'sum'),
            gift_count=('payment_amount', 'size'),
            avg_gift=('payment_amount', 'mean'),
            max_gift=('payment_amount', 'max'),
            first_gift_date=('gift_date', 'min'),
            last_gift_date=('gift_date', 'max'),
        )
        .sort_values(['constituent_id', 'fiscal_year'])
        .reset_index(drop=True)
    )
    annual_totals['constituent_id'] = annual_totals['constituent_id'].astype(str)
    annual_totals['fiscal_year'] = annual_totals['fiscal_year'].astype(int)
    return gift_history, annual_totals


def build_feature_panel(target_panel: pd.DataFrame, annual_totals: pd.DataFrame) -> pd.DataFrame:
    panel = target_panel.copy()
    panel['constituent_id'] = panel['constituent_id'].astype(str)
    panel['prediction_fy'] = panel['prediction_fy'].astype(int)
    panel = panel.sort_values(['prediction_fy', 'constituent_id']).reset_index(drop=True)

    require_columns(panel, ['constituent_id', 'prediction_fy', 'target_total'], 'panel')

    annual_lookup = annual_totals[['constituent_id', 'fiscal_year', 'target_total', 'gift_count', 'first_gift_date', 'last_gift_date']].copy()
    annual_lookup = annual_lookup.rename(columns={'fiscal_year': 'prediction_fy'})
    annual_lookup['constituent_id'] = annual_lookup['constituent_id'].astype(str)
    annual_lookup['prediction_fy'] = annual_lookup['prediction_fy'].astype(int)
    annual_lookup = annual_lookup.sort_values(['constituent_id', 'prediction_fy']).reset_index(drop=True)
    require_columns(annual_lookup, ['constituent_id', 'prediction_fy', 'target_total', 'gift_count'], 'annual_lookup')
    assert not annual_lookup.duplicated(subset=['constituent_id', 'prediction_fy']).any(), 'annual_lookup contains duplicate donor-year keys.'

    # Create explicit prior-year total and count lookups before merging. This preserves the original donor-year key.
    for offset in [1, 2, 3]:
        offset_lookup = annual_lookup[['constituent_id', 'prediction_fy', 'target_total', 'gift_count']].rename(
            columns={
                'prediction_fy': 'offset_fy',
                'target_total': f'prior_{offset}_year_total_raw',
                'gift_count': f'prior_{offset}_year_gift_count_raw',
            }
        )
        require_columns(offset_lookup, ['constituent_id', 'offset_fy', f'prior_{offset}_year_total_raw', f'prior_{offset}_year_gift_count_raw'], f'offset_lookup_{offset}')

        panel = panel.assign(offset_fy=panel['prediction_fy'] - offset)
        panel = panel.merge(
            offset_lookup,
            on=['constituent_id', 'offset_fy'],
            how='left',
            validate='one_to_one',
        )
        panel = panel.drop(columns=['offset_fy'])

    panel['prior_year_total'] = panel['prior_1_year_total_raw'].fillna(0.0)
    panel['prior_year_gift_count'] = panel['prior_1_year_gift_count_raw'].fillna(0.0)
    panel['previous_year_donation_count'] = panel['prior_year_gift_count']

    panel['prior_2_year_total'] = (
        panel['prior_1_year_total_raw'].fillna(0.0) + panel['prior_2_year_total_raw'].fillna(0.0)
    )
    panel['prior_2_year_gift_count'] = (
        panel['prior_1_year_gift_count_raw'].fillna(0.0) + panel['prior_2_year_gift_count_raw'].fillna(0.0)
    )

    panel['prior_3_year_total'] = (
        panel['prior_1_year_total_raw'].fillna(0.0)
        + panel['prior_2_year_total_raw'].fillna(0.0)
        + panel['prior_3_year_total_raw'].fillna(0.0)
    )
    panel['prior_3_year_gift_count'] = (
        panel['prior_1_year_gift_count_raw'].fillna(0.0)
        + panel['prior_2_year_gift_count_raw'].fillna(0.0)
        + panel['prior_3_year_gift_count_raw'].fillna(0.0)
    )

    temp_cols = [
        'prior_1_year_total_raw',
        'prior_1_year_gift_count_raw',
        'prior_2_year_total_raw',
        'prior_2_year_gift_count_raw',
        'prior_3_year_total_raw',
        'prior_3_year_gift_count_raw',
    ]
    panel = panel.drop(columns=[c for c in temp_cols if c in panel.columns], errors='ignore')

    # Historical donor features: all values are computed using annual totals strictly before the prediction fiscal year.
    annual_totals_hist = annual_totals[['constituent_id', 'fiscal_year', 'target_total', 'gift_count', 'first_gift_date', 'last_gift_date', 'max_gift']].copy()
    annual_totals_hist['constituent_id'] = annual_totals_hist['constituent_id'].astype(str)
    annual_totals_hist['fiscal_year'] = annual_totals_hist['fiscal_year'].astype(int)
    annual_totals_hist['prediction_fy'] = annual_totals_hist['fiscal_year'] + 1
    annual_totals_hist = annual_totals_hist.sort_values(['constituent_id', 'fiscal_year']).reset_index(drop=True)

    g = annual_totals_hist.groupby('constituent_id', sort=False)
    annual_totals_hist['lifetime_historical_giving'] = g['target_total'].cumsum()
    annual_totals_hist['historical_donation_count'] = g['gift_count'].cumsum()
    annual_totals_hist['active_giving_years'] = g['target_total'].transform(lambda s: (s > 0).cumsum())
    annual_totals_hist['maximum_historical_annual_giving'] = g['target_total'].cummax()
    annual_totals_hist['average_historical_annual_giving'] = (
        annual_totals_hist['lifetime_historical_giving'] / annual_totals_hist['active_giving_years'].replace(0, np.nan)
    )
    annual_totals_hist['historical_average_donation_amount'] = (
        annual_totals_hist['lifetime_historical_giving'] / annual_totals_hist['historical_donation_count'].replace(0, np.nan)
    )
    annual_totals_hist['first_historical_fy'] = g['fiscal_year'].transform('min')
    annual_totals_hist['historical_last_gift_date'] = g['last_gift_date'].cummax()
    annual_totals_hist['donor_tenure'] = annual_totals_hist['prediction_fy'] - annual_totals_hist['first_historical_fy']

    history_cols = [
        'constituent_id',
        'prediction_fy',
        'lifetime_historical_giving',
        'historical_donation_count',
        'active_giving_years',
        'maximum_historical_annual_giving',
        'average_historical_annual_giving',
        'historical_average_donation_amount',
        'historical_last_gift_date',
        'donor_tenure',
    ]
    history_for_join = annual_totals_hist[history_cols].sort_values(['prediction_fy', 'constituent_id']).copy()
    require_columns(history_for_join, ['constituent_id', 'prediction_fy'], 'history_for_join')
    require_columns(panel, ['constituent_id', 'prediction_fy'], 'panel before merge_asof')

    panel = pd.merge_asof(
        panel.sort_values(['prediction_fy', 'constituent_id']),
        history_for_join,
        on='prediction_fy',
        by='constituent_id',
        direction='backward',
        allow_exact_matches=True,
    )

    # Keep the exact prior-year window semantics requested: prior_2 and prior_3 are sums over the preceding 2 and 3 fiscal years.
    # Compare the last completed fiscal year with the year before it.
    previous_year = panel['prior_year_total']
    year_before = panel['prior_2_year_total'] - previous_year

    panel['historical_giving_trend'] = np.where(
        year_before > 0,
        (previous_year - year_before) / year_before,
        0.0,
    )
    panel['days_since_last_donation'] = (
        pd.to_datetime((panel['prediction_fy'] - 1).astype(str) + '-06-30') - pd.to_datetime(panel['historical_last_gift_date'])
    ).dt.days
    panel['days_since_last_donation'] = panel['days_since_last_donation'].fillna(np.nan)

    # Backward-compatible aliases so validation and reporting remain stable while the feature names remain explicit.
    panel['lifetime_historical_giving'] = panel['lifetime_historical_giving'].fillna(0.0)
    panel['historical_donation_count'] = panel['historical_donation_count'].fillna(0.0)
    panel['active_giving_years'] = panel['active_giving_years'].fillna(0.0)
    panel['maximum_historical_annual_giving'] = panel['maximum_historical_annual_giving'].fillna(0.0)
    panel['average_historical_annual_giving'] = panel['average_historical_annual_giving'].fillna(0.0)
    panel['historical_average_donation_amount'] = panel['historical_average_donation_amount'].fillna(0.0)
    panel['historical_last_gift_date'] = pd.to_datetime(panel['historical_last_gift_date'], errors='coerce')
    panel['donor_tenure'] = panel['donor_tenure'].fillna(0.0)

    panel['historical_lifetime_total'] = panel['lifetime_historical_giving']
    panel['historical_active_years'] = panel['active_giving_years']
    panel['historical_max_annual_giving'] = panel['maximum_historical_annual_giving']
    panel['historical_avg_annual_giving'] = panel['average_historical_annual_giving']
    panel['historical_avg_donation_amount'] = panel['historical_average_donation_amount']
    panel['donor_tenure_years'] = panel['donor_tenure']

    panel['prior_year_total'] = panel['prior_year_total'].fillna(0.0)
    panel['prior_2_year_total'] = panel['prior_2_year_total'].fillna(0.0)
    panel['prior_3_year_total'] = panel['prior_3_year_total'].fillna(0.0)
    panel['prior_year_gift_count'] = panel['prior_year_gift_count'].fillna(0.0)
    panel['prior_2_year_gift_count'] = panel['prior_2_year_gift_count'].fillna(0.0)
    panel['prior_3_year_gift_count'] = panel['prior_3_year_gift_count'].fillna(0.0)
    panel['previous_year_donation_count'] = panel['previous_year_donation_count'].fillna(0.0)

    require_columns(panel, ['constituent_id', 'prediction_fy', 'target_total'], 'final panel')
    assert not panel.duplicated(subset=['constituent_id', 'prediction_fy']).any(), 'Feature panel contains duplicate donor-year rows.'
    assert panel['prediction_fy'].notna().all(), 'Feature panel has missing prediction fiscal years.'

    panel = panel.sort_values(['prediction_fy', 'constituent_id']).reset_index(drop=True)
    return panel


def require_columns(df: pd.DataFrame, required_cols: list[str], label: str) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f'{label} is missing required columns: {missing}')


def validate_dataset(dataset: pd.DataFrame) -> None:

    assert not dataset.duplicated(subset=['constituent_id', 'prediction_fy']).any(), 'Duplicate donor-year keys remain.'
    assert dataset['target_total'].notna().all(), 'Target values contain missing values.'
    assert dataset['prediction_fy'].isin(PREDICTION_FYS).all(), 'Prediction fiscal years outside the expected range were found.'
    assert dataset['constituent_id'].notna().all(), 'Constituent IDs contain missing values.'

    cutoff_dates = pd.to_datetime(dataset['prediction_fy'].astype(str) + '-07-01')
    assert (dataset['historical_last_gift_date'] < cutoff_dates).all(), 'Historical donation dates are not strictly before the prediction fiscal year.'
    assert (dataset['historical_lifetime_total'] >= 0).all(), 'Lifetime historical giving must be non-negative.'
    assert (dataset['days_since_last_donation'] >= 0).all(), 'Days since last donation must be non-negative.'

    by_fy = dataset.groupby('prediction_fy')['target_total'].agg(['size', 'sum'])
    assert by_fy['size'].gt(0).all(), 'Some prediction fiscal years have no donor-year rows.'

    for fy in PREDICTION_FYS:
        sub = dataset[dataset['prediction_fy'] == fy]
        assert sub.shape[0] > 0, f'No donor-year rows found for FY{fy}.'


def write_quality_report(dataset: pd.DataFrame, valid_donor_count: int, annual_totals: pd.DataFrame, gift_history: pd.DataFrame) -> str:
    missing_summary = dataset.isna().sum().to_frame(name='missing_count').reset_index().rename(columns={'index': 'feature'})
    fy_counts = dataset.groupby('prediction_fy', as_index=False).size().rename(columns={'size': 'donor_year_rows'})

    lines = [
        '# Regression Feature Quality Report',
        '',
        '## Objective',
        '',
        '- Build a one-row-per-donor-per-prediction-fiscal-year feature set for predicting next-fiscal-year donation amount for existing individual donors.',
        '- Features are generated from information available before the prediction fiscal year and never from prediction-year or later donations.',
        '- FY2026 remains reserved as the final untouched holdout and is included in the panel but not used to train the model.',
        '',
        '## Data sources and exclusions',
        '',
        '- Valid donor IDs come from `tables/constituents_w_memberships.csv` and exclude organizational records, including `SYN-ORG-*` IDs and rows whose `Primary Constituent Type` or `Constituent Type` lists `Organization`.',
        '- Payment cleaning reuses the verified rules from the Phase 2 and target-panel scripts: positive payment amounts only, valid dates, no orphan synthetic IDs, no `SYN-ORPHAN` marketing codes, duplicate `payment_id` rows removed, and a conservative first-valid-ID legacy attribution rule.',
        '- Zero-giving donor-years are retained so the model can learn both probability of giving and expected donation amount.',
        '',
        '## Validation summary',
        '',
        f'- Final row count: {len(dataset)}',
        f'- Duplicate donor-year keys: {int(dataset.duplicated(subset=["constituent_id", "prediction_fy"]).sum())}',
        f'- Missing target values: {int(dataset["target_total"].isna().sum())}',
        f'- Valid donor count after exclusions: {valid_donor_count}',
        f'- Annual totals rows after cleaning: {len(annual_totals)}',
        f'- Gift rows after cleaning: {len(gift_history)}',
        '',
        '## Fiscal-year row counts',
        '',
        '| prediction_fy | donor_year_rows |',
        '|---:|---:|',
    ]
    for _, row in fy_counts.iterrows():
        lines.append(f"| {int(row['prediction_fy'])} | {int(row['donor_year_rows'])} |")

    lines.extend([
        '',
        '## Missing-value summary',
        '',
        '| feature | missing_count |',
        '|---|---:|',
    ])
    for _, row in missing_summary.iterrows():
        lines.append(f"| {row['feature']} | {int(row['missing_count'])} |")

    lines.extend([
        '',
        '## Feature list',
        '',
    ])
    features = [col for col in dataset.columns if col not in {'constituent_id', 'prediction_fy', 'eligible', 'target_total'}]
    for feature in features:
        lines.append(f'- {feature}')

    lines.extend([
        '',
        '## Leakage check',
        '',
        '- All historical feature values are built from annual totals and gift dates observed before the prediction fiscal year.',
        '- No donation rows from the prediction fiscal year or later are used in the feature lookup.',
        '- Historical donation dates are checked to ensure they precede the start of the prediction fiscal year.',
        '',
        '## Assumptions',
        '',
        '- When a donor has no prior donation history in a given lookback window, the feature is filled to 0.0 or NaN according to the metric, and zero-fill is used for totals/counts while date-based features retain the historical timestamp when available.',
        '- The reporting file is intended for feature-quality validation and does not replace the source documentation or train a model.',
    ])

    return '\n'.join(lines) + '\n'


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    valid_donor_ids = load_valid_individual_donors(REPO_ROOT)
    gift_history, annual_totals = build_clean_gift_history(REPO_ROOT, valid_donor_ids)

    target_panel = pd.read_csv(TARGET_PANEL_PATH, low_memory=False)
    target_panel['constituent_id'] = target_panel['constituent_id'].astype(str)
    target_panel['prediction_fy'] = target_panel['prediction_fy'].astype(int)
    target_panel['target_total'] = pd.to_numeric(target_panel['target_total'], errors='coerce')


    assert not target_panel.duplicated(subset=['constituent_id', 'prediction_fy']).any(), 'Target panel contains duplicate donor-year keys.'
    assert target_panel['target_total'].notna().all(), 'Target panel contains missing target values.'

    dataset = build_feature_panel(target_panel, annual_totals)
    validate_dataset(dataset)

    report_text = write_quality_report(dataset, valid_donor_count=len(valid_donor_ids), annual_totals=annual_totals, gift_history=gift_history)
    REPORT_PATH.write_text(report_text, encoding='utf-8')
    dataset.to_csv(DATASET_PATH, index=False)

    print(f'DATASET_SHAPE={dataset.shape}')
    print(dataset.isna().sum().to_string())
    print('\nFEATURE_NAMES=')
    print(', '.join(col for col in dataset.columns if col not in {'constituent_id', 'prediction_fy', 'eligible', 'target_total'}))
    print('\nFY_ROW_COUNTS=')
    print(dataset.groupby('prediction_fy').size().to_string())
    print(f'\nDATASET_PATH={DATASET_PATH}')
    print(f'REPORT_PATH={REPORT_PATH}')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise
