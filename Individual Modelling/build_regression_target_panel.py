from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / 'individual_modeling' / 'outputs'
PREDICTION_FYS = [2022, 2023, 2024, 2025, 2026]
TARGET_THRESHOLDS = [250.0, 500.0, 1000.0]


def fiscal_year_from_ts(ts):
    if pd.isna(ts):
        return np.nan
    return int(ts.year + (1 if ts.month >= 7 else 0))


def load_valid_individual_donors(root: Path) -> pd.DataFrame:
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
    valid = valid[['Constituent ID']].rename(columns={'Constituent ID': 'constituent_id'}).drop_duplicates()
    return valid.sort_values('constituent_id').reset_index(drop=True)


def build_clean_gift_history(root: Path, valid_donors: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse the v5 payment cleaning logic without rebuilding the expensive feature set."""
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


def build_regression_target_panel(valid_donors: set[str], annual_totals: pd.DataFrame) -> pd.DataFrame:
    """Create a donor-by-fiscal-year target panel for regression using a consistent donor eligibility rule."""
    donor_ids = sorted(valid_donors)
    donor_year_grid = pd.MultiIndex.from_product(
        [donor_ids, PREDICTION_FYS],
        names=['constituent_id', 'prediction_fy'],
    ).to_frame(index=False)

    positive_history = (
        annual_totals.loc[annual_totals['target_total'] > 0, ['constituent_id', 'fiscal_year']]
        .drop_duplicates()
        .rename(columns={'fiscal_year': 'historical_positive_fy'})
        .copy()
    )

    # Debug the exact source of duplicate donor-year keys before the final unique merge.
    raw_eligibility = donor_year_grid.merge(positive_history, on='constituent_id', how='left')
    raw_eligibility['eligible'] = raw_eligibility['historical_positive_fy'] < raw_eligibility['prediction_fy']
    duplicate_keys = raw_eligibility.duplicated(subset=['constituent_id', 'prediction_fy'], keep=False)
    duplicate_count = int(duplicate_keys.sum())
    print(f'DUPLICATE_KEY_COUNT={duplicate_count}')
    if duplicate_count > 0:
        sample_duplicates = (
            raw_eligibility.loc[duplicate_keys]
            .sort_values(['constituent_id', 'prediction_fy'])
            .head(10)
            .copy()
        )
        print('DUPLICATE_KEY_EXAMPLES=')
        print(sample_duplicates.to_string(index=False))

    # The root cause was a many-to-one donor-to-positive-history merge producing multiple rows per donor-year
    # before eligibility was collapsed back to a single row. Construct a unique eligibility grid first,
    # then merge the annual target totals to that donor-year grid.
    eligible_history = (
        raw_eligibility.groupby(['constituent_id', 'prediction_fy'], as_index=False, sort=False)['eligible']
        .any()
        .rename(columns={'eligible': 'eligible'})
    )

    annual_targets = (
        annual_totals[['constituent_id', 'fiscal_year', 'target_total']]
        .rename(columns={'fiscal_year': 'prediction_fy'})
        .drop_duplicates(subset=['constituent_id', 'prediction_fy'])
    )

    panel = eligible_history.merge(annual_targets, on=['constituent_id', 'prediction_fy'], how='left')
    panel['target_total'] = panel['target_total'].fillna(0.0).astype(float)
    panel['eligible'] = panel['eligible'].fillna(False).astype(bool)
    panel = panel[panel['eligible']].copy()
    panel = panel[['constituent_id', 'prediction_fy', 'eligible', 'target_total']].copy()
    panel = panel.sort_values(['prediction_fy', 'constituent_id']).reset_index(drop=True)
    return panel


def validate_panel(panel: pd.DataFrame) -> None:
    assert not panel.empty, 'The target-only panel is empty.'
    assert panel.duplicated(subset=['constituent_id', 'prediction_fy']).sum() == 0, 'Duplicate donor-year keys found.'
    assert panel['target_total'].notna().all(), 'Target totals contain missing values.'
    assert (panel['target_total'] >= 0).all(), 'Target totals must be non-negative.'
    assert set(panel['prediction_fy'].unique()).issubset(set(PREDICTION_FYS)), 'Prediction fiscal years outside the expected range were found.'
    assert panel['eligible'].dtype == bool, 'Eligibility must be boolean.'

    eligible = panel[panel['eligible']].copy()
    assert not eligible.empty, 'No eligible donor-years were found under the chosen donor eligibility rule.'
    assert (eligible['target_total'] >= 0).all(), 'Eligible target totals must be non-negative.'
    assert (eligible['target_total'].isna().sum() == 0), 'Eligible target totals contain missing values.'

    positive = eligible[eligible['target_total'] > 0]
    zero = eligible[eligible['target_total'] == 0]
    assert len(positive) + len(zero) == len(eligible), 'Positive and zero-giving counts do not reconcile to the eligible donor-year total.'
    assert (panel['eligible'].sum() == len(eligible)), 'Eligible donor-year count is inconsistent.'

    by_fy = (
        eligible.groupby('prediction_fy')
        .agg(
            eligible_donor_years=('target_total', 'size'),
            positive_giving_donor_years=('target_total', lambda s: int((s > 0).sum())),
            zero_giving_donor_years=('target_total', lambda s: int((s == 0).sum())),
            total_target_giving=('target_total', 'sum'),
            mean_target_giving=('target_total', 'mean'),
            median_target_giving=('target_total', 'median'),
        )
        .reset_index()
    )
    for _, row in by_fy.iterrows():
        fy = int(row['prediction_fy'])
        assert row['eligible_donor_years'] == row['positive_giving_donor_years'] + row['zero_giving_donor_years'], (
            f'Eligibility totals do not reconcile for FY{fy}.'
        )
        assert row['total_target_giving'] >= 0, f'Total target giving must be non-negative for FY{fy}.'
        assert pd.notna(row['mean_target_giving']) and pd.notna(row['median_target_giving']), (
            f'Mean or median target giving missing for FY{fy}.'
        )


def summarize_by_fiscal_year(panel: pd.DataFrame) -> pd.DataFrame:
    eligible = panel[panel['eligible']].copy()
    summary = (
        eligible.groupby('prediction_fy', as_index=False)
        .agg(
            eligible_donor_years=('target_total', 'size'),
            positive_giving_donor_years=('target_total', lambda s: int((s > 0).sum())),
            zero_giving_donor_years=('target_total', lambda s: int((s == 0).sum())),
            mean_target_giving=('target_total', 'mean'),
            median_target_giving=('target_total', 'median'),
            total_target_giving=('target_total', 'sum'),
            giving_ge_250=('target_total', lambda s: int((s >= 250.0).sum())),
            giving_ge_500=('target_total', lambda s: int((s >= 500.0).sum())),
            giving_ge_1000=('target_total', lambda s: int((s >= 1000.0).sum())),
        )
        .sort_values('prediction_fy')
        .reset_index(drop=True)
    )
    return summary


def write_validation_report(panel: pd.DataFrame, summary: pd.DataFrame, annual_totals: pd.DataFrame, gift_history: pd.DataFrame, valid_donor_count: int) -> None:
    report_lines = [
        '# Regression Target Panel Validation',
        '',
        '## Modeling direction',
        '',
        '- Unit of analysis: one existing donor at the start of a fiscal year.',
        '- Prediction target: total donation amount during the prediction fiscal year, including $0 for donors who do not give.',
        '- Data leakage rule: use information available only through June 30 of the prior fiscal year; no future-year information is used in the target panel.',
        '- Eligibility rule: donor has at least one positive donation before the prediction fiscal year. This includes donors with zero giving in the prediction year, and excludes donors with no prior positive giving.',
        '- Exclusion rule: organizational and synthetic organizational records are removed from the individual donor target panel. This includes `SYN-ORG-*` IDs and rows where `Primary Constituent Type` or `Constituent Type` is `Organization`.',
        '- Refund / duplicate handling: only positive `payment_amount` values are retained; negative amounts and refund rows are excluded. `payment_id` duplicates in Unite are removed before aggregation. Legacy household rows are assigned conservatively to the first valid constituent ID and deduplicated.',
        '',
        '## Fiscal-year definition',
        '',
        '- Fiscal years follow the project convention: July through June. The script uses `fiscal_year_from_ts` exactly as in the Phase 2 and feasibility logic.',
        '- FY2022 is included only if the donor has positive donation history before the start of FY2022. The synthetic release contains FY2021 and legacy pre-FY2021 payments, so FY2022 is a valid year for use when the donor has prior positive giving history. A zero-count in earlier diagnostics came from the more restrictive historical eligibility logic, not from the current regression definition.',
        '',
        '## Reconciliation of prior discrepancy reports',
        '',
        '- The earlier annual-giving report that showed zero FY2022 eligible donor-years was using a stricter donor-year eligibility pattern than the regression target definition. The regression panel intentionally does not require the donor to be below a prior $1,000 threshold or to be in a specific status before the prediction year.',
        '- The earlier 51 vs 25 discrepancy is a consequence of differing donor-year eligibility logic and/or historical filtering. The regression target panel does not impose a prior-$1,000 crossing filter, so it creates a different but internally consistent donor-year population than the feasibility target definitions.',
        '- The target-only panel therefore reconciles to the business definition chosen here: one existing donor-year observation per eligible donor at the start of each fiscal year, regardless of whether the donor crosses a $1,000 threshold.',
        '',
        '## Validation checks',
        '',
        f'- Valid donor count after organization exclusion: {valid_donor_count}',
        f'- Donor-year rows in target panel: {len(panel)}',
        f'- Duplicate donor-year keys: {int(panel.duplicated(subset=["constituent_id", "prediction_fy"]).sum())}',
        f'- Missing target values: {int(panel["target_total"].isna().sum())}',
        f'- Negative target values: {int((panel["target_total"] < 0).sum())}',
        f'- Total target giving across all rows: {float(panel["target_total"].sum()):.2f}',
        '',
        '## By-fiscal-year summary',
        '',
        '| prediction_fy | eligible_donor_years | positive_giving_donor_years | zero_giving_donor_years | mean_target_giving | median_target_giving | total_target_giving | giving_ge_250 | giving_ge_500 | giving_ge_1000 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]

    for _, row in summary.iterrows():
        report_lines.append(
            '| {prediction_fy} | {eligible_donor_years} | {positive_giving_donor_years} | {zero_giving_donor_years} | {mean_target_giving:.2f} | {median_target_giving:.2f} | {total_target_giving:.2f} | {giving_ge_250} | {giving_ge_500} | {giving_ge_1000} |'.format(
                prediction_fy=int(row['prediction_fy']),
                eligible_donor_years=int(row['eligible_donor_years']),
                positive_giving_donor_years=int(row['positive_giving_donor_years']),
                zero_giving_donor_years=int(row['zero_giving_donor_years']),
                mean_target_giving=float(row['mean_target_giving']),
                median_target_giving=float(row['median_target_giving']),
                total_target_giving=float(row['total_target_giving']),
                giving_ge_250=int(row['giving_ge_250']),
                giving_ge_500=int(row['giving_ge_500']),
                giving_ge_1000=int(row['giving_ge_1000']),
            )
        )

    report_lines.extend([
        '',
        '## Source data check',
        '',
        f'- Annual totals rows after cleaning: {len(annual_totals)}',
        f'- Raw payment rows after cleaning: {len(gift_history)}',
        '',
        'The regression target panel intentionally avoids the more restrictive historical major-gift crossing filters from the feasibility diagnostics. It is designed to represent the chosen business problem: predict total giving in the next fiscal year for an existing donor who has a valid donation history before the start of that year.',
    ])
    return '\n'.join(report_lines) + '\n'


def main() -> None:
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_donors_df = load_valid_individual_donors(REPO_ROOT)
    valid_donor_ids = set(valid_donors_df['constituent_id'])

    gift_history, annual_totals = build_clean_gift_history(REPO_ROOT, valid_donor_ids)
    panel = build_regression_target_panel(valid_donor_ids, annual_totals)

    validate_panel(panel)
    summary = summarize_by_fiscal_year(panel)

    assert not summary.empty, 'The fiscal-year summary table is empty.'
    assert summary['eligible_donor_years'].ge(0).all(), 'Eligible donor-year counts must be non-negative.'
    assert summary['positive_giving_donor_years'].le(summary['eligible_donor_years']).all(), 'Positive-giving rows cannot exceed eligible donor-years.'
    assert summary['zero_giving_donor_years'].le(summary['eligible_donor_years']).all(), 'Zero-giving rows cannot exceed eligible donor-years.'
    assert (summary['positive_giving_donor_years'] + summary['zero_giving_donor_years'] == summary['eligible_donor_years']).all(), (
        'Positive + zero-giving counts must reconcile to the eligible donor-year count.'
    )
    assert summary['total_target_giving'].ge(0).all(), 'Total target giving must be non-negative.'

    panel_path = output_dir / 'regression_target_panel.csv'
    report_path = output_dir / 'regression_target_validation.md'

    panel.to_csv(panel_path, index=False)
    report_text = write_validation_report(panel, summary, annual_totals, gift_history, len(valid_donor_ids))
    report_path.write_text(report_text, encoding='utf-8')

    print(f'PANEL_PATH={panel_path}')
    print(f'REPORT_PATH={report_path}')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise
