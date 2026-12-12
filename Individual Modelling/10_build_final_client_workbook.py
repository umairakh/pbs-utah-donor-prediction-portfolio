
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.formatting.rule import ColorScaleRule


# ============================================================
# PBS UTAH — FINAL FY2027 DONOR PRIORITIZATION WORKBOOK
#
# Combines:
# 1. Existing FY2027 predictive donor rankings
# 2. FY2027 RFM segmentation
# 3. FY2026 historical model validation
# 4. Fundraising recommendations
#
# Outputs:
# - Excel workbook with six worksheets
# - Full FY2027 donor rankings CSV
#
# Does not retrain any model.
# Does not use experimental major-donor probabilities.
# ============================================================


# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_OUTPUTS = BASE_DIR.parent / "outputs"
RFM_OUTPUTS = BASE_DIR / "outputs"

RFM_OUTPUTS.mkdir(parents=True, exist_ok=True)

PREDICTIONS_PATH = (
    MODEL_OUTPUTS / "fy2027_donor_predictions.csv"
)

SEGMENTS_PATH = (
    RFM_OUTPUTS / "fy2027_donor_segments.csv"
)

WORKBOOK_PATH = (
    RFM_OUTPUTS
    / "PBS_Utah_FY2027_Final_Donor_Prioritization.xlsx"
)

FULL_CSV_PATH = (
    RFM_OUTPUTS
    / "PBS_Utah_FY2027_Final_Full_Rankings.csv"
)

TOP_N = 500
PREDICTION_FY = 2027


# ============================================================
# 2. FORMATTING
# ============================================================

NAVY = "17324D"
BLUE = "28618A"
WHITE = "FFFFFF"
GREEN = "237A61"
GRAY = "657584"

MONEY_FORMAT = '$#,##0.00;[Red]($#,##0.00)'
INT_FORMAT = '#,##0'
PCT_FORMAT = '0.0%'


def normalize_id(series):
    return series.astype("string").str.strip()


def get_activity(days):
    if pd.isna(days):
        return "Unknown"

    if days <= 365:
        return "Active"

    if days <= 730:
        return "Recent"

    if days <= 1825:
        return "Lapsed"

    return "Long-Lapsed"


def recommend_action(segment, prior_year):

    if segment == "Champions":
        if prior_year < 1200:
            return "Personalized upgrade conversation"
        return "Major-donor stewardship"

    if segment == "High-Value At Risk":
        return "Personal re-engagement"

    if segment == "Loyal Supporters":
        return "Cultivate a larger annual gift"

    if segment == "Recent Supporters":
        return "Build recurring engagement"

    if segment == "Lapsed Supporters":
        return "Targeted reactivation"

    if segment == "Long-Lapsed Donors":
        return "Low-cost reactivation campaign"

    return "Review donor history"


def giving_context(prior_year):

    if prior_year >= 15000:
        return "Prior-year $15,000+"

    if prior_year >= 5000:
        return "Prior-year $5,000+"

    if prior_year >= 2000:
        return "Prior-year $2,000+"

    if prior_year >= 1200:
        return "Prior-year $1,200+"

    if prior_year > 0:
        return "Prior-year below $1,200"

    return "No prior-year giving"


def style_header(ws, row=1):

    for cell in ws[row]:

        cell.fill = PatternFill(
            "solid",
            fgColor=NAVY
        )

        cell.font = Font(
            color=WHITE,
            bold=True,
            size=10
        )

        cell.alignment = Alignment(
            vertical="center",
            wrap_text=True
        )

    ws.row_dimensions[row].height = 34


def add_title(ws, heading, subtitle, end_col=8):

    ws.merge_cells(
        start_row=1,
        start_column=1,
        end_row=1,
        end_column=end_col
    )

    cell = ws.cell(1, 1, heading)

    cell.font = Font(
        size=20,
        bold=True,
        color=WHITE
    )

    cell.fill = PatternFill(
        "solid",
        fgColor=NAVY
    )

    ws.row_dimensions[1].height = 45

    ws.merge_cells(
        start_row=2,
        start_column=1,
        end_row=2,
        end_column=end_col
    )

    cell = ws.cell(2, 1, subtitle)

    cell.font = Font(
        size=10,
        italic=True,
        color=GRAY
    )

    ws.row_dimensions[2].height = 27


def add_section(ws, row, heading, end_col=8):

    ws.merge_cells(
        start_row=row,
        start_column=1,
        end_row=row,
        end_column=end_col
    )

    cell = ws.cell(row, 1, heading)

    cell.font = Font(
        bold=True,
        color=WHITE,
        size=12
    )

    cell.fill = PatternFill(
        "solid",
        fgColor=BLUE
    )

    ws.row_dimensions[row].height = 27


def add_excel_table(ws, table_name, header_row, last_row, last_col):

    if last_row <= header_row:
        return

    ref = (
        f"A{header_row}:"
        f"{get_column_letter(last_col)}{last_row}"
    )

    table = Table(
        displayName=table_name,
        ref=ref
    )

    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False
    )

    ws.add_table(table)


def write_rows(ws, records):

    for record in records:

        cleaned = []

        for value in record:

            if pd.isna(value):
                cleaned.append(None)

            elif isinstance(value, np.integer):
                cleaned.append(int(value))

            elif isinstance(value, np.floating):
                cleaned.append(float(value))

            else:
                cleaned.append(value)

        ws.append(cleaned)


# ============================================================
# 3. LOAD SOURCE DATA
# ============================================================

print("\n" + "=" * 70)
print("PBS UTAH — BUILD FINAL CLIENT WORKBOOK")
print("=" * 70)

for path in [PREDICTIONS_PATH, SEGMENTS_PATH]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

pred = pd.read_csv(
    PREDICTIONS_PATH,
    dtype={"constituent_id": "string"},
    low_memory=False
)

segments = pd.read_csv(
    SEGMENTS_PATH,
    dtype={"constituent_id": "string"},
    low_memory=False
)

print(f"Prediction records loaded: {len(pred):,}")
print(f"RFM records loaded: {len(segments):,}")


# ============================================================
# 4. STANDARDIZE YOUR ACTUAL RFM COLUMN NAMES
# ============================================================

# Your RFM CSV contains:
#
# constituent_id
# prediction_fy
# recency_days
# frequency
# monetary
# R_score
# F_score
# M_score
# RFM_total
# RFM_code
# activity_group
# donor_segment
#
# Rename these to the standardized workbook names.

segments = segments.rename(columns={

    "donor_segment":
        "segment",

    "recency_days":
        "days_since_last_donation",

    "frequency":
        "historical_donation_count",

    "monetary":
        "lifetime_historical_giving",

    "R_score":
        "r_score",

    "F_score":
        "f_score",

    "M_score":
        "m_score",

    "RFM_total":
        "rfm_score",

    "RFM_code":
        "rfm_code",

    "activity_group":
        "rfm_activity_group"

})


# ============================================================
# 5. VALIDATE REQUIRED COLUMNS
# ============================================================

required_pred = [
    "constituent_id",
    "prediction_fy",
    "giving_probability",
    "predicted_amount_if_giving",
    "predicted_expected_giving",
    "prior_year_giving"
]

required_seg = [
    "constituent_id",
    "prediction_fy",
    "segment",
    "days_since_last_donation",
    "historical_donation_count",
    "lifetime_historical_giving"
]

missing_pred = [
    col for col in required_pred
    if col not in pred.columns
]

missing_seg = [
    col for col in required_seg
    if col not in segments.columns
]

if missing_pred:
    raise ValueError(
        f"Prediction columns missing: {missing_pred}"
    )

if missing_seg:
    raise ValueError(
        f"RFM columns missing: {missing_seg}"
    )


# ============================================================
# 6. VALIDATE DONOR IDS AND FISCAL YEARS
# ============================================================

pred["constituent_id"] = normalize_id(
    pred["constituent_id"]
)

segments["constituent_id"] = normalize_id(
    segments["constituent_id"]
)

for name, frame in [
    ("Predictions", pred),
    ("RFM", segments)
]:

    if frame["constituent_id"].isna().any():
        raise ValueError(
            f"{name} contains missing donor IDs."
        )

    if (
        frame["constituent_id"].str.len() == 0
    ).any():
        raise ValueError(
            f"{name} contains blank donor IDs."
        )

    if frame["constituent_id"].duplicated().any():
        raise ValueError(
            f"{name} contains duplicate donor IDs."
        )

    years = pd.to_numeric(
        frame["prediction_fy"],
        errors="coerce"
    )

    if not (years == PREDICTION_FY).all():
        raise ValueError(
            f"{name} contains records outside FY2027."
        )


# ============================================================
# 7. MERGE PREDICTIONS WITH RFM
# ============================================================

segment_columns = [
    "constituent_id",
    "segment",
    "days_since_last_donation",
    "historical_donation_count",
    "lifetime_historical_giving"
]

optional_segment_columns = [
    "r_score",
    "f_score",
    "m_score",
    "rfm_score",
    "rfm_code",
    "rfm_activity_group"
]

for col in optional_segment_columns:

    if col in segments.columns:
        segment_columns.append(col)

df = pred.merge(
    segments[segment_columns],
    on="constituent_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

unmatched = int(
    (df["_merge"] != "both").sum()
)

if unmatched > 0:
    raise ValueError(
        f"{unmatched:,} predicted donors have no RFM match."
    )

df.drop(
    columns=["_merge"],
    inplace=True
)

if len(df) != len(pred):
    raise ValueError(
        "Donor count changed after merging."
    )

print(f"Successfully merged donors: {len(df):,}")


# ============================================================
# 8. CLEAN NUMERIC VALUES
# ============================================================

numeric_columns = [
    "giving_probability",
    "predicted_amount_if_giving",
    "predicted_expected_giving",
    "prior_year_giving",
    "days_since_last_donation",
    "historical_donation_count",
    "lifetime_historical_giving"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    df[col] = df[col].replace(
        [np.inf, -np.inf],
        np.nan
    )

if df[numeric_columns].isna().any().any():

    missing_counts = (
        df[numeric_columns]
        .isna()
        .sum()
    )

    print("\nMissing numeric values:")
    print(missing_counts[missing_counts > 0])

    raise ValueError(
        "Missing numeric values detected."
    )

nonnegative_columns = [
    "predicted_amount_if_giving",
    "predicted_expected_giving",
    "prior_year_giving",
    "days_since_last_donation",
    "historical_donation_count",
    "lifetime_historical_giving"
]

for col in nonnegative_columns:

    if (df[col] < 0).any():
        raise ValueError(
            f"Negative values detected in {col}."
        )

if not df["giving_probability"].between(0, 1).all():
    raise ValueError(
        "Giving probability must be between 0 and 1."
    )

if df["segment"].isna().any():
    raise ValueError(
        "Some donors have no RFM segment."
    )

# Ensure RFM scores are numeric where available.
for col in [
    "r_score",
    "f_score",
    "m_score",
    "rfm_score"
]:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# ============================================================
# 9. CREATE DONOR ACTIVITY AND FUNDRAISING ACTIONS
# ============================================================

df["activity_status"] = (
    df["days_since_last_donation"]
    .apply(get_activity)
)

df["recommended_action"] = df.apply(
    lambda row: recommend_action(
        row["segment"],
        row["prior_year_giving"]
    ),
    axis=1
)

df["historical_giving_level"] = (
    df["prior_year_giving"]
    .apply(giving_context)
)

if "potential_1000_upgrade" not in df.columns:
    df["potential_1000_upgrade"] = pd.NA


# ============================================================
# 10. RANK DONORS
# ============================================================

df = df.sort_values(
    [
        "predicted_expected_giving",
        "constituent_id"
    ],
    ascending=[False, True],
    kind="stable"
).reset_index(drop=True)

df["model_rank"] = np.arange(
    1,
    len(df) + 1
)

df["priority_tier"] = np.select(
    [
        df["model_rank"] <= 100,
        df["model_rank"] <= 500,
        df["model_rank"] <= 1000
    ],
    [
        "Top 100",
        "Top 500",
        "Top 1,000"
    ],
    default="General Pool"
)

top500 = df.head(TOP_N).copy()

print(f"Top prospects selected: {len(top500):,}")


# ============================================================
# 11. EXPORT FULL FY2027 RANKINGS CSV
# ============================================================

export_columns = [
    "model_rank",
    "constituent_id",
    "prediction_fy",
    "priority_tier",
    "predicted_expected_giving",
    "giving_probability",
    "predicted_amount_if_giving",
    "prior_year_giving",
    "historical_giving_level",
    "segment",
    "activity_status",
    "days_since_last_donation",
    "historical_donation_count",
    "lifetime_historical_giving",
    "potential_1000_upgrade",
    "recommended_action"
]

for col in optional_segment_columns:

    if col in df.columns:
        export_columns.append(col)

df[export_columns].to_csv(
    FULL_CSV_PATH,
    index=False
)

print("Full donor rankings CSV exported.")


# ============================================================
# 12. CALCULATE SEGMENT SUMMARY
# ============================================================

segment_summary = (
    df.groupby(
        "segment",
        as_index=False
    )
    .agg(
        donors=(
            "constituent_id",
            "count"
        ),
        cumulative_historical_giving=(
            "lifetime_historical_giving",
            "sum"
        ),
        mean_expected_giving=(
            "predicted_expected_giving",
            "mean"
        ),
        median_prior_year_giving=(
            "prior_year_giving",
            "median"
        )
    )
    .sort_values(
        "donors",
        ascending=False
    )
)

segment_summary["donor_share"] = (
    segment_summary["donors"] / len(df)
)

total_historical_giving = (
    df["lifetime_historical_giving"].sum()
)

if total_historical_giving > 0:

    segment_summary["historical_giving_share"] = (
        segment_summary["cumulative_historical_giving"]
        / total_historical_giving
    )

else:

    segment_summary["historical_giving_share"] = 0.0

print("\nRFM segment distribution:")

print(
    segment_summary[
        [
            "segment",
            "donors",
            "donor_share"
        ]
    ].to_string(index=False)
)


# ============================================================
# 13. CREATE EXCEL WORKBOOK
# ============================================================

wb = Workbook()

dashboard = wb.active
dashboard.title = "Executive Dashboard"

prospects_ws = wb.create_sheet(
    "Top 500 Prospects"
)

segments_ws = wb.create_sheet(
    "Segment Summary"
)

validation_ws = wb.create_sheet(
    "Model Validation"
)

guide_ws = wb.create_sheet(
    "Fundraising Guide"
)

methods_ws = wb.create_sheet(
    "Methodology & Refresh"
)


# ============================================================
# 14. EXECUTIVE DASHBOARD
# ============================================================

add_title(
    dashboard,
    "PBS UTAH | FY2027 DONOR INTELLIGENCE",
    "Predictive donor prioritization and RFM segmentation"
)

add_section(
    dashboard,
    4,
    "PORTFOLIO OVERVIEW"
)

kpis = [
    (
        "FY2027 donors scored",
        len(df),
        INT_FORMAT
    ),
    (
        "Priority prospect list",
        len(top500),
        INT_FORMAT
    ),
    (
        "RFM segments",
        df["segment"].nunique(),
        INT_FORMAT
    ),
    (
        "Top 500 expected giving (model estimate)",
        top500["predicted_expected_giving"].sum(),
        MONEY_FORMAT
    ),
    (
        "Top 500 prior-year giving",
        top500["prior_year_giving"].sum(),
        MONEY_FORMAT
    )
]

for row, (label, value, number_format) in enumerate(
    kpis,
    start=6
):

    dashboard.cell(
        row,
        1,
        label
    )

    cell = dashboard.cell(
        row,
        4,
        float(value)
    )

    dashboard.cell(
        row,
        1
    ).font = Font(
        bold=True,
        color=NAVY
    )

    cell.font = Font(
        bold=True,
        size=13,
        color=GREEN
    )

    cell.number_format = number_format

add_section(
    dashboard,
    13,
    "RFM DONOR SEGMENT DISTRIBUTION"
)

dashboard_headers = [
    "Segment",
    "Donors",
    "Donor Share",
    "Cumulative Historical Giving",
    "Historical Giving Share"
]

for col, heading in enumerate(
    dashboard_headers,
    start=1
):

    dashboard.cell(
        15,
        col,
        heading
    )

style_header(
    dashboard,
    15
)

for row_idx, item in enumerate(
    segment_summary.itertuples(index=False),
    start=16
):

    values = [
        item.segment,
        int(item.donors),
        float(item.donor_share),
        float(item.cumulative_historical_giving),
        float(item.historical_giving_share)
    ]

    for col, value in enumerate(
        values,
        start=1
    ):

        dashboard.cell(
            row_idx,
            col,
            value
        )

    dashboard.cell(
        row_idx,
        3
    ).number_format = PCT_FORMAT

    dashboard.cell(
        row_idx,
        4
    ).number_format = MONEY_FORMAT

    dashboard.cell(
        row_idx,
        5
    ).number_format = PCT_FORMAT

last_segment_row = (
    15 + len(segment_summary)
)

chart = BarChart()

chart.title = "Donors by RFM Segment"
chart.y_axis.title = "Number of Donors"
chart.x_axis.title = "RFM Segment"

chart.style = 10
chart.height = 9
chart.width = 18

chart.add_data(
    Reference(
        dashboard,
        min_col=2,
        min_row=15,
        max_row=last_segment_row
    ),
    titles_from_data=True
)

chart.set_categories(
    Reference(
        dashboard,
        min_col=1,
        min_row=16,
        max_row=last_segment_row
    )
)

dashboard.add_chart(
    chart,
    "A25"
)

add_section(
    dashboard,
    45,
    "HOW TO USE THIS DASHBOARD"
)

dashboard["A47"] = (
    "Model rank identifies donors with higher "
    "predicted expected giving."
)

dashboard["A48"] = (
    "RFM segments explain historical engagement "
    "and help guide outreach."
)

dashboard["A49"] = (
    "Expected giving is not guaranteed revenue "
    "or a major-donor probability."
)

dashboard["A50"] = (
    "Cumulative historical giving is not annual revenue."
)

dashboard["A51"] = (
    "Giving probability refers to any donation, "
    "not giving $1,200 or more."
)

for col, width in {
    "A": 37,
    "B": 19,
    "C": 19,
    "D": 33,
    "E": 25,
    "F": 15,
    "G": 15,
    "H": 15
}.items():

    dashboard.column_dimensions[col].width = width

dashboard.sheet_view.showGridLines = False


# ============================================================
# 15. TOP 500 PROSPECTS WORKSHEET
# ============================================================

prospect_columns = [
    ("Rank", "model_rank"),
    ("Constituent ID", "constituent_id"),
    ("Priority Tier", "priority_tier"),
    ("Expected Giving", "predicted_expected_giving"),
    ("Giving Probability", "giving_probability"),
    ("Amount If Giving", "predicted_amount_if_giving"),
    ("Prior-Year Giving", "prior_year_giving"),
    ("Historical Giving Level", "historical_giving_level"),
    ("RFM Segment", "segment"),
    ("Activity Status", "activity_status"),
    ("Days Since Last Gift", "days_since_last_donation"),
    ("Historical Gift Count", "historical_donation_count"),
    ("Lifetime Historical Giving", "lifetime_historical_giving"),
    ("Recommended Outreach", "recommended_action")
]

prospects_ws.append([
    label
    for label, column in prospect_columns
])

prospect_records = []

for record in top500.to_dict("records"):

    values = []

    for label, column in prospect_columns:

        value = record[column]

        if column == "constituent_id":
            value = str(value)

        values.append(value)

    prospect_records.append(values)

write_rows(
    prospects_ws,
    prospect_records
)

style_header(
    prospects_ws
)

prospects_ws.freeze_panes = "D2"

add_excel_table(
    prospects_ws,
    "PBSProspects",
    1,
    prospects_ws.max_row,
    len(prospect_columns)
)

for row in range(
    2,
    prospects_ws.max_row + 1
):

    for col in [4, 6, 7, 13]:

        prospects_ws.cell(
            row,
            col
        ).number_format = MONEY_FORMAT

    prospects_ws.cell(
        row,
        5
    ).number_format = PCT_FORMAT

prospects_ws.conditional_formatting.add(
    f"D2:D{prospects_ws.max_row}",
    ColorScaleRule(
        start_type="min",
        start_color="FFFFFF",
        end_type="max",
        end_color="B5DED1"
    )
)

prospect_widths = [
    10,
    23,
    17,
    20,
    20,
    20,
    20,
    27,
    25,
    17,
    20,
    20,
    26,
    40
]

for col, width in enumerate(
    prospect_widths,
    start=1
):

    prospects_ws.column_dimensions[
        get_column_letter(col)
    ].width = width

prospects_ws.sheet_view.showGridLines = False


# ============================================================
# 16. SEGMENT SUMMARY WORKSHEET
# ============================================================

segment_headers = [
    "RFM Segment",
    "Donors",
    "Donor Share",
    "Cumulative Historical Giving",
    "Historical Giving Share",
    "Mean Predicted Expected Giving",
    "Median Prior-Year Giving"
]

segments_ws.append(
    segment_headers
)

segment_records = []

for item in segment_summary.itertuples(index=False):

    segment_records.append([
        item.segment,
        int(item.donors),
        float(item.donor_share),
        float(item.cumulative_historical_giving),
        float(item.historical_giving_share),
        float(item.mean_expected_giving),
        float(item.median_prior_year_giving)
    ])

write_rows(
    segments_ws,
    segment_records
)

style_header(
    segments_ws
)

segments_ws.freeze_panes = "B2"

add_excel_table(
    segments_ws,
    "PBSSegmentSummary",
    1,
    segments_ws.max_row,
    7
)

for row in range(
    2,
    segments_ws.max_row + 1
):

    for col in [3, 5]:

        segments_ws.cell(
            row,
            col
        ).number_format = PCT_FORMAT

    for col in [4, 6, 7]:

        segments_ws.cell(
            row,
            col
        ).number_format = MONEY_FORMAT

for col, width in {
    "A": 28,
    "B": 16,
    "C": 18,
    "D": 31,
    "E": 24,
    "F": 34,
    "G": 28
}.items():

    segments_ws.column_dimensions[col].width = width

segments_ws.sheet_view.showGridLines = False


# ============================================================
# 17. MODEL VALIDATION WORKSHEET
# ============================================================

add_title(
    validation_ws,
    "FY2026 HISTORICAL MODEL VALIDATION",
    "Historical holdout performance, not guaranteed fundraising gains",
    end_col=7
)

add_section(
    validation_ws,
    4,
    "TOP 500 — MAJOR DONOR IDENTIFICATION",
    end_col=7
)

validation_headers = [
    "Giving Threshold",
    "Ranking Method",
    "Major Donors Found",
    "Total Major Donors",
    "Recall",
    "Precision",
    "Notes"
]

for col, heading in enumerate(
    validation_headers,
    start=1
):

    validation_ws.cell(
        6,
        col,
        heading
    )

style_header(
    validation_ws,
    6
)

# Historical FY2026 results from completed tests.
# These are not FY2027 actual outcomes.

validation_records = [
    (
        "$1,200+",
        "Existing Predictive Model",
        89,
        129,
        "Primary FY2027 ranking method"
    ),
    (
        "$1,200+",
        "Prior-Year Giving",
        87,
        129,
        "Historical baseline"
    ),
    (
        "$1,200+",
        "Adjusted Major Donor Classifier",
        94,
        129,
        "Experimental; excluded from FY2027 ranking"
    ),
    (
        "$2,000+",
        "Existing Predictive Model",
        49,
        66,
        "Primary FY2027 ranking method"
    ),
    (
        "$2,000+",
        "Prior-Year Giving",
        46,
        66,
        "Historical baseline"
    ),
    (
        "$2,000+",
        "Adjusted Major Donor Classifier",
        48,
        66,
        "Experimental; excluded from FY2027 ranking"
    )
]

for row_idx, record in enumerate(
    validation_records,
    start=7
):

    threshold, method, found, total, note = record

    values = [
        threshold,
        method,
        found,
        total,
        found / total,
        found / 500,
        note
    ]

    for col, value in enumerate(
        values,
        start=1
    ):

        validation_ws.cell(
            row_idx,
            col,
            value
        )

    for col in [5, 6]:

        validation_ws.cell(
            row_idx,
            col
        ).number_format = PCT_FORMAT

add_section(
    validation_ws,
    15,
    "VALIDATION INTERPRETATION",
    end_col=7
)

validation_notes = [
    "Historical test population: FY2026, 135,869 donors.",
    "Top 500 refers to the 500 highest-ranked donors.",
    "Recall = qualifying major donors found / all qualifying major donors.",
    "Precision = qualifying major donors found / 500 selected donors.",
    "These results measure ranking performance, not incremental fundraising revenue.",
    "The annual giving target may include soft-credit attribution.",
    "Major-donor classification probabilities remain experimental.",
    "Higher giving thresholds have very small historical samples."
]

for row, note in enumerate(
    validation_notes,
    start=17
):

    validation_ws.cell(
        row,
        1,
        note
    )

for col, width in {
    "A": 30,
    "B": 37,
    "C": 24,
    "D": 24,
    "E": 16,
    "F": 16,
    "G": 48
}.items():

    validation_ws.column_dimensions[col].width = width

validation_ws.sheet_view.showGridLines = False


# ============================================================
# 18. FUNDRAISING GUIDE
# ============================================================

guide_headers = [
    "RFM Segment",
    "Historical Behavior",
    "Suggested Fundraising Action",
    "Recommended Approach"
]

guide_ws.append(
    guide_headers
)

guide_records = [
    (
        "Champions",
        "Recent, frequent and historically valuable",
        "Major-gift cultivation or upgrade",
        "Personal contact, tailored ask and stewardship"
    ),
    (
        "High-Value At Risk",
        "Previously valuable but less recently active",
        "Re-engagement",
        "Relationship-focused outreach before an ask"
    ),
    (
        "Loyal Supporters",
        "Active with stronger frequency or monetary history",
        "Cultivate a larger gift",
        "Show impact and explore increased commitment"
    ),
    (
        "Recent Supporters",
        "Recently active with lower historical frequency or value",
        "Build engagement",
        "Welcome messages, impact stories and recurring gifts"
    ),
    (
        "Lapsed Supporters",
        "Less recently active with lower historical value",
        "Reactivation",
        "Targeted messaging and lower-cost campaigns"
    ),
    (
        "Long-Lapsed Donors",
        "No donation for more than five years",
        "Selective reactivation",
        "Low-cost digital outreach and campaign testing"
    )
]

write_rows(
    guide_ws,
    guide_records
)

style_header(
    guide_ws
)

guide_ws.freeze_panes = "A2"

add_excel_table(
    guide_ws,
    "PBSFundraisingGuide",
    1,
    guide_ws.max_row,
    4
)

for col, width in {
    "A": 28,
    "B": 55,
    "C": 42,
    "D": 60
}.items():

    guide_ws.column_dimensions[col].width = width

guide_ws.sheet_view.showGridLines = False


# ============================================================
# 19. METHODOLOGY AND REFRESH GUIDE
# ============================================================

add_title(
    methods_ws,
    "METHODOLOGY & REFRESH GUIDE",
    "Definitions, limitations and steps for updating donor rankings"
)

methods_ws.cell(
    4,
    1,
    "Topic"
)

methods_ws.cell(
    4,
    2,
    "Explanation"
)

style_header(
    methods_ws,
    4
)

methodology_records = [
    (
        "Purpose",
        "Prioritize FY2027 donor outreach using the existing "
        "predictive model and historical RFM segmentation."
    ),
    (
        "Population",
        f"{len(df):,} unique FY2027 donors."
    ),
    (
        "Model ranking",
        "Donors are sorted by predicted expected giving, "
        "highest to lowest."
    ),
    (
        "Expected giving",
        "Estimated giving based on the existing two-stage "
        "predictive model."
    ),
    (
        "Giving probability",
        "Probability of any giving, not the probability "
        "of reaching a major-donor threshold."
    ),
    (
        "RFM",
        "Recency, Frequency and Monetary analysis based "
        "on historical giving records."
    ),
    (
        "RFM segment labels",
        "Custom project-defined donor segments, not an "
        "official PBS Utah donor classification."
    ),
    (
        "Recency",
        "Days since the donor's last historical gift."
    ),
    (
        "Frequency",
        "Historical donation count."
    ),
    (
        "Monetary",
        "Cumulative historical giving amount."
    ),
    (
        "Historical giving",
        "Cumulative historical giving is not annual revenue."
    ),
    (
        "Major donor definition",
        "PBS Utah defines major donors as giving "
        "$1,200 or more annually."
    ),
    (
        "Giving-level labels",
        "The giving-level labels in the workbook reflect "
        "prior-year giving only."
    ),
    (
        "Experimental classifiers",
        "Separate $1,200+ and $2,000+ classifiers were "
        "tested but excluded from the final FY2027 rankings."
    ),
    (
        "Soft credits",
        "Historical targets may include soft-credit "
        "attribution, not necessarily cash received."
    ),
    (
        "Validation",
        "FY2026 historical holdout results assess "
        "ranking quality, not causal fundraising lift."
    ),
    (
        "Refresh step 1",
        "Update donor and transaction source files."
    ),
    (
        "Refresh step 2",
        "Rebuild leakage-safe modeling features and "
        "the new fiscal-year scoring population."
    ),
    (
        "Refresh step 3",
        "Run predictive scoring and RFM analysis."
    ),
    (
        "Refresh step 4",
        "Update fiscal-year paths in this workbook script."
    ),
    (
        "Refresh step 5",
        "Rebuild the workbook and verify donor counts, "
        "rankings and segment distributions."
    ),
    (
        "Data privacy",
        "Share donor-level data only through "
        "PBS Utah-approved channels."
    ),
    (
        "Generated",
        datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
    )
]

for row_idx, record in enumerate(
    methodology_records,
    start=5
):

    methods_ws.cell(
        row_idx,
        1,
        record[0]
    )

    methods_ws.cell(
        row_idx,
        2,
        record[1]
    )

    methods_ws.cell(
        row_idx,
        2
    ).alignment = Alignment(
        wrap_text=True,
        vertical="top"
    )

    methods_ws.row_dimensions[
        row_idx
    ].height = 32

methods_ws.column_dimensions["A"].width = 30
methods_ws.column_dimensions["B"].width = 110

methods_ws.freeze_panes = "B5"
methods_ws.sheet_view.showGridLines = False


# ============================================================
# 20. FINAL WORKBOOK SETTINGS
# ============================================================

for ws in wb.worksheets:

    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1

wb.active = 0

wb.save(
    WORKBOOK_PATH
)


# ============================================================
# 21. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL DELIVERABLE CREATED SUCCESSFULLY")
print("=" * 70)

print(f"FY2027 donors scored: {len(df):,}")
print(f"Top prospects in workbook: {len(top500):,}")
print(f"RFM segments: {df['segment'].nunique()}")

print("\nEXCEL WORKBOOK:")
print(WORKBOOK_PATH)

print("\nFULL DONOR RANKINGS CSV:")
print(FULL_CSV_PATH)

print("\nWORKBOOK SHEETS:")

for ws in wb.worksheets:
    print(f" - {ws.title}")

print("\nMODEL NOTES:")
print(" - Rankings use the existing predictive model.")
print(" - RFM provides donor context and outreach guidance.")
print(" - Experimental major-donor probabilities are excluded.")
print(" - Historical giving is not annual revenue.")

print("\nSTEP 10 COMPLETED")
