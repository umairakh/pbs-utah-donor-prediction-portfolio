
from pathlib import Path
import pandas as pd
import numpy as np

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference

# ============================================================
# 1. FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "outputs"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = DATA_DIR / "fy2027_donor_predictions.csv"
SEGMENTS_FILE = OUT / "fy2027_donor_segments.csv"

EXCEL_FILE = OUT / "PBS_Utah_FY2027_Donor_Prioritization.xlsx"
FULL_CSV = OUT / "PBS_Utah_FY2027_Full_Donor_Rankings.csv"
SUMMARY_CSV = OUT / "FY2027_Segment_Prediction_Summary.csv"

# ============================================================
# 2. LOAD AND VALIDATE
# ============================================================

pred = pd.read_csv(
    PREDICTIONS_FILE,
    dtype={"constituent_id": str},
    low_memory=False
)

segments = pd.read_csv(
    SEGMENTS_FILE,
    dtype={"constituent_id": str},
    low_memory=False
)

required_pred = [
    "constituent_id",
    "prediction_fy",
    "giving_probability",
    "predicted_amount_if_giving",
    "predicted_expected_giving",
    "prior_year_giving"
]

required_segments = [
    "constituent_id",
    "prediction_fy",
    "recency_days",
    "frequency",
    "monetary",
    "R_score",
    "F_score",
    "M_score",
    "RFM_total",
    "donor_segment"
]

for name, data, columns in [
    ("predictions", pred, required_pred),
    ("segments", segments, required_segments)
]:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

    if data["constituent_id"].isna().any():
        raise ValueError(f"{name}: missing donor IDs")

    if data["constituent_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate donor IDs")

    if not data["prediction_fy"].eq(2027).all():
        raise ValueError(f"{name}: incorrect fiscal year")

numeric_cols = [
    "giving_probability",
    "predicted_amount_if_giving",
    "predicted_expected_giving",
    "prior_year_giving"
]

for col in numeric_cols:
    pred[col] = pd.to_numeric(pred[col], errors="raise")

if pred[numeric_cols].isna().any().any():
    raise ValueError("Missing numerical prediction values")

if not pred["giving_probability"].between(0, 1).all():
    raise ValueError("Giving probabilities outside 0-1")

if (pred["predicted_expected_giving"] < 0).any():
    raise ValueError("Negative predicted expected giving")

# ============================================================
# 3. COMBINE MODEL PREDICTIONS AND RFM SEGMENTS
# ============================================================

segment_cols = [
    "constituent_id",
    "recency_days",
    "frequency",
    "monetary",
    "R_score",
    "F_score",
    "M_score",
    "RFM_total",
    "donor_segment"
]

df = pred[required_pred].merge(
    segments[segment_cols],
    on="constituent_id",
    how="left",
    validate="one_to_one"
)

if len(df) != len(pred):
    raise ValueError("Donor count changed after merge")

if df["donor_segment"].isna().any():
    raise ValueError("Some donors have no segment")

actions = {
    "Champions":
        "Personalized stewardship and retention",

    "High-Value At Risk":
        "Prioritize reactivation and relationship review",

    "Loyal Supporters":
        "Explore recurring giving or upgrade opportunities",

    "Recent Supporters":
        "Encourage another gift and build engagement",

    "Lapsed Supporters":
        "Test targeted reactivation campaigns",

    "Long-Lapsed Donors":
        "Consider low-cost reactivation; review contactability"
}

df["recommended_action"] = df["donor_segment"].map(actions)

if df["recommended_action"].isna().any():
    raise ValueError("Unexpected donor segment detected")

df = df.sort_values(
    ["predicted_expected_giving", "constituent_id"],
    ascending=[False, True],
    kind="mergesort"
).reset_index(drop=True)

df.insert(0, "priority_rank", np.arange(1, len(df) + 1))

# ============================================================
# 4. EXPORT FULL DONOR RANKINGS
# ============================================================

export_cols = [
    "priority_rank",
    "constituent_id",
    "prediction_fy",
    "giving_probability",
    "predicted_amount_if_giving",
    "predicted_expected_giving",
    "prior_year_giving",
    "donor_segment",
    "recency_days",
    "frequency",
    "monetary",
    "R_score",
    "F_score",
    "M_score",
    "RFM_total",
    "recommended_action"
]

full = df[export_cols].copy()

full.to_csv(FULL_CSV, index=False)

# ============================================================
# 5. CALCULATE SUMMARY METRICS
# ============================================================

total_donors = len(df)
total_expected = float(df["predicted_expected_giving"].sum())

top100_expected = float(
    df.head(100)["predicted_expected_giving"].sum()
)

top500_expected = float(
    df.head(500)["predicted_expected_giving"].sum()
)

top100_share = (
    top100_expected / total_expected
    if total_expected else 0
)

top500_share = (
    top500_expected / total_expected
    if total_expected else 0
)

segment_summary = (
    df.groupby("donor_segment")
    .agg(
        donors=("constituent_id", "count"),
        historical_giving=("monetary", "sum"),
        predicted_expected_giving=(
            "predicted_expected_giving", "sum"
        ),
        median_recency_days=("recency_days", "median"),
        median_gift_count=("frequency", "median"),
        median_lifetime_giving=("monetary", "median")
    )
    .reset_index()
)

segment_summary["donor_share_pct"] = (
    segment_summary["donors"] / total_donors * 100
)

segment_summary["expected_giving_share_pct"] = (
    segment_summary["predicted_expected_giving"]
    / total_expected * 100
    if total_expected else 0
)

segment_summary = segment_summary.sort_values(
    "predicted_expected_giving",
    ascending=False
).reset_index(drop=True)

if segment_summary["donors"].sum() != total_donors:
    raise ValueError("Segment counts do not match total donors")

segment_summary.to_csv(SUMMARY_CSV, index=False)

# ============================================================
# 6. EXCEL STYLE HELPERS
# ============================================================

NAVY = "17365D"
BLUE = "DCEAF7"
WHITE = "FFFFFF"
DARK = "243447"
GRAY = "666666"

MONEY_FMT = '$#,##0.00'
INT_FMT = '#,##0'
PCT_FMT = '0.0%'

wb = Workbook()

dashboard = wb.active
dashboard.title = "Dashboard"

ranked_ws = wb.create_sheet("Top 500 Donors")
segment_ws = wb.create_sheet("Segment Summary")
guide_ws = wb.create_sheet("Fundraising Guide")
refresh_ws = wb.create_sheet("Refresh Instructions")


def clean_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def add_table(ws, headers, rows):
    ws.append(headers)

    for row in rows:
        ws.append([clean_value(v) for v in row])

    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.font = Font(
            name="Aptos",
            bold=True,
            color=WHITE
        )
        cell.alignment = Alignment(
            vertical="center",
            wrap_text=True
        )

    ws.row_dimensions[1].height = 36
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def set_widths(ws, widths):
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def add_title(ws, text):
    ws.merge_cells("A1:H1")

    cell = ws["A1"]
    cell.value = text
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.font = Font(
        name="Aptos Display",
        size=17,
        bold=True,
        color=WHITE
    )

    ws.row_dimensions[1].height = 42


# ============================================================
# 7. DASHBOARD
# ============================================================

add_title(
    dashboard,
    "PBS UTAH | FY2027 DONOR PRIORITIZATION"
)

dashboard["A3"] = "KEY METRICS"
dashboard["A3"].font = Font(
    bold=True,
    size=13,
    color=NAVY
)

metrics = [
    ("Total Donors Ranked", total_donors),
    ("Predicted Expected Giving", total_expected),
    ("Top 100 Expected Giving", top100_expected),
    ("Top 500 Expected Giving", top500_expected),
    ("Top 100 Share of Forecast", top100_share),
    ("Top 500 Share of Forecast", top500_share),
    ("Prediction Fiscal Year", 2027),
    ("Historical Data Cutoff", "June 30, 2026")
]

for row, (label, value) in enumerate(metrics, start=5):
    dashboard.cell(row, 1, label)
    dashboard.cell(row, 3, value)

    dashboard.cell(row, 1).font = Font(
        bold=True,
        color=DARK
    )

    dashboard.cell(row, 3).fill = PatternFill(
        "solid",
        fgColor=BLUE
    )

    dashboard.cell(row, 3).font = Font(
        bold=True,
        size=12,
        color=NAVY
    )

dashboard["C5"].number_format = INT_FMT

for row in [6, 7, 8]:
    dashboard.cell(row, 3).number_format = MONEY_FMT

for row in [9, 10]:
    dashboard.cell(row, 3).number_format = PCT_FMT

dashboard["A15"] = "SEGMENT OVERVIEW"
dashboard["A15"].font = Font(
    bold=True,
    size=13,
    color=NAVY
)

for col, label in enumerate(
    ["Segment", "Donors", "Expected Giving"],
    start=1
):
    cell = dashboard.cell(17, col, label)
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.font = Font(bold=True, color=WHITE)

for row_num, record in enumerate(
    segment_summary.itertuples(index=False),
    start=18
):
    dashboard.cell(row_num, 1, record.donor_segment)
    dashboard.cell(row_num, 2, int(record.donors))
    dashboard.cell(
        row_num,
        3,
        float(record.predicted_expected_giving)
    )

    dashboard.cell(row_num, 2).number_format = INT_FMT
    dashboard.cell(row_num, 3).number_format = MONEY_FMT

# Chart: predicted giving by donor segment
chart = BarChart()
chart.type = "bar"
chart.style = 10
chart.title = "Expected Giving by Donor Segment"
chart.x_axis.title = "Predicted Giving ($)"
chart.y_axis.title = "Segment"
chart.height = 10
chart.width = 17

last_segment_row = 17 + len(segment_summary)

data_ref = Reference(
    dashboard,
    min_col=3,
    min_row=17,
    max_row=last_segment_row
)

category_ref = Reference(
    dashboard,
    min_col=1,
    min_row=18,
    max_row=last_segment_row
)

chart.add_data(data_ref, titles_from_data=True)
chart.set_categories(category_ref)

dashboard.add_chart(chart, "E5")

dashboard["A26"] = "HOW TO USE"
dashboard["A26"].font = Font(
    bold=True,
    size=13,
    color=NAVY
)

instructions = [
    "1. Review the Top 500 Donors tab.",
    "2. Prioritize outreach using predicted expected giving.",
    "3. Use donor segments to tailor fundraising strategies.",
    "4. Use the full CSV to access all ranked donors.",
    "5. Review the Fundraising Guide before taking action."
]

for row, instruction in enumerate(instructions, start=28):
    dashboard.cell(row, 1, instruction)

dashboard.merge_cells("A35:H35")
dashboard["A35"] = (
    "Forecasts are model estimates, not guaranteed donations "
    "or measured incremental fundraising gains."
)

dashboard["A35"].font = Font(
    italic=True,
    color=GRAY
)

set_widths(
    dashboard,
    {
        "A": 39,
        "B": 17,
        "C": 24,
        "D": 5,
        "E": 16,
        "F": 16,
        "G": 16,
        "H": 16
    }
)

# ============================================================
# 8. TOP 500 DONORS
# ============================================================

column_labels = {
    "priority_rank": "Rank",
    "constituent_id": "Donor ID",
    "giving_probability": "Giving Probability",
    "predicted_amount_if_giving": "Predicted Amount If Giving",
    "predicted_expected_giving": "Predicted Expected Giving",
    "prior_year_giving": "Prior-Year Giving",
    "donor_segment": "Donor Segment",
    "recency_days": "Days Since Last Gift",
    "frequency": "Historical Gift Count",
    "monetary": "Lifetime Historical Giving",
    "R_score": "R Score",
    "F_score": "F Score",
    "M_score": "M Score",
    "RFM_total": "RFM Total",
    "recommended_action": "Recommended Action"
}

top500 = df.head(500)[
    list(column_labels.keys())
].rename(columns=column_labels)

add_table(
    ranked_ws,
    list(top500.columns),
    top500.itertuples(index=False, name=None)
)

for row in range(2, ranked_ws.max_row + 1):
    ranked_ws.cell(row, 3).number_format = PCT_FMT

    for col in [4, 5, 6, 10]:
        ranked_ws.cell(row, col).number_format = MONEY_FMT

set_widths(
    ranked_ws,
    {
        "A": 10,
        "B": 20,
        "C": 21,
        "D": 27,
        "E": 27,
        "F": 22,
        "G": 27,
        "H": 23,
        "I": 22,
        "J": 27,
        "K": 12,
        "L": 12,
        "M": 12,
        "N": 15,
        "O": 60
    }
)

# ============================================================
# 9. SEGMENT SUMMARY
# ============================================================

summary_columns = [
    "donor_segment",
    "donors",
    "donor_share_pct",
    "historical_giving",
    "predicted_expected_giving",
    "expected_giving_share_pct",
    "median_recency_days",
    "median_gift_count",
    "median_lifetime_giving"
]

add_table(
    segment_ws,
    [
        "Donor Segment",
        "Donors",
        "Donor Share (%)",
        "Cumulative Historical Giving ($)",
        "Predicted FY2027 Giving ($)",
        "Forecast Share (%)",
        "Median Recency (Days)",
        "Median Gift Count",
        "Median Lifetime Giving ($)"
    ],
    segment_summary[
        summary_columns
    ].itertuples(index=False, name=None)
)

for row in range(2, segment_ws.max_row + 1):
    for col in [4, 5, 9]:
        segment_ws.cell(row, col).number_format = MONEY_FMT

    for col in [3, 6]:
        segment_ws.cell(row, col).number_format = '0.0'

set_widths(
    segment_ws,
    {
        "A": 28,
        "B": 15,
        "C": 20,
        "D": 32,
        "E": 29,
        "F": 21,
        "G": 25,
        "H": 21,
        "I": 29
    }
)

# ============================================================
# 10. FUNDRAISING GUIDE
# ============================================================

guide_rows = [
    (
        "Champions",
        "Retention and stewardship",
        "Personalized recognition and relationship management",
        "Review top-ranked donors for individual outreach"
    ),
    (
        "High-Value At Risk",
        "Reactivation",
        "Personalized outreach and relationship review",
        "Prioritize by predicted expected giving"
    ),
    (
        "Loyal Supporters",
        "Retention and upgrade exploration",
        "Recurring-giving and upgrade conversations",
        "Review historical giving before suggesting ask amounts"
    ),
    (
        "Recent Supporters",
        "Repeat giving",
        "Thank-you and second-gift campaigns",
        "Test follow-up messaging"
    ),
    (
        "Lapsed Supporters",
        "Win-back",
        "Targeted reactivation campaigns",
        "Consider lower-cost outreach"
    ),
    (
        "Long-Lapsed Donors",
        "Assess reactivation",
        "Low-cost campaigns and contactability review",
        "Do not equate lifetime giving with current intent"
    )
]

add_table(
    guide_ws,
    [
        "Donor Segment",
        "Primary Objective",
        "Recommended Outreach",
        "Implementation Note"
    ],
    guide_rows
)

set_widths(
    guide_ws,
    {
        "A": 28,
        "B": 36,
        "C": 60,
        "D": 65
    }
)

# ============================================================
# 11. REFRESH INSTRUCTIONS
# ============================================================

refresh_rows = [
    (
        1,
        "Update source data",
        "Replace approved donor and payment extracts"
    ),
    (
        2,
        "Rebuild historical features",
        "Use the correct fiscal-year cutoff to prevent leakage"
    ),
    (
        3,
        "Generate new predictions",
        "Run the predictive modeling workflow"
    ),
    (
        4,
        "Recalculate RFM",
        "Run scripts 01, 02 and 03 on the updated scoring data"
    ),
    (
        5,
        "Update fiscal-year references",
        "Adjust paths and year checks in script 05 for the new FY"
    ),
    (
        6,
        "Rebuild workbook",
        "Run script 05 to export rankings and segment summaries"
    ),
    (
        7,
        "Validate outputs",
        "Check donor IDs, counts, missing values and forecast totals"
    ),
    (
        8,
        "Evaluate actual performance",
        "Compare predicted giving against observed results when available"
    )
]

add_table(
    refresh_ws,
    ["Step", "Action", "Important Note"],
    refresh_rows
)

set_widths(
    refresh_ws,
    {
        "A": 12,
        "B": 43,
        "C": 82
    }
)

# ============================================================
# 12. SAVE AND VERIFY OUTPUTS
# ============================================================

wb.save(EXCEL_FILE)

print("\n" + "=" * 58)
print("PBS UTAH FY2027 CLIENT DELIVERABLE COMPLETED")
print("=" * 58)

print(f"Total donors ranked: {total_donors:,}")
print(f"Donor segments: {len(segment_summary)}")
print(f"Predicted expected giving: ${total_expected:,.2f}")

print(
    f"Top 100 expected giving: "
    f"${top100_expected:,.2f} ({top100_share:.2%})"
)

print(
    f"Top 500 expected giving: "
    f"${top500_expected:,.2f} ({top500_share:.2%})"
)

print("\nUpgrade flag removed from client-facing outputs.")

print("\nFILES CREATED:")
print(EXCEL_FILE)
print(FULL_CSV)
print(SUMMARY_CSV)

print("\nAll checks passed.")
