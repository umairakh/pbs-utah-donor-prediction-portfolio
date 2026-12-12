
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "outputs"
OUT = ROOT / "outputs"

OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD FY2026 HOLDOUT DATA
# --------------------------------------------------

rankings = pd.read_csv(
    DATA_DIR / "fy2026_donor_rankings.csv",
    dtype={"constituent_id": str},
    low_memory=False
)

features = pd.read_csv(
    DATA_DIR / "regression_modeling_dataset.csv",
    dtype={"constituent_id": str},
    low_memory=False
)

# Use only historical information available before FY2026
features = features.loc[
    features["prediction_fy"] == 2026,
    [
        "constituent_id",
        "days_since_last_donation",
        "historical_donation_count",
        "lifetime_historical_giving"
    ]
].copy()

df = rankings.merge(
    features,
    on="constituent_id",
    how="left",
    validate="one_to_one"
)

required = [
    "predicted_expected_giving",
    "actual_fy2026_giving",
    "prior_year_total",
    "days_since_last_donation",
    "historical_donation_count",
    "lifetime_historical_giving"
]

if df[required].isna().any().any():
    raise ValueError("Missing values found in benchmark inputs")

if df["constituent_id"].duplicated().any():
    raise ValueError("Duplicate donors found in FY2026 holdout")

print(f"FY2026 holdout donors: {len(df):,}")

# --------------------------------------------------
# 3. BASIC RFM SCORING (1-5)
# --------------------------------------------------

def score(series):
    percentile = series.rank(
        pct=True,
        method="average"
    )

    return (
        np.ceil(percentile * 5)
        .clip(1, 5)
        .astype(int)
    )

df["R_score"] = score(
    -df["days_since_last_donation"]
)

df["F_score"] = score(
    df["historical_donation_count"]
)

df["M_score"] = score(
    df["lifetime_historical_giving"]
)

df["RFM_total"] = (
    df["R_score"]
    + df["F_score"]
    + df["M_score"]
)

# --------------------------------------------------
# 4. CONTINUOUS RFM SCORING
# --------------------------------------------------

# Continuous percentiles retain more information
# than the five-point scoring system.

df["R_percentile"] = (
    (-df["days_since_last_donation"])
    .rank(pct=True, method="average")
)

df["F_percentile"] = (
    df["historical_donation_count"]
    .rank(pct=True, method="average")
)

df["M_percentile"] = (
    df["lifetime_historical_giving"]
    .rank(pct=True, method="average")
)

# Equal-weight continuous RFM score
df["RFM_continuous"] = (
    df["R_percentile"]
    + df["F_percentile"]
    + df["M_percentile"]
)

# --------------------------------------------------
# 5. DEFINE FOUR RANKING METHODS
# --------------------------------------------------

methods = {
    "Predictive Model": (
        ["predicted_expected_giving", "constituent_id"],
        [False, True]
    ),

    "Prior-Year Giving": (
        ["prior_year_total", "constituent_id"],
        [False, True]
    ),

    "RFM Score": (
        [
            "RFM_total",
            "R_score",
            "M_score",
            "F_score",
            "constituent_id"
        ],
        [False, False, False, False, True]
    ),

    "Continuous RFM": (
        ["RFM_continuous", "constituent_id"],
        [False, True]
    )
}

# --------------------------------------------------
# 6. EVALUATE TOP 100 AND TOP 500
# --------------------------------------------------

results = []

total_actual_giving = df["actual_fy2026_giving"].sum()

for method, (columns, ascending) in methods.items():

    ranked = df.sort_values(
        by=columns,
        ascending=ascending,
        kind="mergesort"
    ).reset_index(drop=True)

    for n in [100, 500]:

        top = ranked.head(n)

        giving_captured = top[
            "actual_fy2026_giving"
        ].sum()

        donors_who_gave = (
            top["actual_fy2026_giving"] > 0
        ).sum()

        results.append({
            "method": method,
            "top_n": n,
            "actual_giving_captured": giving_captured,
            "donors_who_gave": donors_who_gave,
            "donor_response_rate_pct":
                donors_who_gave / n * 100,
            "share_of_holdout_giving_pct":
                giving_captured / total_actual_giving * 100
                if total_actual_giving > 0 else np.nan
        })

summary = pd.DataFrame(results)

summary.to_csv(
    OUT / "fy2026_rfm_model_comparison.csv",
    index=False
)

# --------------------------------------------------
# 7. SAVE DONOR-LEVEL BENCHMARK SCORES
# --------------------------------------------------

df[
    [
        "constituent_id",
        "R_score",
        "F_score",
        "M_score",
        "RFM_total",
        "R_percentile",
        "F_percentile",
        "M_percentile",
        "RFM_continuous",
        "prior_year_total",
        "predicted_expected_giving",
        "actual_fy2026_giving"
    ]
].to_csv(
    OUT / "fy2026_rfm_benchmark_scores.csv",
    index=False
)

# --------------------------------------------------
# 8. PRINT COMPARISON RESULTS
# --------------------------------------------------

print("\nFY2026 HOLDOUT COMPARISON")
print(
    summary.round(2).to_string(index=False)
)

# Compare predictive model against all baselines
for n in [100, 500]:

    subset = summary[
        summary["top_n"] == n
    ]

    model_value = subset.loc[
        subset["method"] == "Predictive Model",
        "actual_giving_captured"
    ].iloc[0]

    print(f"\nTOP {n} COMPARISON")

    for baseline in [
        "Prior-Year Giving",
        "RFM Score",
        "Continuous RFM"
    ]:

        baseline_value = subset.loc[
            subset["method"] == baseline,
            "actual_giving_captured"
        ].iloc[0]

        improvement = (
            (model_value / baseline_value - 1) * 100
            if baseline_value > 0
            else np.nan
        )

        print(
            f"Model vs {baseline}: "
            f"{improvement:+.2f}%"
        )

# --------------------------------------------------
# 9. CREATE PRESENTATION CHART
# --------------------------------------------------

plot_data = summary.pivot(
    index="method",
    columns="top_n",
    values="actual_giving_captured"
).reindex([
    "Prior-Year Giving",
    "RFM Score",
    "Continuous RFM",
    "Predictive Model"
])

ax = plot_data.plot.bar(
    figsize=(11, 6),
    rot=0,
    color=["#4979B7", "#66A68B"]
)

ax.set_title(
    "PBS Utah: FY2026 Holdout Ranking Comparison",
    fontsize=15,
    weight="bold"
)

ax.set_ylabel(
    "Actual FY2026 Giving Captured ($)"
)

ax.set_xlabel("")

ax.legend(
    title="Ranked Donors",
    labels=["Top 100", "Top 500"]
)

ax.grid(
    axis="y",
    alpha=0.2
)

ax.set_axisbelow(True)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="$%.0f",
        padding=3,
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    OUT / "fy2026_rfm_vs_model.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 10. FINAL VALIDATION
# --------------------------------------------------

assert len(df) == len(rankings)
assert df["constituent_id"].is_unique

for col in ["R_score", "F_score", "M_score"]:
    assert df[col].between(1, 5).all()

assert df["RFM_continuous"].between(0, 3).all()

print("\nBENCHMARK COMPLETED SUCCESSFULLY")
print(f"Output directory: {OUT}")
