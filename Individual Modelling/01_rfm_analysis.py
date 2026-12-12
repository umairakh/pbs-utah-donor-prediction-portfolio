
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_PATH = SCRIPT_DIR.parent / "outputs" / "fy2027_scoring_dataset.csv"
OUTPUT_DIR = SCRIPT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD EXISTING DONOR FEATURES
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH, low_memory=False)

required_columns = [
    "constituent_id",
    "prediction_fy",
    "days_since_last_donation",
    "historical_donation_count",
    "lifetime_historical_giving",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

assert df["constituent_id"].is_unique
assert df["prediction_fy"].eq(2027).all()

print(f"Loaded {len(df):,} FY2027 donor records")

# --------------------------------------------------
# 3. CREATE RFM MEASURES
# --------------------------------------------------

rfm = df[required_columns].copy()

rfm = rfm.rename(columns={
    "days_since_last_donation": "recency_days",
    "historical_donation_count": "frequency",
    "lifetime_historical_giving": "monetary"
})

for col in ["recency_days", "frequency", "monetary"]:
    rfm[col] = pd.to_numeric(rfm[col], errors="coerce")

if rfm[["recency_days", "frequency", "monetary"]].isna().any().any():
    raise ValueError("Missing RFM values detected")

if (rfm[["recency_days", "frequency", "monetary"]] < 0).any().any():
    raise ValueError("Negative RFM values detected")

# --------------------------------------------------
# 4. CALCULATE RFM SCORES (1 TO 5)
# --------------------------------------------------

# Average percentile ranks keep identical values tied.
# A score of 5 always represents more desirable behavior.

def score_high_is_good(series):
    percentile = series.rank(pct=True, method="average")
    return np.ceil(percentile * 5).clip(1, 5).astype(int)

rfm["R_score"] = score_high_is_good(-rfm["recency_days"])
rfm["F_score"] = score_high_is_good(rfm["frequency"])
rfm["M_score"] = score_high_is_good(rfm["monetary"])

rfm["RFM_total"] = (
    rfm["R_score"]
    + rfm["F_score"]
    + rfm["M_score"]
)

rfm["RFM_code"] = (
    rfm["R_score"].astype(str)
    + rfm["F_score"].astype(str)
    + rfm["M_score"].astype(str)
)

# --------------------------------------------------
# 5. SAVE DONOR-LEVEL RFM DATA
# --------------------------------------------------

rfm.to_csv(
    OUTPUT_DIR / "fy2027_donor_rfm_scores.csv",
    index=False
)

# --------------------------------------------------
# 6. SUMMARY STATISTICS
# --------------------------------------------------

summary = rfm[
    ["recency_days", "frequency", "monetary"]
].describe(percentiles=[0.25, 0.5, 0.75, 0.9])

summary.to_csv(
    OUTPUT_DIR / "rfm_summary_statistics.csv"
)

print("\nRFM SUMMARY STATISTICS")
print(summary.round(2).to_string())

print("\nRFM SCORE DISTRIBUTIONS")

for col in ["R_score", "F_score", "M_score"]:
    print(f"\n{col}")
    print(rfm[col].value_counts().sort_index().to_string())

# --------------------------------------------------
# 7. RFM HEATMAP
# --------------------------------------------------

heatmap_data = pd.crosstab(
    rfm["R_score"],
    rfm["F_score"]
)

heatmap_data = heatmap_data.reindex(
    index=range(1, 6),
    columns=range(1, 6),
    fill_value=0
)

heatmap_data.to_csv(
    OUTPUT_DIR / "rf_heatmap_counts.csv"
)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(9, 7))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=",d",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={"label": "Number of donors"}
)

plt.title(
    "PBS Utah: Donor Recency vs Frequency",
    fontsize=15,
    weight="bold"
)

plt.xlabel("Frequency Score (5 = More Frequent)")
plt.ylabel("Recency Score (5 = More Recent)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rfm_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 8. RFM SCORE DISTRIBUTION
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, col, title in zip(
    axes,
    ["R_score", "F_score", "M_score"],
    ["Recency", "Frequency", "Monetary"]
):
    counts = (
        rfm[col]
        .value_counts()
        .reindex(range(1, 6), fill_value=0)
        .sort_index()
    )

    sns.barplot(
        x=counts.index,
        y=counts.values,
        ax=ax,
        color="#377eb8"
    )

    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Number of donors")

fig.suptitle(
    "PBS Utah: RFM Score Distributions",
    fontsize=15,
    weight="bold"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rfm_score_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. FINAL VALIDATION
# --------------------------------------------------

assert len(rfm) == len(df)
assert rfm["constituent_id"].is_unique

for col in ["R_score", "F_score", "M_score"]:
    assert rfm[col].between(1, 5).all()

print("\nRFM ANALYSIS COMPLETED SUCCESSFULLY")
print(f"Total donors scored: {len(rfm):,}")
print(f"Output directory: {OUTPUT_DIR}")
