
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"

rfm = pd.read_csv(
    OUTPUT / "fy2027_donor_rfm_scores.csv",
    low_memory=False
)

# Define recency-based donor activity groups.
def activity_group(days):
    if days <= 365:
        return "Active: 0-1 year"
    elif days <= 730:
        return "Recent: 1-2 years"
    elif days <= 1825:
        return "Lapsed: 2-5 years"
    else:
        return "Long-lapsed: 5+ years"

rfm["activity_group"] = rfm["recency_days"].apply(activity_group)

group_order = [
    "Active: 0-1 year",
    "Recent: 1-2 years",
    "Lapsed: 2-5 years",
    "Long-lapsed: 5+ years"
]

summary = (
    rfm.groupby("activity_group")
    .agg(
        donors=("constituent_id", "count"),
        historical_giving=("monetary", "sum"),
        median_lifetime_giving=("monetary", "median"),
        median_gift_count=("frequency", "median")
    )
    .reindex(group_order)
    .reset_index()
)

summary["donor_share_pct"] = (
    100 * summary["donors"] / summary["donors"].sum()
)

summary["giving_share_pct"] = (
    100 * summary["historical_giving"]
    / summary["historical_giving"].sum()
)

summary.to_csv(
    OUTPUT / "donor_activity_summary.csv",
    index=False
)

rfm.to_csv(
    OUTPUT / "fy2027_donor_rfm_with_activity.csv",
    index=False
)

print("\nDONOR ACTIVITY SUMMARY")
print(summary.round(2).to_string(index=False))

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    data=summary,
    x="activity_group",
    y="donors",
    color="#377eb8",
    ax=ax
)

ax.set_title(
    "PBS Utah: Donors by Time Since Last Gift",
    fontsize=14,
    weight="bold"
)
ax.set_xlabel("")
ax.set_ylabel("Number of donors")
ax.tick_params(axis="x", rotation=15)

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f", padding=3)

plt.tight_layout()
plt.savefig(
    OUTPUT / "donor_activity_distribution.png",
    dpi=300
)
plt.close()

print("\nACTIVITY ANALYSIS COMPLETED")
