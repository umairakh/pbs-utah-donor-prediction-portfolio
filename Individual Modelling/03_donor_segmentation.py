
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"

df = pd.read_csv(
    OUTPUT / "fy2027_donor_rfm_with_activity.csv",
    low_memory=False
)

def assign_segment(row):
    r = row["R_score"]
    f = row["F_score"]
    m = row["M_score"]
    days = row["recency_days"]

    # Prioritize actual recency before lifetime value.
    if days > 1825:
        return "Long-Lapsed Donors"

    if days > 730:
        if m >= 4 or f >= 4:
            return "High-Value At Risk"
        return "Lapsed Supporters"

    if days > 365:
        if m >= 4 or f >= 4:
            return "High-Value At Risk"
        return "Recent Supporters"

    # Donors active within the last year.
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"

    if f >= 4 or m >= 4:
        return "Loyal Supporters"

    return "Recent Supporters"

df["donor_segment"] = df.apply(assign_segment, axis=1)

segment_summary = (
    df.groupby("donor_segment")
    .agg(
        donors=("constituent_id", "count"),
        historical_giving=("monetary", "sum"),
        median_recency_days=("recency_days", "median"),
        median_gift_count=("frequency", "median"),
        median_lifetime_giving=("monetary", "median"),
        avg_rfm_total=("RFM_total", "mean")
    )
    .reset_index()
)

segment_summary["donor_share_pct"] = (
    segment_summary["donors"] / len(df) * 100
)

segment_summary["historical_giving_share_pct"] = (
    segment_summary["historical_giving"]
    / segment_summary["historical_giving"].sum() * 100
)

segment_summary = segment_summary.sort_values(
    "donors", ascending=False
)

df.to_csv(
    OUTPUT / "fy2027_donor_segments.csv",
    index=False
)

segment_summary.to_csv(
    OUTPUT / "donor_segment_summary.csv",
    index=False
)

print("\nPBS UTAH DONOR SEGMENTATION")
print(segment_summary.round(2).to_string(index=False))

print("\nVALIDATION")
print("Total donors:", len(df))
print("Assigned donors:", segment_summary["donors"].sum())
print("Missing segments:", df["donor_segment"].isna().sum())

assert segment_summary["donors"].sum() == len(df)
assert df["donor_segment"].notna().all()

print("\nSEGMENTATION COMPLETED SUCCESSFULLY")
