
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Locate project files
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
SOURCE_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

input_file = SOURCE_DIR / "fy2026_donor_rankings.csv"

if not input_file.exists():
    raise FileNotFoundError(
        f"Cannot find {input_file}\n"
        "Check that the FY2026 rankings file exists."
    )

# --------------------------------------------------
# 2. Load historical test results
# --------------------------------------------------

df = pd.read_csv(input_file)

required_columns = [
    "constituent_id",
    "predicted_expected_giving",
    "actual_fy2026_giving",
    "prior_year_total",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["constituent_id"].duplicated().any():
    raise ValueError("Duplicate constituent IDs found.")

for col in required_columns[1:]:
    df[col] = pd.to_numeric(df[col], errors="raise")

if df[required_columns[1:]].isna().any().any():
    raise ValueError("Missing prediction or giving values found.")

print("\nPBS UTAH — MAJOR DONOR VALIDATION")
print("=" * 65)
print(f"Total donors: {len(df):,}")

# --------------------------------------------------
# 3. Define giving levels
# --------------------------------------------------

giving_levels = [
    1200,
    2000,
    5000,
    10000,
    15000,
]

top_n_values = [100, 500, 1000, 5000]

methods = {
    "Predictive Model": "predicted_expected_giving",
    "Prior-Year Giving": "prior_year_total",
}

# --------------------------------------------------
# 4. Evaluate ranking performance
# --------------------------------------------------

results = []
prevalence_rows = []

for threshold in giving_levels:

    actual_major = df["actual_fy2026_giving"] >= threshold

    total_major = int(actual_major.sum())
    total_donors = len(df)

    base_rate = total_major / total_donors

    prevalence_rows.append({
        "giving_threshold": threshold,
        "qualifying_donors": total_major,
        "total_donors": total_donors,
        "qualifying_share_pct": base_rate * 100,
    })

    print(f"\nGIVING LEVEL: ${threshold:,}+")
    print("-" * 65)
    print(f"Actual qualifying donors: {total_major:,}")
    print(f"Share of all donors: {base_rate * 100:.4f}%")

    for method_name, ranking_column in methods.items():

        ranked = df.sort_values(
            by=[ranking_column, "constituent_id"],
            ascending=[False, True],
            kind="stable",
        )

        for top_n in top_n_values:

            selected = ranked.head(top_n)
            selected_count = len(selected)

            identified = int(
                (selected["actual_fy2026_giving"] >= threshold).sum()
            )

            precision = (
                identified / selected_count
                if selected_count else 0
            )

            recall = (
                identified / total_major
                if total_major else 0
            )

            lift = (
                precision / base_rate
                if base_rate > 0 else 0
            )

            results.append({
                "giving_threshold": threshold,
                "method": method_name,
                "top_n": top_n,
                "qualifying_donors_found": identified,
                "total_qualifying_donors": total_major,
                "precision_pct": precision * 100,
                "recall_pct": recall * 100,
                "lift_vs_random": lift,
            })

            print(
                f"{method_name:20s} | "
                f"Top {top_n:5,d} | "
                f"Found {identified:4,d} | "
                f"Recall {recall * 100:6.2f}% | "
                f"Lift {lift:7.1f}x"
            )

# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)
prevalence_df = pd.DataFrame(prevalence_rows)

results_file = OUTPUT_DIR / "major_donor_validation.csv"
prevalence_file = OUTPUT_DIR / "major_donor_prevalence.csv"

results_df.to_csv(results_file, index=False)
prevalence_df.to_csv(prevalence_file, index=False)

# --------------------------------------------------
# 6. Show key comparison
# --------------------------------------------------

print("\n" + "=" * 65)
print("KEY COMPARISON: TOP 500 DONORS")
print("=" * 65)

comparison = results_df[
    results_df["top_n"] == 500
][[
    "giving_threshold",
    "method",
    "qualifying_donors_found",
    "recall_pct",
    "lift_vs_random",
]]

print(comparison.to_string(index=False))

print("\nFILES SAVED:")
print(results_file)
print(prevalence_file)

print("\nVALIDATION COMPLETE")
