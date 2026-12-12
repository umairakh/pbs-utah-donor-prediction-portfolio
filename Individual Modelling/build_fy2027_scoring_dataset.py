import importlib.util
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "individual_modeling" / "outputs"
CUTOFF = pd.Timestamp("2026-06-30")
SCORING_FY = 2027

def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "individual_modeling" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

target_module = load_module("target_builder", "build_regression_target_panel.py")
feature_module = load_module("feature_builder", "build_regression_features.py")

valid_donors_df = target_module.load_valid_individual_donors(ROOT)
valid_ids = set(valid_donors_df["constituent_id"].astype(str))

gift_history, annual_totals = feature_module.build_clean_gift_history(
    ROOT, valid_ids
)

# Do not use transactions beyond the FY2026 closing date.
gift_history = gift_history[
    gift_history["gift_date"] <= CUTOFF
].copy()

# Rebuild annual totals from the cutoff-filtered gift history.
annual_totals = (
    gift_history.groupby(["constituent_id", "fiscal_year"], as_index=False)
    .agg(
        target_total=("payment_amount", "sum"),
        gift_count=("payment_amount", "size"),
        max_gift=("payment_amount", "max"),
        first_gift_date=("gift_date", "min"),
        last_gift_date=("gift_date", "max"),
    )
)

# Eligibility requires positive historical giving before FY2027.
eligible_ids = set(
    annual_totals.loc[
        (annual_totals["fiscal_year"] < SCORING_FY)
        & (annual_totals["target_total"] > 0),
        "constituent_id"
    ]
)

eligible_ids = sorted(eligible_ids & valid_ids)

panel = pd.DataFrame({
    "constituent_id": eligible_ids,
    "prediction_fy": SCORING_FY,
    "eligible": True,
    "target_total": float("nan"),
})

# Existing feature builder uses the historical target-panel structure.
scoring = feature_module.build_feature_panel(panel, annual_totals)

# The target is unknown for future scoring.
scoring["target_total"] = float("nan")

assert scoring["constituent_id"].is_unique
assert scoring["prediction_fy"].eq(2027).all()
assert scoring["target_total"].isna().all()

OUTPUT.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT / "fy2027_scoring_dataset.csv"
scoring.to_csv(output_path, index=False)

print(f"ELIGIBLE_FY2027_DONORS={len(scoring):,}")
print(f"SCORING_DATASET_SHAPE={scoring.shape}")
print(f"UNKNOWN_TARGET_COUNT={scoring['target_total'].isna().sum():,}")
print(f"SCORING_DATASET_PATH={output_path}")
