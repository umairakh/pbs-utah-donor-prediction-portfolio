# Individual modeling scripts

All scripts are run from the repository root and read/write project-specific inputs under `Individual Modelling/outputs/`. Those donor-level inputs and outputs are excluded from the public repository. Reproduction requires authorized source files and correct local paths.

## Workflow order

| Script | Purpose | Inputs and outputs | Dependencies |
|---|---|---|---|
| `build_regression_target_panel.py` | Build fiscal-year donor target panel. | Prepared historical payment inputs → target-panel CSV. | pandas, NumPy; source tables. |
| `build_regression_features.py` | Create historical donor-year model features. | Target panel and prepared historical data → feature dataset and quality reports. | pandas, NumPy; target panel. |
| `train_regression_models.py` | Train candidate models and run chronological validation. | Regression modeling dataset → metrics/reports. | pandas, NumPy, scikit-learn. |
| `tune_regression_models.py` | Compare hyperparameter configurations. | Regression modeling dataset → tuning metrics/configuration outputs. | pandas, NumPy, scikit-learn; training utilities. |
| `evaluate_final_holdout.py` | Evaluate FY2026 ranked giving against baseline. | Modeling dataset and selected configuration → holdout metrics/report and donor rankings. | pandas, NumPy, scikit-learn; training module. |
| `build_fy2027_scoring_dataset.py` | Prepare future-year feature population. | Historical donor features → FY2027 scoring dataset. | pandas, NumPy; feature-building workflow. |
| `train_fy2027_model.py` | Score and rank FY2027 donors with a two-stage expected-giving model. | Training and scoring datasets → rankings and upgrade-candidate outputs. | pandas, NumPy, scikit-learn; `train_regression_models.py`. |
| `01_rfm_analysis.py` | Build recency, frequency, monetary measures. | Giving and model ranking data → RFM dataset/summaries. | pandas, NumPy. |
| `02_donor_activity_analysis.py` | Summarize donor activity status. | RFM donor history → activity summaries/plots. | pandas, NumPy, Matplotlib. |
| `03_donor_segmentation.py` | Assign six interpretable donor segments. | RFM scores and activity → segment assignments and summary. | pandas. |
| `04_compare_rfm_vs_model.py` | Compare RFM and model rankings historically. | Model and RFM validation data → comparison tables/plot. | pandas, NumPy, Matplotlib. |
| `05_build_client_deliverable.py` | Prepare a client-facing prioritization workbook. | Ranked donors and segment summaries → Excel deliverable. | pandas, openpyxl. |
| `06_major_donor_validation.py` | Validate potential major-donor ranking. | Historical donor-level predictions/targets → validation metrics. | pandas, NumPy, scikit-learn. |
| `07_major_donor_classifier.py` | Train/evaluate major-donor classification. | Historical donor-year features and labels → classifier results. | pandas, NumPy, scikit-learn. |
| `08_calibrate_major_donor_probabilities.py` | Calibrate major-donor probability outputs. | Classifier predictions and observed outcomes → calibration summaries. | pandas, NumPy, scikit-learn. |
| `09_validate_probability_consistency.py` | Check consistency of probability outputs. | Model prediction files → consistency metrics and comparisons. | pandas, NumPy. |
| `10_build_final_client_workbook.py` | Assemble final workbook/dashboard deliverable. | Ranked prospects, segments, and recommendations → Excel workbook. | pandas, openpyxl. |

## Historical version

`evaluate_final_holdout.pre_upgrade_metrics.py` is an earlier version of the holdout evaluator retained for project traceability. The current workflow uses `evaluate_final_holdout.py`; the earlier version is not a required execution step.

The script inventory is descriptive of this folder. Some steps depend on intermediate files generated outside the individual scripts; follow their configured paths and inspect each script's argument and path definitions before execution. No donor-level generated outputs should be committed.
