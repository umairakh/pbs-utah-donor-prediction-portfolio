# Predicting High-Value Donors for PBS Utah

**Individual analytics portfolio | Umair Akhtar | University of Utah, MSBA Capstone (Fall 2026)**  
**Tools:** Python, R, SQL-style data joins, pandas, scikit-learn, predictive modeling, RFM analysis, data visualization, Excel

## Project at a glance

**Business question:** With limited staff time, which donors should PBS Utah prioritize for personalized fundraising outreach?

PBS Utah faces an estimated **$2 million annual funding gap**. Its Major Gifts team cannot manually research every constituent, even though historical payments, membership, and engagement records can contain signals about future giving. Our three-person capstone team developed a data-driven approach to identifying promising donors, with particular attention to **potential $1,000+ donors**. My individual work focused on donor behavior analysis, predictive modeling, evaluation, and practical prioritization tools.

> Predictions support staff judgment and donor relationships. They do not replace them.

## Key outcomes

| Result | What it means |
|---|---|
| **9 source files examined** | Giving, constituent, campaign, membership, and engagement information were analyzed across the capstone workflow. |
| **144,670 donors ranked for FY2027** | The model scoring workflow produced a broad prospect pool for prioritization. |
| **Top 100 historical holdout: $186,714 captured** | Compared with **$154,091** for the selected deterministic prior-year-giving baseline (**21.2% more**). |
| **Top 500 historical holdout: $466,416 captured** | Compared with **$446,082** for the baseline (**4.6% more**). |
| **6 RFM donor segments** | Added an interpretable view of recency, frequency, and monetary value to support tailored outreach. |

These are **historical giving captured by each ranking**, not incremental donations caused by outreach. The Top 100 baseline uses the deterministic tie-breaking method selected for the final presentation; ties can affect Top-N comparisons.

## Business problem and objective

Donor information was spread across systems and tables, making it difficult to identify high-potential prospects efficiently. The project aimed to build a reproducible workflow to understand donor patterns, identify signals related to future contributions, rank constituents by expected future giving, flag potential $1,000+ giving opportunities, and evaluate rankings against historical outcomes and a transparent baseline.

The $1,000 threshold is a major-donor prospecting use case. It does not mean every model was trained only on donors already giving $1,000 or more.

## Data and exploratory analysis

The capstone analysis examined nine **synthetic capstone source files**:

| Source | Analytical role |
|---|---|
| `constituents_w_memberships.csv` | Constituent characteristics and membership indicators |
| `unite_payments.csv` | Transaction-level donation history |
| `team_approach_legacy_payments.csv` | Legacy giving history |
| `soft_credits.csv` | Additional credited giving relationships |
| `campaign_codes.csv` | Campaign and marketing definitions |
| `campaign_members.csv` | Campaign participation and response history |
| `passport_viewing.csv` | Content-viewing engagement |
| `cultivation.csv` | Cultivation and outreach history |
| `officer_portfolios.csv` | Fundraising officer portfolio context |

My EDA examined table relationships, missingness, duplicates, gift size and frequency, retention, and potential predictive features. The source analysis reported **1,722,698 UNITE payment records across 71,643 donors**; positive payments were right-skewed, with a **$6 median** and **$11.66 mean**. These characteristics motivated careful donor-level aggregation and ranking-focused evaluation. The data are synthetic and do not represent actual current PBS Utah donor records or schema. The repository does not include source tables or donor-level prospect exports.

## My approach

1. **Prepare donor history:** reconcile identifiers, examine data quality, define fiscal-year outcomes, and aggregate records at an appropriate donor-year grain.
2. **Engineer predictive features:** derive historical giving, frequency, recency, and other signals available before the prediction year; avoid using future information.
3. **Train and compare models:** the workflow includes direct regression and a two-stage expected-giving approach. The two-stage model estimates probability of giving and amount conditional on giving; expected giving is the product of those estimates.
4. **Evaluate rankings:** compare historical Top-N actual giving against prior-year giving, while considering skew, large gifts, and deterministic tie handling.
5. **Score FY2027 and segment:** prepare a scoring population, generate ranked prospects, identify potential major-donor opportunities, and use six RFM segments to add interpretable activity context.

The modeling notebook documents a **direct HistGradientBoostingRegressor** selected on FY2024–FY2025 chronological validation. The separate FY2026 presentation comparison uses a **two-stage expected-giving model** and the selected deterministic baseline methodology. These are distinct analytical artifacts and should not be conflated. The FY2026 figures above are the final presentation figures specified for this portfolio.

## My individual contribution

This portfolio highlights my work within the three-person capstone team, with Asmita Bhandari and Manish Tamang. My contributions included:

- Donor-focused exploratory analysis of data quality, transaction distributions, retention, and candidate predictive features.
- Development and refinement of donor-level modeling and feature-engineering workflows.
- Model training, comparison, and evaluation with a focus on ranking and major-donor use cases.
- FY2026 historical holdout comparison using the selected deterministic prior-year baseline and investigation of ranking sensitivity.
- FY2027 donor scoring and prioritization, RFM segmentation, and analysis of potential $1,000+ prospects.
- Development of Python workflows that produce client-facing workbook/dashboard deliverables and segment summaries.
- Translation of technical findings into practical fundraising recommendations.

The business problem statement and capstone deliverables were team efforts. This portfolio does not claim sole authorship of all group work.

## Challenges and lessons

**Multiple sources and data grains.** Constituent, payment, campaign, and engagement tables represent different entities and periods. Join keys, aggregation, and donor-year definitions needed careful thought to avoid double counting.

**Sparse and skewed outcomes.** Many donor-years have no giving, ordinary gifts are small, and a few large gifts can dominate totals. Overall error metrics alone do not capture the usefulness of a prospect ranking.

**Historical validation and ties.** Performance can change across fiscal years, and tied baseline scores can change Top-N membership. The final comparison uses the deterministic tie method selected for the presentation and is reported as historical giving captured.

**Business usability.** Model scores needed to become a ranked list, interpretable segments, and a workbook/dashboard that a nontechnical fundraising team could review.

This project strengthened my skills in real-world data preparation, leakage-aware feature engineering, reproducible machine-learning workflows, business-relevant benchmarking, interpreting uncertainty, and communicating technical findings to decision-makers.

## Business value and limitations

The workflow offers a repeatable way to prioritize donor research and outreach, especially when staff capacity is limited. It can help identify promising prospects, explore potential $1,000+ giving opportunities, and tailor follow-up using donor history. Fundraising staff should make final contact decisions using relationship context and professional judgment.

Historical giving captured is **not causal evidence** of increased revenue. Predictions are uncertain, especially for rare large gifts; models need later-year validation and refresh as data changes. The capstone sources were synthetic. This public portfolio excludes source datasets, donor identifiers, and private prospect lists.

## Repository guide

| Artifact | Link | Purpose |
|---|---|---|
| Individual modeling notebook | [`PBS_Utah_Donor_Modeling_Notebook.ipynb`](PBS_Utah_Donor_Modeling_Notebook.ipynb) | Model training/evaluation, comparisons, interpretation, and limitations. |
| EDA report | [`PBS Utah_ Exploratory Data Analysis of Donor Giving Behavior.html`](PBS%20Utah_%20Exploratory%20Data%20Analysis%20of%20Donor%20Giving%20Behavior.html) | Data inventory, quality checks, giving distributions, retention, visualizations, and interpretation. |
| Business Problem Statement | [`Business Problem Statement (PBS Utah).docx`](Business%20Problem%20Statement%20%28PBS%20Utah%29.docx) | Sponsor challenge, objective, scope, and success measures. |
| Modeling scripts | [`Individual Modelling/`](Individual%20Modelling/) | Feature building, model training, validation, FY2027 scoring, RFM, and client workbook workflow. |
| Script guide | [`Individual Modelling/README.md`](Individual%20Modelling/README.md) | Script purposes, inputs, outputs, and execution order. |
| Dependencies | [`requirements.txt`](requirements.txt) | Python package requirements for the scripts. |

### Main modeling scripts

| Script | Role in workflow |
|---|---|
| `build_regression_target_panel.py` | Build historical donor-year targets from prepared inputs. |
| `build_regression_features.py` | Construct donor-year features from historical records. |
| `train_regression_models.py` | Train and compare candidate models. |
| `tune_regression_models.py` | Compare model configurations using historical validation. |
| `evaluate_final_holdout.py` | Evaluate FY2026 historical ranking performance. |
| `build_fy2027_scoring_dataset.py` | Prepare the FY2027 scoring population. |
| `train_fy2027_model.py` | Generate FY2027 expected-giving scores and rankings. |
| `01_rfm_analysis.py`–`10_build_final_client_workbook.py` | RFM activity, segmentation, major-donor evaluation, comparisons, and workbook/dashboard construction. |

The scripts require authorized input data and intermediate files that are intentionally absent from this public repository. Historical script versions and workflow-specific dependencies are described in the script guide.

## Reproducibility and data handling

The portfolio contains code and analytical documentation, not the nine source datasets, constituent-level records, rankings, or final client workbook. Reproducing the workflow requires the appropriate synthetic capstone inputs and local data paths. The EDA report was produced with R/Quarto; modeling uses Python. Install the Python dependencies with `python -m pip install -r requirements.txt`. Review notebook and report outputs before publication; this portfolio excludes donor-level outputs and confidential prospect information.

## What I learned

This project connected statistical modeling to a concrete operational decision: which prospects should a fundraising team research first? I learned that data preparation, leakage prevention, time-aware validation, and a fair baseline matter as much as choosing an algorithm. I also learned how to reason about skewed outcomes and outliers, investigate tie sensitivity, explain uncertainty, and build deliverables that business stakeholders can use. I now evaluate analytics by decision usefulness as well as technical performance.

---

**Project:** PBS Utah Donor Prediction · University of Utah MSBA Capstone · Fall 2026  
**Individual portfolio:** Umair Akhtar  
**Group collaborators:** Asmita Bhandari and Manish Tamang

