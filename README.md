# Pump.fun Graduation Prediction

**Early prediction of Pump.fun token graduation from first-30-minute on-chain microstructure features.**

This repository contains a complete capstone project that asks whether a Solana Pump.fun token's eventual "graduation" — completing its bonding curve and migrating to a Raydium/AMM liquidity pool — can be predicted from signals observable within the **first 30 minutes** of the token's life. It bundles the primary on-chain training dataset (32,000 token launches extracted from the Solana blockchain via Dune Analytics), an exploratory-analysis and modelling notebook, and full reproducibility material. Because graduation is rare (**1.82%** base rate), the work is framed as a highly imbalanced binary-classification and surveillance problem, with **precision** as the primary evaluation metric.

## Academic context

- **Course:** QM640 — Data Analytics Capstone
- **Institution:** Walsh College
- **Program:** M.Sc. in Artificial Intelligence / Machine Learning
- **Term:** Term 3, 2026
- **Author:** Tomás Delcarlo

## Research questions

- **RQ1 — Predictability vs. baseline.** Can token graduation be predicted from first-30-minute market activity better than a simple baseline?
- **RQ2 — Model choice.** Does XGBoost outperform a logistic-regression baseline?
- **RQ3 — Resampling.** Does SMOTE oversampling improve detection of graduating tokens?
- **RQ4 — Threshold.** Does tuning the classification threshold improve precision over the default 0.50?

**Why precision is the primary metric.** With a 1.82% base rate, accuracy is uninformative — a model that predicts "never graduates" is ~98.18% accurate while catching nothing. In the surveillance use case a **false positive is the costly error** (flagging a token that never graduates), so the study optimizes and reports precision first, with recall and F1 reported alongside for context.

## What the notebook does

The notebook `notebooks/Machine_Learning_Approach_to_Microstructure_Signals.ipynb` implements the pipeline below. Every figure quoted here is read directly from the notebook's executed outputs.

**1. Data loading.** Loads the Dune-extracted Parquet file (`data/pumpfun_training_dataset.parquet`) → shape **(32,000, 17)**.

**2. Data-quality checks.** Confirms **0 missing values** and **0 duplicate rows / duplicate `mint` identifiers**.

**3. Exploratory data analysis.**
- Graduation base rate: **583 / 32,000 = 1.82%** (31,417 non-graduated), establishing severe class imbalance.
- Temporal patterns: launches by **hour of day (UTC)** and **day of week**.
- Early market dynamics and trading activity: distributions of trades, volume, and buyers in the first 30 minutes (heavy right skew; median `n_trades_30min` ≈ 26, with log scales used for readability).
- Volume distribution, **unique buyers vs. volume**, **buyer participation vs. trade repetition**, **whale participation**, and **wallet concentration** (`top1_wallet_pct_30min`). Graduated tokens consistently show more trades, broader unique-buyer participation, and larger individual buys.

**4. Outlier detection.** IQR rule on `volume_first_30min` flags **4,809 observations (15.03%)** as statistical outliers. These are **deliberately retained** — they represent the genuine long tail of crypto market activity rather than data errors.

**5. Feature engineering.** Starting from the 30-minute predictors, the notebook drops the identifier (`mint`), the constant `launch_month`, the four 2-hour leakage columns (`*_2h`), and `unique_sellers_30min` (highly correlated with `unique_buyers_30min`). It then derives three ratio features — `buyers_per_trade`, `volume_per_buyer`, and `max_buy_share` — capturing participation, liquidity distribution, and whale-dominance structure. Log-transformed variables (`log_volume`, `log_trades`, `log_buyers`, `log_max_buy`) are created **for EDA visualization only** and are not fed to the models. The final modelling matrix is **32,000 × 12** predictors (9 original + 3 engineered) plus the target.

**6. Train / validation / test split.** A **stratified split into 60% train / 20% validation / 20% test** (19,200 / 6,400 / 6,400 rows), using `train_test_split(stratify=y, random_state=1)` in two stages. The 1.82% class ratio is preserved across all three splits. **This is a random (not temporal) split** — see [Project status](#project-status) for the pending correction.

**7. Modelling and evaluation.** Fits and evaluates a Simple Baseline (`DummyClassifier`), Logistic Regression, and XGBoost; tests SMOTE oversampling on the training set only; performs validation-driven **threshold tuning**; runs **GridSearchCV** hyperparameter optimization for XGBoost; and interprets the final model with **SHAP**. Results are summarized below.

## Results

> All metrics are copied **verbatim** from the notebook's executed output cells — not rounded, reconciled, or reconstructed. **Precision is the primary metric** and every research question is judged against it. RQ1–RQ3 are compared on the **validation set** at the default 0.50 threshold; RQ4 threshold selection is done on the **validation set** and then evaluated on the **held-out test set**. The complete, authoritative figures appear in the [Consolidated model performance summary](#consolidated-model-performance-summary) below.

**RQ1 — Predictability vs. baseline (validation, threshold 0.50).** First-30-minute activity predicts graduation far better than chance.

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Simple Baseline (stratified) | 0.009 | 0.009 | 0.009 | 1 | 115 | 116 |
| Logistic Regression | **0.779** | 0.573 | 0.660 | 67 | 19 | 50 |

**→ RQ1 answer: yes.** Precision rises from the baseline's 0.009 to **0.779** (a **+0.770** gain). First-30-minute microstructure carries a strong, learnable graduation signal.

**RQ2 — XGBoost vs. Logistic Regression (validation, threshold 0.50).** XGBoost improves on the linear baseline.

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.779 | 0.573 | 0.660 | 67 | 19 | 50 |
| XGBoost | **0.815** | 0.641 | 0.718 | 75 | 17 | 42 |

**→ RQ2 answer: yes.** XGBoost's precision (**0.815**) exceeds logistic regression's (0.779), a **+0.036** gain, while also improving recall and F1.

**RQ3 — SMOTE (validation, threshold 0.50).** This is a **negative finding**, reported as such: SMOTE raises recall but **lowers precision**, which is the opposite of the study's objective.

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| XGBoost (no SMOTE) | **0.815** | 0.641 | 0.718 | 75 | 17 | 42 |
| XGBoost + SMOTE | 0.591 | 0.778 | 0.672 | 91 | 63 | 26 |

**→ RQ3 answer: no.** SMOTE lifts recall (0.641 → 0.778) but **cuts precision by 0.224** (0.815 → 0.591) as false positives jump from 17 to 63. Because precision is the primary metric, SMOTE was **rejected** for the final model. A result that contradicts the hypothesis is still a result.

**RQ4 — Threshold tuning.** A threshold of **0.98**, selected on the validation set, was then evaluated on the held-out **test set**, where it raises precision by cutting false positives from 15 to 1.

| Dataset | Threshold | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| Validation | Default 0.50 | 0.815 | 0.641 | 0.718 | 75 | 17 | 42 |
| Validation | Tuned 0.98 | **0.939** | 0.530 | 0.678 | 62 | 4 | 55 |
| Test | Default 0.50 | 0.842 | 0.684 | 0.755 | 80 | 15 | 37 |
| Test | Tuned 0.98 | **0.983** | 0.504 | 0.667 | 59 | 1 | 58 |

**→ RQ4 answer: yes.** Raising the threshold to 0.98 improves precision on the test set from 0.842 to **0.983**. **The trade-off is recall:** at this operating point test recall falls from 0.684 to **0.504** — the model catches roughly half as many extra graduates in exchange for near-zero false positives, so the precision figure should not be read in isolation.

**Final model — Hyperparameter-optimized XGBoost (test set).** GridSearchCV (48 configurations × 5-fold CV = 240 fits) selected `max_depth=3, learning_rate=0.03, n_estimators=100, subsample=0.8, colsample_bytree=1.0` (best mean CV precision **0.945**, std 0.048). With a validation-selected threshold of **0.74**, the model on the untouched test set achieves:

| Metric | Value | 95% CI |
|---|---|---|
| **Precision** | **1.000** | [0.933, 1.000] |
| Recall | 0.453 | [0.361, 0.548] |
| F1 | 0.624 | — |

Test confusion matrix: **53 true positives, 0 false positives, 64 false negatives, 6,283 true negatives.** In other words, on the held-out test set every token the final model flagged as a graduate did in fact graduate, at the cost of missing roughly half of all graduates — an intentional precision-over-recall posture for the surveillance use case. The wide recall interval and the modest positive count are consequences of the rare-event setting and are discussed as limitations in the notebook.

**SHAP interpretation.** SHAP values (2,000 observations, 12 predictors) confirm the EDA: early **volume, trade count, and unique-buyer** features dominate the model's decisions, while `launch_hour_utc` and `launch_dayofweek` contribute almost nothing — graduation is driven by token-specific market microstructure, not calendar timing.

### Consolidated model performance summary

The table below is reproduced **verbatim** from the notebook's own consolidated results cell — it is the authoritative record of every model, dataset split, and threshold evaluated in the study. All figures above are drawn from these rows.

| Stage | Dataset | Model | Threshold Type | Threshold | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RQ1 | Validation | Simple Baseline | Default | 0.50 | 0.009 | 0.009 | 0.009 | 1 | 115 | 116 | 6168 |
| RQ1 | Validation | Logistic Regression | Default | 0.50 | 0.779 | 0.573 | 0.660 | 67 | 19 | 50 | 6264 |
| RQ2 | Validation | Logistic Regression | Default | 0.50 | 0.779 | 0.573 | 0.660 | 67 | 19 | 50 | 6264 |
| RQ2 | Validation | XGBoost | Default | 0.50 | 0.815 | 0.641 | 0.718 | 75 | 17 | 42 | 6266 |
| RQ3 | Validation | XGBoost without SMOTE | Default | 0.50 | 0.815 | 0.641 | 0.718 | 75 | 17 | 42 | 6266 |
| RQ3 | Validation | XGBoost with SMOTE | Default | 0.50 | 0.591 | 0.778 | 0.672 | 91 | 63 | 26 | 6220 |
| RQ4 — Threshold Selection | Validation | Untuned XGBoost | Default | 0.50 | 0.815 | 0.641 | 0.718 | 75 | 17 | 42 | 6266 |
| RQ4 — Threshold Selection | Validation | Untuned XGBoost | Tuned | 0.98 | 0.939 | 0.530 | 0.678 | 62 | 4 | 55 | 6279 |
| RQ4 — Preliminary Evaluation | Test | Untuned XGBoost | Default | 0.50 | 0.842 | 0.684 | 0.755 | 80 | 15 | 37 | 6268 |
| RQ4 — Preliminary Evaluation | Test | Untuned XGBoost | Tuned | 0.98 | 0.983 | 0.504 | 0.667 | 59 | 1 | 58 | 6282 |
| Hyperparameter Tuning | Validation | Optimized XGBoost | Default | 0.50 | 0.893 | 0.641 | 0.746 | 75 | 9 | 42 | 6274 |
| Optimized Threshold Selection | Validation | Optimized XGBoost | Default | 0.50 | 0.893 | 0.641 | 0.746 | 75 | 9 | 42 | 6274 |
| Optimized Threshold Selection | Validation | Optimized XGBoost | Tuned | 0.74 | 0.968 | 0.513 | 0.670 | 60 | 2 | 57 | 6281 |
| Final Evaluation | Test | Optimized XGBoost | Default | 0.50 | 0.932 | 0.590 | 0.723 | 69 | 5 | 48 | 6278 |
| Final Evaluation | Test | Optimized XGBoost | Tuned | 0.74 | 1.000 | 0.453 | 0.624 | 53 | 0 | 64 | 6283 |

## Repository structure

```
pumpfun-graduation-prediction/
├── README.md
├── LICENSE                     # MIT
├── requirements.txt            # Python dependencies (from the notebook's imports)
├── .gitignore
├── data/
│   └── pumpfun_training_dataset.parquet   # 32,000 × 17, the published dataset
└── notebooks/
    └── Machine_Learning_Approach_to_Microstructure_Signals.ipynb
```

## Reproducibility

**Python:** 3.10 or newer. The notebook was developed on Google Colab; the exact interpreter version is not recorded in the notebook metadata.

**Key libraries:** pandas, numpy, pyarrow, scikit-learn, XGBoost, imbalanced-learn (SMOTE), SHAP, statsmodels, matplotlib, seaborn. Full list in [`requirements.txt`](requirements.txt).

**How to run:**

```bash
# 1. Clone
git clone https://github.com/tomdelcarlo-lgtm/pumpfun-graduation-prediction.git
cd pumpfun-graduation-prediction

# 2. Install dependencies (a virtual environment is recommended)
pip install -r requirements.txt

# 3. Launch the notebook FROM THE REPOSITORY ROOT
#    (the data path in the notebook is relative: data/pumpfun_training_dataset.parquet)
jupyter notebook notebooks/Machine_Learning_Approach_to_Microstructure_Signals.ipynb
```

The notebook is committed **with its executed outputs intact**, so all figures and tables are viewable on GitHub without re-running it.

---

## Dataset overview

- **32,000** Pump.fun token launches from **January 2025**.
- **583** graduation events → **1.82%** base rate (highly imbalanced binary classification).
- **17 columns**: 10 model predictors (8 first-30-minute microstructure features + 2 launch-timing features), 4 later (2-hour) features excluded from this study, 1 target, 1 identifier, and 1 metadata field.
- No missing values in any column.
- One row per token; `mint` is unique across all 32,000 rows.

**Target:** `graduated` ∈ {0, 1} — `1` if the token reached the ~$69K graduation threshold, else `0`.

## Data source

The data is **primary on-chain data** extracted directly from the **Solana blockchain via [Dune Analytics](https://dune.com/) using custom SQL queries**. Trade-level events were aggregated per token into the microstructure features described below.

This is **not** a curated or third-party benchmark dataset, and **no Kaggle data was used**. All features were engineered from raw blockchain transactions specifically for this study.

## Data dictionary

**The model uses 10 predictors: 8 first-30-minute microstructure features plus 2 launch-timing features.** The remaining 7 columns document the file in full but are not model inputs (1 target, 1 identifier, 1 metadata field, and 4 two-hour features excluded from this study).

The 17 columns, their types, and their role in the study. Types and value ranges were read directly from the Parquet file (`df.dtypes`), not assumed.

| Column | Type | Role | Description |
|--------|------|------|-------------|
| `volume_first_30min` | float64 | **Predictor (30-min)** | Total trading volume during the first 30 minutes after launch. |
| `n_trades_30min` | int64 | **Predictor (30-min)** | Number of trades executed in the first 30 minutes. |
| `unique_buyers_30min` | int64 | **Predictor (30-min)** | Count of distinct buyer wallets in the first 30 minutes. |
| `unique_sellers_30min` | int64 | **Predictor (30-min)** | Count of distinct seller wallets in the first 30 minutes. |
| `buy_sell_ratio_30min` | float64 | **Predictor (30-min)** | Ratio of buy-side to sell-side activity in the first 30 minutes (buy pressure). |
| `max_single_buy_30min` | float64 | **Predictor (30-min)** | Largest single buy observed in the first 30 minutes. |
| `avg_trade_size_30min` | float64 | **Predictor (30-min)** | Average trade size (volume per trade) during the first 30 minutes. |
| `top1_wallet_pct_30min` | float64 | **Predictor (30-min)** | Share of activity held by the single most active wallet in the first 30 minutes (holder concentration, 0–1). |
| `launch_hour_utc` | int64 | **Predictor (launch timing)** | Hour of day (UTC, 0–23) at which the token launched. Known at t=0, so no look-ahead leakage. |
| `launch_dayofweek` | int64 | **Predictor (launch timing)** | Day of week at launch (0 = Monday … 6 = Sunday). Known at t=0, so no look-ahead leakage. |
| `graduated` | int64 | **Target** | Binary label: `1` if the token reached the ~$69K graduation threshold, else `0`. Base rate 1.82%. |
| `mint` | string (object) | **Identifier** | Token mint address on Solana — unique coin identifier, one per row. Never used as a predictor. |
| `launch_month` | int64 | **Metadata** | Calendar month of launch. Never a predictor; used only to separate the training month (January 2025) from out-of-sample validation (February 2025). Constant (`1` = January) in this file. |
| `volume_2h` | float64 | **Not used in this study** | Total trading volume over the first 2 hours. |
| `unique_buyers_2h` | int64 | **Not used in this study** | Distinct buyer wallets over the first 2 hours. |
| `buy_sell_ratio_2h` | float64 | **Not used in this study** | Buy/sell activity ratio over the first 2 hours. |
| `top1_wallet_pct_2h` | float64 | **Not used in this study** | Top-wallet concentration over the first 2 hours (0–1). |

**Roles at a glance:**

- **Predictors — 30-minute microstructure (8):** `volume_first_30min`, `n_trades_30min`, `unique_buyers_30min`, `unique_sellers_30min`, `buy_sell_ratio_30min`, `max_single_buy_30min`, `avg_trade_size_30min`, `top1_wallet_pct_30min`
- **Predictors — launch timing (2):** `launch_hour_utc`, `launch_dayofweek`
- **Target (1):** `graduated`
- **Identifier (1):** `mint`
- **Metadata (1):** `launch_month`
- **Not used in this study (4):** `volume_2h`, `unique_buyers_2h`, `buy_sell_ratio_2h`, `top1_wallet_pct_2h`

> **Why the 2-hour features are excluded.** The study is restricted to the 30-minute observation window, so no feature computed beyond that window enters the model. This rules out look-ahead leakage by construction. The four `*_2h` columns are retained in the file only for transparency and reproducibility.
>
> **Note on modelling predictors.** The dataset ships 10 candidate predictors. The notebook's modelling matrix uses 12 features because it drops `unique_sellers_30min` (correlated with `unique_buyers_30min`) and adds three engineered ratios (`buyers_per_trade`, `volume_per_buyer`, `max_buy_share`). See [What the notebook does](#what-the-notebook-does).

## How to load

```python
import pandas as pd
df = pd.read_parquet("data/pumpfun_training_dataset.parquet")
```

```python
# quick sanity check
print(df.shape)                    # (32000, 17)
print(df["graduated"].mean())      # ~0.0182
```

## Project status

This section documents the honest current state of the work, including a known pending correction.

- **Modelling is implemented and executed.** The notebook contains fitted and evaluated models for all four research questions (Simple Baseline, Logistic Regression, XGBoost, a SMOTE experiment, threshold tuning, GridSearchCV hyperparameter optimization, and SHAP interpretation), with the metrics reported in [Results](#results).
- **⚠️ Known pending correction — random vs. temporal split.** The train/validation/test split in the current notebook is a **stratified _random_ split** (`train_test_split(stratify=y, random_state=1)`, 60/20/20). The approved study design calls for a **temporally ordered split** (train on earlier launches, test on later ones) to prevent look-ahead bias. Until that change is made, the reported test metrics should be read as **optimistic** relative to a true forward-looking deployment scenario. Re-running the pipeline under a temporal split is the primary outstanding task.
- **Single-month scope.** All 32,000 tokens are from January 2025 (`launch_month` is constant). Out-of-sample validation on a later month (e.g. February 2025) is planned but not yet in this repository.

## Citation / context

This dataset and project were produced for the **QM640 Data Analytics Capstone** at **Walsh College**.

**Author:** Tomás Delcarlo

If you use this dataset, please cite it as:

> Delcarlo, T. (2025). *Pump.fun Graduation Prediction: Early prediction of token graduation from first-30-minute on-chain microstructure features.* QM640 Data Analytics Capstone, Walsh College.

## License

Released under the [MIT License](LICENSE).
