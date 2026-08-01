# Graduation Prediction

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

