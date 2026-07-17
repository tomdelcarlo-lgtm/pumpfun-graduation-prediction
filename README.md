# Pump.fun Graduation Prediction

**Early prediction of Pump.fun token graduation from first-30-minute on-chain microstructure features.**

This repository hosts the training dataset used in the QM640 Data Analytics Capstone (Walsh College). The task is to predict — using only signals observable within the first 30 minutes of a token's life — whether a Pump.fun token will eventually "graduate" (i.e., complete its bonding curve and migrate to a Raydium/AMM liquidity pool).

## Dataset overview

- **32,000** Pump.fun token launches from **January 2025**.
- **583** graduation events → **1.82%** base rate (highly imbalanced binary classification).
- **17 columns**: 8 early (30-minute) predictors, 4 later (2-hour) features not used in the study, 3 launch-time context fields, 1 metadata identifier, and 1 binary target.
- No missing values in any column.
- One row per token; `mint` is unique across all 32,000 rows.

**Target:** `graduated` ∈ {0, 1}.

## Data source

The data is **primary on-chain data** extracted directly from the **Solana blockchain via [Dune Analytics](https://dune.com/) using custom SQL queries**. Trade-level events were aggregated per token into the microstructure features described below.

This is **not** a curated or third-party benchmark dataset, and **no Kaggle data was used**. All features were engineered from raw blockchain transactions specifically for this study.

## Data dictionary

The 17 columns, their types, and their role. Types and value ranges were read directly from the Parquet file (`df.dtypes`), not assumed.

| Column | Type | Role | Description |
|--------|------|------|-------------|
| `mint` | string (object) | **Metadata** | Token mint address on Solana (unique identifier, one per row). Not a predictor. |
| `graduated` | int64 | **Target** | Binary label: `1` if the token graduated (bonding curve completed → migrated to AMM), else `0`. Base rate 1.82%. |
| `volume_first_30min` | float64 | **Predictor (30 min)** | Total trading volume during the first 30 minutes after launch. |
| `n_trades_30min` | int64 | **Predictor (30 min)** | Number of trades executed in the first 30 minutes. |
| `unique_buyers_30min` | int64 | **Predictor (30 min)** | Count of distinct buyer wallets in the first 30 minutes. |
| `unique_sellers_30min` | int64 | **Predictor (30 min)** | Count of distinct seller wallets in the first 30 minutes. |
| `buy_sell_ratio_30min` | float64 | **Predictor (30 min)** | Ratio of buy-side to sell-side activity in the first 30 minutes (buy pressure). |
| `avg_trade_size_30min` | float64 | **Predictor (30 min)** | Average trade size (volume per trade) during the first 30 minutes. |
| `max_single_buy_30min` | float64 | **Predictor (30 min)** | Largest single buy observed in the first 30 minutes. |
| `top1_wallet_pct_30min` | float64 | **Predictor (30 min)** | Share of activity held by the single most active wallet in the first 30 minutes (holder concentration, 0–1). |
| `volume_2h` | float64 | **Feature (2 h) — not used** | Total trading volume over the first 2 hours. Excluded from the 30-minute study to avoid look-ahead leakage. |
| `unique_buyers_2h` | int64 | **Feature (2 h) — not used** | Distinct buyer wallets over the first 2 hours. Excluded from the study. |
| `buy_sell_ratio_2h` | float64 | **Feature (2 h) — not used** | Buy/sell activity ratio over the first 2 hours. Excluded from the study. |
| `top1_wallet_pct_2h` | float64 | **Feature (2 h) — not used** | Top-wallet concentration over the first 2 hours (0–1). Excluded from the study. |
| `launch_hour_utc` | int64 | **Launch context** | Hour of day (UTC, 0–23) at which the token launched. Known at t=0. |
| `launch_dayofweek` | int64 | **Launch context** | Day of week at launch (0 = Monday … 6 = Sunday). Known at t=0. |
| `launch_month` | int64 | **Launch context** | Calendar month of launch. Constant (`1` = January) across this dataset, since all launches are from January 2025. |

**Feature groups at a glance:**

- **30-minute predictors (8):** `volume_first_30min`, `n_trades_30min`, `unique_buyers_30min`, `unique_sellers_30min`, `buy_sell_ratio_30min`, `avg_trade_size_30min`, `max_single_buy_30min`, `top1_wallet_pct_30min`
- **2-hour features — NOT used in the study (4):** `volume_2h`, `unique_buyers_2h`, `buy_sell_ratio_2h`, `top1_wallet_pct_2h`
- **Launch-time context (3):** `launch_hour_utc`, `launch_dayofweek`, `launch_month`
- **Target (1):** `graduated`
- **Metadata (1):** `mint`

> The 2-hour features are included in the file for transparency and reproducibility but are **deliberately excluded** from the modeling in this study, because the research question is *early* prediction: whether graduation can be forecast from the first 30 minutes alone. Using 2-hour signals to predict an outcome would leak future information relative to that 30-minute decision point.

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

## Citation / context

This dataset was produced for the **QM640 Data Analytics Capstone** at **Walsh College**.

**Author:** Tomás Delcarlo

If you use this dataset, please cite it as:

> Delcarlo, T. (2025). *Pump.fun Graduation Prediction: Early prediction of token graduation from first-30-minute on-chain microstructure features.* QM640 Data Analytics Capstone, Walsh College.

## License

Released under the [MIT License](LICENSE).
