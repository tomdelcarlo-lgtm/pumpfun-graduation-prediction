# Pump.fun Graduation Prediction

**Early prediction of Pump.fun token graduation from first-30-minute on-chain microstructure features.**

This repository hosts the training dataset used in the QM640 Data Analytics Capstone (Walsh College). The task is to predict — using only signals observable within the first 30 minutes of a token's life — whether a Pump.fun token will eventually "graduate" (i.e., complete its bonding curve and migrate to a Raydium/AMM liquidity pool).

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
