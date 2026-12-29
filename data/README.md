# Market data

These are the two hourly files distributed for the Cornell ECE 4800/5280 battery scheduling project. The hidden evaluation period is separate. The course files contain no trained model parameters.

| File | Period | Rows |
|---|---|---|
| `initial_history.csv` | Dec 25–31, 2023 | 168 hours of initial history |
| `training_data.csv` | Jan 1–Dec 31, 2024 | 8,784 hours covering 366 trading days |

## Fields

| Column | Meaning |
|---|---|
| `month`, `day_of_month` | Calendar date within each file |
| `day_of_week` | Sunday = 1 through Saturday = 7 |
| `hour` | 1 = 00:00–01:00 through 24 = 23:00–24:00 |
| `da_net_load_forecast_mw` | Day-ahead forecast of net load in MW |
| `realized_net_load_mw` | Observed net load in MW |
| `da_price_usd_per_mwh` | Day-ahead clearing price in USD/MWh |

The scheduler receives the target day's load forecast and calendar information. Only the previous seven days supply realized load and prices. Each history matrix has 24 rows and seven columns, with yesterday in the first column. The target day's price is used for scoring and is revealed on the next call.

From the repository root, run `python scripts/reproduce.py check` to verify the original file hashes. Editing line endings or re-saving a CSV changes its hash. The market loader and block definitions are in `bess/market/data.py`.
