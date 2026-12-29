# A day in the market

[Overview](../README.md) · [Method](method.md) · [Experiments](experiments.md) · [Environment setup](reproduction.md)

## Run the baseline

From the repository root, use the [reference environment](reproduction.md#set-up-a-clean-checkout). This example uses only NumPy, SciPy and pandas. For January 1, 2024, it predicts each price by averaging the same hour over December 25–31. Both batteries begin full. The day's true prices are used only to score the finished plan.

```python
from bess.data import load_market
from bess.solvers import solve_lp, solve_milp

market = load_market()
obs = market.obs(0, s0=5.0, days_remaining=365)
forecast = obs["past_realized_da_prices"].mean(axis=1)
for name, solve in [("Lossless", solve_lp), ("Lossy", solve_milp)]:
    plan = solve(forecast, 5.0)["actions"]
    revenue = -market.trading_prices()[0] @ plan
    print(f"{name}: {revenue:.2f} USD")
```

The reference run earned **364.23 USD** for lossless and **337.79 USD** for lossy. These amounts include sales of the energy held at the start. Solver tie-breaking can change which trades are chosen when forecast prices match.

## Compare two learned schedules

![Two hourly price forecasts and the resulting purchases and sales](figures/dispatch.svg)

We selected December 24 because the two schedules differ in a single round trip. Both start the day effectively empty, with the same trades outside hours 10 and 11. At the 2.5 MW power limit, one hour represents 2.5 MWh.

| Price in USD/MWh | Hour 10 (09:00–10:00) | Hour 11 (10:00–11:00) | Direction |
|---|---:|---:|---|
| MSE forecast | 35.264 | 35.291 | Rising |
| SPO+ forecast | 19.602 | 19.430 | Falling |
| Actual | 34.385 | 32.321 | Falling |

The lossless LP sees a positive spread of just 0.027 USD/MWh under MSE. With no transaction cost in this model, it buys and sells at the limit. The realized spread is −2.064 USD/MWh. Multiplying by 2.5 MWh gives **−5.16 USD**. SPO+ skips that cycle.

| Window | MSE price MAE (USD/MWh) | SPO+ price MAE (USD/MWh) | MSE revenue (USD) | SPO+ revenue (USD) |
|---|---:|---:|---:|---:|
| Dec 24 | 2.83 | 12.12 | 85.83 | 90.99 |
| Dec 2–31 | 4.92 | 12.96 | 5,810.94 | 5,798.79 |

The two schedules agree on 19 of 30 days within 0.00001 MWh per hour. Price errors can differ widely without changing the plan. MSE earned **12.15 USD more** across the month-long replay. The selected day illustrates how the decision changes, and the full window shows why one example cannot rank the methods.

### How to read the trace

The [CSV](figures/december.csv) contains all 720 trading hours in this illustration. Each row gives a December day, a one-based hour, the realized price, the MSE forecast and grid exchange, then the SPO+ forecast and grid exchange. Hour 1 starts at midnight. Prices are in USD/MWh. A positive exchange buys energy and a negative exchange sells it. Values near zero reflect the small safety margin used by the scheduler.

Use the following code from the repository root to check the results without training. Each strategy starts with 5 MWh on December 2 and carries its own energy through December 31.

```python
import numpy as np
import pandas as pd

df = pd.read_csv("docs/figures/december.csv")
for model in ("mse", "spo"):
    trades = df[model + "_mwh"]
    energy = 5 + trades.cumsum()
    assert energy.between(-1e-7, 5 + 1e-7).all()
    assert trades.abs().max() <= 2.5 + 1e-7
    for window in (df, df[df.day == 24]):
        mae = np.mean(np.abs(window.actual - window[model]))
        usd = -window.actual @ window[model + "_mwh"]
        print(model, len(window), f"MAE {mae:.2f}, revenue {usd:.2f} USD")
```

## Recreate the trace

This separate demonstration uses the [plain MSE and pure SPO+ recipes](../results/90_full/configs/final_members.json). The two models share the same three-layer Transformer architecture, optimizer settings, seed 0 and 100-epoch training budget. We fitted them on January 1 through December 1, 2024 (336 days). The next 30 days used a lossless LP with no online adjustment or ensemble. These dates were also available in the original research project, so this example is for understanding the decisions and carries no claim of independent validation.

The recorded example used Linux CPU, Python 3.12.16, PyTorch 2.16.0, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. Library versions, processor kernels and training randomness can affect a fresh run. Run the code below in a fresh Python process from the repository root. It writes to `results/walkthrough/december.csv` and leaves the published example alone.

```python
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bess.cv import Runner, evaluate_forecaster
from bess.data import load_market

torch.set_num_threads(2)
market = load_market()
train, test = np.arange(336), np.arange(336, 366)
recipes = json.loads(Path("results/90_full/configs/final_members.json").read_text())
series = {"actual": market.trading_prices()[test]}

for cfg, label in zip(recipes[:2], ("mse", "spo")):
    assert cfg["name"] == {"mse": "tf_03", "spo": "tl_spo_a0"}[label]
    runner = Runner("walkthrough", cfg, [0], "cpu", mode="full")
    with TemporaryDirectory() as tmp:
        predict, _ = runner.fit(train, 0, Path(tmp) / "fit.pt", "december")
        scores = evaluate_forecaster(predict, market, test, batteries=("lossless",))
    series[label] = scores["pred_day0"]
    series[label + "_mwh"] = scores["lossless"]["actions"]
    print(label, scores["mae"], scores["lossless"]["total_revenue"])

with open("results/walkthrough/december.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["day", "hour", *series])
    for i in range(len(test)):
        for h in range(24):
            out.writerow([i + 2, h + 1, *(float(x[i, h]) for x in series.values())])
```
