# Battery Arbitrage Optimizer

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

**Can a less accurate price forecast earn more money?** We trained the same Transformer architecture with two objectives. One minimized mean squared price error (MSE). The other used SPO+, a loss that accounts for how price errors affect trading decisions. On 282 development days, the SPO+ model had roughly twice the mean absolute error, yet earned more with both batteries.

We built a day-ahead scheduler for a **5 MWh battery**. It commits to 24 hourly trades before the market publishes prices. Our team placed **first in both the lossless and lossy tracks** of Cornell's ECE 4800/5280 course competition.

## One day, two schedules

![A lossless battery following the MSE forecast buys in hour 10 and sells in hour 11. The SPO+ schedule skips that trade and earns 5.16 USD more.](docs/figures/dispatch.svg)

On December 24, the MSE model predicted a slight price rise from hour 10 to 11. The scheduler bought 2.5 MWh and sold it an hour later. Prices actually fell. The SPO+ forecast was further from the market price for much of the day but got the direction right, avoiding a **5.16 USD loss**.

We chose this day from a separate 30-day replay because the schedules differed in just those two hours. Over the full replay, **MSE earned 12.15 USD more**.

[Inspect the hourly data and reproduce this example](docs/walkthrough.md)

## How the scheduler works

1. **Forecast prices.** Each Transformer reads the day's net-load forecast and historical observations, then predicts one price per hour. The models learn from price errors, the effect of those errors on scheduling (SPO+), or a mix of both. We combine their forecasts with a weekday/weekend average.
2. **Use newly published prices.** Before scheduling, we correct recent forecast bias separately for each hour. The lossless model also fine-tunes on previous days. The current day's prices stay hidden until the schedule is fixed.
3. **Choose trades.** A linear program schedules the lossless battery. With 95% efficiency in each direction, a mixed-integer program prevents simultaneous charging and discharging. Both enforce the 5 MWh capacity and 2.5 MW power limit.

During SPO+ training, a batched dynamic program solves the scheduling problems on an energy grid. At deployment, the [daily solvers](bess/solvers.py) use HiGHS with continuous energy levels. [Model design and scheduler API](docs/method.md)

## How much did the forecasts help?

In seven forward-validation folds covering **198 days**, each model trained only on earlier blocks of 2024. The table reports realized revenue as a share of the maximum attainable with perfect knowledge of all prices in each block. These comparisons exclude online updates.

| Forecast | Lossless | Lossy |
|---|---:|---:|
| Seven-day hourly average | 95.1% | 95.0% |
| Transformer trained with MSE | 95.3% | 95.5% |
| Transformer trained with SPO+ | 95.7% | 95.1% |
| **Selected blend** | **96.1%** | **96.5%** |

SPO+ alone trailed MSE on the lossy battery in this split. The blend improved on the seven-day average by **1.0 and 1.5 percentage points**.

On the separate course leaderboard, both entries moved ahead after online adjustments. The winning margins were just 0.27% and 0.04%. [Competition scores, selection bias and limits](docs/experiments.md)

## Try it on CPU

From the repository root with Python 3.11, run a one-epoch integration test. The [market data](data/README.md) and recipes are included. The driver trains the weights locally.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python scripts/reproduce.py check
python scripts/reproduce.py all --device cpu --smoke
```

The last command builds the package, evaluates the shortlist over 84 days and replays eight days with both schedulers. Check `results/smoke/cpu/replay.json` for the daily results. Use [the full reproduction guide](docs/reproduction.md) for benchmark runs or [try the seven-day baseline](docs/walkthrough.md#run-the-baseline) without training. [Repository layout](docs/layout.md) shows where code, weights, configs and the numbered experiment scripts live.

## Team

**The Grateful Grid** · Cornell University, ECE 4800/5280

**Ting-Kuan Yan** conducted most of the early experiments, verified the results and helped establish the model architecture and identify improvements. **Yi Liu** extended the experiments and continued refining the system. Both authors contributed to the implementation and evaluation. [Development and AI assistance](docs/experiments.md#development-and-ai-assistance)
