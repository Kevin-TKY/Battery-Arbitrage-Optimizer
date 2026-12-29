# Battery Arbitrage Optimizer

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

**Can a less accurate price forecast earn more money?** We trained the same Transformer architecture with two objectives. One minimized mean squared price error (MSE). The other used SPO+, a loss that accounts for how price errors affect trading decisions. On 282 development days, the SPO+ model had roughly twice the mean absolute error, yet earned more with both batteries.

We built a day-ahead scheduler for a **5 MWh battery**. It commits to 24 hourly trades before the market publishes prices. Our team placed **first in both the lossless and lossy tracks** of Cornell's ECE 4800/5280 course competition.

[Local validation](#local-validation) · [Reproduction](docs/reproduction.md#compare-forecasts) · [Code layout](docs/layout.md)

## One day, two schedules

![A lossless battery following the MSE forecast buys in hour 10 and sells in hour 11. The SPO+ schedule skips that trade and earns 5.16 USD more.](docs/figures/dispatch.svg)

On December 24, the MSE model predicted a slight price rise from hour 10 to 11. The scheduler bought 2.5 MWh and sold it an hour later. Prices actually fell. The SPO+ forecast was further from the market price for much of the day but got the direction right, avoiding a **5.16 USD loss**.

We chose this day from a separate 30-day replay because the schedules differed in just those two hours. Over the full replay, **MSE earned 12.15 USD more**.

[Inspect the hourly data and reproduce this example](docs/walkthrough.md)

## How the scheduler works

1. **Forecast prices.** Each Transformer reads the day's net-load forecast and historical observations, then predicts one price per hour. The models learn from price errors, the effect of those errors on scheduling (SPO+), or a mix of both. We combine their forecasts with a weekday/weekend average.
2. **Use newly published prices.** Before scheduling, we correct recent forecast bias separately for each hour. The lossless model also fine-tunes on previous days. The current day's prices stay hidden until the schedule is fixed.
3. **Choose trades.** A linear program schedules the lossless battery. With 95% efficiency in each direction, a mixed-integer program prevents simultaneous charging and discharging. Both enforce the 5 MWh capacity and 2.5 MW power limit.

During SPO+ training, a batched dynamic program solves the scheduling problems on an energy grid. At deployment, the [daily solvers](bess/optimization/solvers.py) use HiGHS with continuous energy levels. [Model design and scheduler API](docs/method.md)

## Which price errors matter?

Revenue tracked the hit rate for the two highest and two lowest prices more closely than it tracked mean absolute error (MAE). Several models reduced the seven-day average's MAE of 10.6 USD/MWh to 7.0–8.6 while earning less.

With the same Transformer architecture, switching from MSE (`tf_03`) to SPO+ (`tl_spo_a0`) raised MAE from **6.8 to 13.8 USD/MWh**. Yet SPO+ earned **372 USD more for lossless and 322 USD more for lossy** on the development blocks. It won eight and nine of the ten folds respectively. The hold-out gains were 409 and 89 USD.

The output layer also mattered. We encoded 73 tokens and applied a shared linear layer separately to each of the 24 target hours. Decoder and flattened-output variants earned 82,000–87,000 USD on the lossless track, below the seven-day average of 89,171 USD.

## Why combine forecasts?

The four neural models made similar errors. Pairwise error correlations ranged from 0.82 to 0.95, compared with 0.54 to 0.68 between each network and the weekday/weekend average. The deployed blend averages three seeds per neural model before applying these weights.

| Member | Training and features | Lossless | Lossy |
|---|---|---:|---:|
| `dfl_44` | Equal MSE and scaled SPO+ terms, lossy proxy, 2 layers × 64 | 37.5% | 25% |
| `e5fourier_dfl` | SPO+, lossless proxy, sine and cosine of the hour | 50% | — |
| `e1full_mse` | MSE with six extra hourly reference features | — | 37.5% |
| `tl_spo_a0.5` | Equal MSE and scaled SPO+ terms, lossless proxy | — | 12.5% |
| Day-type mean | Matching weekdays or weekend days in the past week | 12.5% | 25% |

With energy losses, the absolute price level affects whether a spread pays for a round trip. Adding 7.43 USD/MWh to every prediction from `e5fourier_dfl` left lossless revenue unchanged and reduced lossy revenue by 30 USD in one experiment. This may help explain why the lossy blend favored MSE and the day-type mean.

The blend earned another **153 / 379 USD** over the best individual model, SPO+, on the development blocks. Differences among the individual models were often comparable to variation across seeds.

## Local validation

Each pair gives **lossless / lossy** revenue as a percentage of an oracle that knows all prices in each block and optimizes across days. All local comparisons below exclude online updates.

| Forecast | Development · 282 days | Forward · 198 days | Hold-out · 84 days |
|---|---:|---:|---:|
| Seven-day hourly average | 95.1 / 94.4 | 95.1 / 95.0 | 97.0 / 96.8 |
| Transformer · MSE | 95.9 / 95.7 | 95.3 / 95.5 | 95.7 / 95.5 |
| Transformer · SPO+ | 96.3 / 96.1 | 95.7 / 95.1 | 96.9 / 95.8 |
| **Selected blend** | **96.5 / 96.5** | **96.1 / 96.5** | **97.5 / 97.5** |

Knowing just the next 24 hours of prices yielded 98.77% / 99.02% on development data. Under perfect daily forecasts, planning further ahead could add only about one percentage point.

On the hold-out, the blend gained **587 / 598 USD** over MSE and **149 / 203 USD** over the seven-day average. The lossless 95% interval against the average includes zero. We examined the hold-out twice and used the second comparison to select the blend, so the estimates carry selection bias.

The seven forward folds trained only on earlier development blocks. SPO+ trailed MSE by 0.4 percentage points for the lossy battery here. The blend led both tracks, but all folds still reuse 2024 data. [Run these comparisons](docs/reproduction.md#compare-forecasts)

## What changed on the hidden test?

The frozen blend trailed the eventual runner-up on both tracks. The competition allowed updates using prices published after earlier schedules were fixed.

![Online updates turned deficits of 304.63 and 171.29 USD into leads of 229.06 and 28.14 USD.](docs/figures/leaderboard.svg)

| Stage | Lossless (USD) | Lossy (USD) |
|---|---:|---:|
| Frozen 2024 blend | 84,434.28 | 73,447.50 |
| Hourly bias correction | +134.46 | +157.28 |
| Clipping and fine-tuning together | +399.23 | — |
| Clipping alone | — | +42.15 |
| **Final · first in both tracks** | **84,967.97** | **73,646.93** |
| Runner-up | 84,738.91 | 73,618.79 |
| Margin | 229.06 (0.27%) | 28.14 (0.04%) |

For each hour, we clipped the forecast errors from up to five previously revealed days and subtracted a quarter of their mean from today's forecast. Thresholds of 23.30 / 17.84 USD/MWh came from the 95th percentile of absolute out-of-fold errors.

On eligible days the lossless scheduler also took three SPO+ steps per network. Clipping and fine-tuning shipped together, so their individual contributions on the hidden test are unknown. Fine-tuning cost 194 USD on a 366-day training replay. With older models and prices scaled to 70%, it gained 17.4 USD per 28 days on average, improving seven of nine distinct blocks. Model age may explain some of this difference.

## What did we rule out?

| Alternative | Development result, lossless / lossy |
|---|---|
| Direct schedule prediction | 87,499 / 78,053 USD, below the seven-day average |
| Diffusion scenarios | 87,100 / 77,921 USD, also weak on the hold-out |
| PPO | 85,172 / 75,386 USD |
| Multi-day planning | Errors in the second day's prices outweighed the potential gain |
| Conservative dispatch, terminal values and daily retraining | No consistent gains |
| 96 hyperparameter settings | Improvements stayed within typical seed variation |

Negative prices can reward a model for wasting energy by charging and discharging simultaneously. The lossy MILP prevents this with one binary variable per hour. Both schedulers returned feasible plans across the initial energies tested. The solver dominated runtime, so quantizing the networks did little to speed up inference. The 366-day lossless replay including fine-tuning took about 573 seconds.

## Limits

The worst 10% of dates accounted for 44% / 39% of the gap to a daily scheduler with perfect prices. On August 5, the MSE model discharged in hours 19 and 20, missing hour 18 and giving up about 360 USD.

Changing seeds often moved revenue by 100–200 USD, more than the lossy winning margin of 28.14 USD. The hold-out gains over the seven-day average were just 0.47% / 0.70%. Performance in a new year remains uncertain. [Confidence intervals and limitations](docs/experiments.md)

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

Source · Ting-Kuan Yan & Yi Liu, *Battery Day-Ahead Market Scheduling: Decision-Focused Transformer Blend and Exact Optimization*, Cornell ECE 4800/5280, Tables 1–6 and Section 5.
