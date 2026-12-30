# Evidence and limits

[Overview](../README.md) · [Layout](layout.md) · [Method](method.md) · [Reproduction](reproduction.md) · [Daily example](walkthrough.md)

The team measured revenue in USD using realized market prices. All local comparisons in the first two tables use the same daily solver per battery and **exclude online adaptation**. The course leaderboard used a different period and allowed updates from newly published observations.

## Does a better forecast make a better schedule?

On 282 development days, the plain Transformer had a mean absolute error (MAE) of about 6.8 USD/MWh. The SPO+ version had an MAE of about 13.8, yet earned a larger share of the available revenue for both batteries. With only 5 MWh of storage, choosing the right hours to charge and discharge can outweigh a large price error elsewhere.

Each cell below gives **lossless / lossy** revenue as a percentage of a perfect-foresight oracle. The oracle knows all prices in an evaluation block and jointly schedules across days. A daily controller with perfect prices for the next 24 hours alone reached 98.77% / 99.02% on the development blocks.

| Forecast | Development · 282 days | Forward validation · 198 days | Hold-out · 84 days |
|---|---:|---:|---:|
| Seven-day hourly mean | 95.1 / 94.4 | 95.1 / 95.0 | 97.0 / 96.8 |
| Transformer · MSE | 95.9 / 95.7 | 95.3 / 95.5 | 95.7 / 95.5 |
| Transformer · SPO+ | 96.3 / 96.1 | 95.7 / 95.1 | 96.9 / 95.8 |
| **Selected blend** | **96.5 / 96.5** | **96.1 / 96.5** | **97.5 / 97.5** |

The comparison changes with the split. In forward validation the lossy SPO+ model trailed MSE by 0.4 percentage points. The blend led both individual models on both tracks. The [hourly example](walkthrough.md) uses a separate two-model run so readers can inspect individual trades.

[Run the four-way comparison](reproduction.md#compare-forecasts) on any of the three splits. The pure SPO+ row uses `tl_spo_a0`. The similarly named `tl_spo_a0.5` is a mixed-loss member of the lossy blend.

## Which days did the models see?

[The loader](../bess/market/data.py) divides 2024 into 13 consecutive blocks of 28 days, with 30 days in the last block. Each evaluation block starts at 5 MWh and carries energy between consecutive days. The initial history supplies the seven days preceding January 1.

- **Development.** Leave one of ten development blocks out at a time. Training may include dates later than the scored block. The nested blend scores were 96.41% / 96.43%.
- **Forward validation.** Start with the first three development blocks and train only on earlier development blocks for each of the remaining seven. This [chronological check](../experiments/reproduction/benchmark.py) reuses 198 days from 2024. It cannot establish performance in another year.
- **Hold-out.** The three excluded blocks are March 25–April 21, July 15–August 11 and November 4–December 1. The models fit the other 282 days. The team inspected the hold-out twice and used the second comparison to decide which blend to deploy. Treat the resulting intervals as descriptive because of this selection.
- **Final training.** The selected models were refit on all 366 days. A replay of that year checks the software and physical constraints. It gives no independent estimate of generalization.

## How much did the blend add?

| 84-day comparison, USD | Lossless | Lossy |
|---|---:|---:|
| Perfect foresight | 32,645 | 29,971 |
| Seven-day hourly mean | 31,675 | 29,007 |
| Transformer · MSE | 31,237 | 28,612 |
| Selected blend | 31,825 | 29,210 |
| Gain over seven-day mean, 95% interval | +149 [−11, +303] | +203 [+54, +352] |
| Gain over MSE, 95% interval | +587 [+54, +1,629] | +598 [+112, +1,532] |

The seven-day baseline was already strong. The gain over it was **0.47% for lossless and 0.70% for lossy**. The lossless interval includes zero. Each gain is computed before rounding the totals, which can leave a one-dollar discrepancy.

[Selection code](../bess/evaluation/selection.py) resamples paired daily differences in seven-day moving blocks, with 2,000 replicates. It starts with the development winner and checks whether another candidate's entire interval against that winner is above zero. Simply picking the highest observed hold-out total would have selected a different lossless blend. The [shortlist](../records/91_holdout2/entrants.json), [scores and intervals](../records/91_holdout2/holdout2.json) and [final build record](../records/final_build2.json) preserve that distinction.

## What changed on the course leaderboard?

Both frozen blends initially trailed the teams that finished second. The course allowed updates using information that had become available by the next scheduling call. The chart measures each entry against the final runner-up in its own track.

![Lossless moved from 304.63 USD behind to 229.06 ahead. Lossy moved from 171.29 behind to 28.14 ahead.](figures/leaderboard.svg)

| Stage | Lossless (USD) | Lossy (USD) |
|---|---:|---:|
| Frozen blend trained on 2024 | 84,434.28 | 73,447.50 |
| Gain from hourly bias correction | +134.46 | +157.28 |
| Further gain from clipping and fine-tuning together | +399.23 | — |
| Further gain from clipping alone | — | +42.15 |
| **Final score · first in each track** | **84,967.97** | **73,646.93** |
| Second place | 84,738.91 | 73,618.79 |
| Winning margin | 229.06 (0.27%) | 28.14 (0.04%) |

The lossless submission introduced clipping and fine-tuning together. These scores cannot separate their effects. At 28.14 USD, the lossy lead was smaller than the 100–200 USD variation observed across seeds in local experiments. The leaderboard records the outcome of one evaluation period.

## When did fine-tuning help?

Updating the lossless networks reduced revenue by about 194 USD relative to bias correction alone in a replay of the 366 training days. In longer simulations using older training data and prices scaled to 70%, the minibatch variant gained an average 17.4 USD per 28-day block over bias correction alone. Seven of nine distinct blocks improved. Some dates recur across simulations.

One interpretation is that adapting to recent data becomes more useful as the training period recedes. The stress tests reused one year of data, so this explanation remains a hypothesis. See [online experiments](../experiments/reproduction/online.py) and [the update rules](method.md#daily-updates).

## Sources

The development and forward comparisons, forecast errors, stress tests and course scores come from Ting-Kuan Yan and Yi Liu, *Battery Day-Ahead Market Scheduling: Decision-Focused Transformer Blend and Exact Optimization*, Cornell ECE 4800/5280 final project report, Tables 1–6 and Section 5. The checkout includes local selection records and [model recipes](../configs/). Hidden prices, original checkpoints and the full search archive are outside the repository. The [reproduction guide](reproduction.md) describes what can be rebuilt locally, and [the experiment catalog](../experiments/README.md) lists the numbered restore path.

## Development and AI assistance

Ting-Kuan Yan and Yi Liu developed this project as **The Grateful Grid**. Yan ran most of the early experiments, checked the results and helped settle the architecture and priorities for improvement. Liu extended the experiments and refined the system. Both authors contributed to implementation, reviewed the methods and results and wrote the course report.

The team used GPT to explore new approaches to model training and Claude (Anthropic) for research code, experiment execution and logging, statistical analysis, model selection and packaging. OpenAI Codex helped combine the submission configurations, build the reproduction workflow, check the documented examples and prepare the repository documentation and figures.
