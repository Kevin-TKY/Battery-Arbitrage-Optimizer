# Battery Arbitrage Optimizer

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

## Overview

**Can a less accurate price forecast earn more money?** We trained the same Transformer architecture with two different objectives. Across 282 development days, switching from mean squared error (MSE) to SPO+ roughly doubled the mean absolute price error, yet increased trading revenue by **372 USD for the lossless battery and 322 USD for the lossy battery**.

We built this day-ahead market scheduler for Cornell’s ECE 4800/5280 competition. Each day, the scheduler must commit to 24 hourly trades for a 5 MWh battery before the market publishes the next day’s prices. Our team placed **first in both the lossless and lossy tracks** among **14 teams**.

[Method](#method) · [Key experiments](#key-experiments) · [Final models and training](#final-models-and-training) · [Results](#results) · [Reproduction](#reproduction) · [Code layout](docs/layout.md)

## Method

We use **Predict-then-Optimize (PTO)**. A model forecasts hourly prices for the next 24 hours, then an optimizer uses those prices, the current state of charge and the battery’s operating limits to decide when to buy, sell or hold.

1. **Forecast prices.** Each Transformer takes the next day’s net load forecast, calendar features and recent observations as inputs. We blend the model forecasts with historical hourly averages for weekdays or weekends, then use published prices to correct persistent errors at each hour.
2. **Optimize the schedule.** We maximize expected trading revenue with a linear program (LP) for the lossless battery. For the lossy battery, charging and discharging are each 95% efficient. We use a mixed-integer linear program (MILP) to rule out simultaneous charging and discharging.
3. **Settle trades.** Once the schedule is fixed, the market publishes the prices that determine realized revenue. The battery carries its remaining energy into the next day, and the new prices become available for the next scheduling decision.

![December 24 replay with a lossless battery. A Transformer forecasts 24 hourly prices. A linear program buys in hours 4–5 and 14–15 and sells in hours 6–7 and 18–19, earning 90.99 USD at realized prices.](docs/figures/pto-overview.png)

**PTO determines how we produce a schedule, while the training objective determines how the model learns to forecast.** The conventional approach minimizes MSE on prices. We also tried decision-focused learning (DFL) with SPO+, which teaches the model to account for errors that change trading decisions. Feeding both forecasts to the same optimizer lets us compare the objectives in terms of realized revenue.

## Key experiments

Our first round covered **88 configurations**. We trained 68 neural network configurations across ten folds with two random seeds per fold, for **1,360 training runs**, and evaluated 12 ridge regression and 8 LightGBM configurations. In the second round we refined the hyperparameters, input features and model blends. The five comparisons below explain the choices behind the final system. The [experiment catalog](experiments/README.md) covers the other approaches we tried.

### Why predict prices before optimizing the schedule?

The four approaches below either learn charging and discharging decisions directly or forecast prices for an optimizer. Our simplest PTO baseline forecasts each hour’s price by averaging prices at that hour over the previous seven days.

| Approach | Lossless revenue (USD) | Lossy revenue (USD) |
|---|---:|---:|
| Seven-day hourly mean + optimization | **89,171** | **79,460** |
| Direct schedule prediction | 87,499 | 78,053 |
| Price scenarios from a diffusion model | 87,100 | 77,921 |
| Reinforcement learning (PPO) | 85,172 | 75,386 |

The seven-day baseline earned the most across the same 282 development days. Since the optimizer can enforce capacity, power and efficiency constraints directly, we kept it responsible for feasibility and focused on learning price forecasts that improve trading decisions.

### How should the Transformer predict hourly prices?

We compared three ways to turn Transformer outputs into hourly prices. Two of them, using a decoder or passing flattened encoder outputs through a fully connected layer, earned between 82,000 and 87,000 USD on the lossless track. Both fell short of the seven-day baseline of 89,171 USD.

The best design lets all 73 tokens exchange information in the encoder, then applies the same linear layer to each of the 24 target-hour tokens. This preserves the correspondence between each hour and its predicted price while allowing the model to use the full day’s load pattern. All four final models use this design.

### MSE vs. decision-focused learning

With the Transformer architecture fixed, switching from MSE (`tf_03`) to SPO+ (`tl_spo_a0`) raised mean absolute error (MAE) on the development data from **6.8 to 13.8 USD/MWh**. Yet SPO+ earned more in 8 of 10 folds for the lossless battery and 9 of 10 for the lossy battery.

A separate 30-day replay with the lossless battery shows how one trade can make the difference. On December 24, the schedules differed only in hours 10 and 11.

![The MSE schedule buys in hour 10 and sells in hour 11. The SPO+ schedule skips the trade and earns 5.16 USD more.](docs/figures/dispatch.svg)

The MSE model predicted a small rise from 35.264 to 35.291 USD/MWh, so the optimizer bought 2.5 MWh and sold it an hour later. Prices actually fell from 34.385 to 32.321 USD/MWh, costing **5.16 USD**. SPO+ underestimated both prices but got the direction right and avoided the loss. Over the full 30 days, however, **MSE earned 12.15 USD more**. [Hourly data and replay instructions](docs/walkthrough.md)

Does SPO+ generally predict price spreads better? In a [follow-up experiment](docs/experiments/price_sensitivity.md), the pure SPO+ model had larger errors than MSE on both daily mean prices and pairwise hourly spreads in forward and hold-out validation. The two models were almost equally good at identifying which of two hours had the higher price. Over the 198 forward-validation days, ranking accuracy was **92.7% for SPO+ and 92.8% for MSE**, and MSE earned more with both batteries. These results show why we evaluate realized scheduling revenue alongside forecast errors.

### Do the forecasts complement one another?

Forecast errors across the four neural networks were highly correlated, with pairwise correlations of 0.82 to 0.95. Correlations between each network’s errors and those of the historical weekday or weekend mean were lower, at 0.54 to 0.68. That made the historical mean a useful candidate for offsetting errors shared by the networks, even though it was a weaker forecast on its own.

We searched for blend weights separately for each battery, first in increments of 25 percentage points and then 12.5 points. To assess the selection procedure, we also ran nested cross-validation, choosing a blend on nine folds and scoring it on the remaining fold. On the development data, the final blends earned **153 USD more for the lossless battery and 379 USD more for the lossy battery** than the best single model, SPO+.

The lossy blend gave more weight to the MSE model and the historical mean. When charging and discharging consume energy, the absolute price level can determine whether a given spread covers those losses. To isolate this effect, we shifted each day’s forecast in the 198-day forward validation to match the realized daily mean, preserving every hourly price spread.

Revenue for the lossless battery stayed unchanged for every forecast we tested. When we ran **both blends on the lossy battery**, the revenue gap narrowed from **418 USD to 150 USD**. This comparison suggests that model selection should account for accuracy on both price levels and relative spreads, especially when the battery loses energy. The realized daily mean becomes available only after the schedule is fixed, so we used this correction solely for retrospective analysis. [Full comparison and confidence intervals](docs/experiments/price_sensitivity.md#experiment-d--the-two-frozen-blends)

### When do online updates help?

For the lossless battery, we tested whether fine-tuning on recent observations improved revenue beyond hourly bias correction. Adding fine-tuning cost about 194 USD in a replay of the 366 training days. To simulate an older model, we then trained on earlier data, scaled prices to 70% of their original values and ran a series of 84-day replays. Fine-tuning improved revenue in seven of the nine distinct 28-day blocks, with an average gain of 17.4 USD per block.

We suspect that recent observations become more useful for fine-tuning as the time since training increases. Because these simulations also changed the price scale and reused the same market data, we could not isolate the effect of time since training.

## Final models and training

After selecting the models and blend weights, we retrained each of the four models on all 366 training days with three seeds, producing 12 sets of weights. Once you have [set up the environment](#reproduction), run `python scripts/reproduce.py train --device cpu` to rebuild both schedulers. To measure performance on dates excluded from training, use the [local validation splits](#local-validation).

### Data and inputs

We group the hourly records in [training_data.csv](data/training_data.csv) by day. Each example targets 24 hourly prices, with [initial_history.csv](data/initial_history.csv) supplying the seven days of observations before the dataset begins. We standardize forecast net load, realized net load and prices separately using their means and standard deviations across all training hours. During cross-validation we recompute these statistics using only the training days in each fold.

| Input | Tokens | Features per token |
|---|---:|---|
| Daily summary | 1 | Seasonal cycle, day of week, holiday and weekend flags, hourly price means and standard deviations over the past seven days, and the mean and standard deviation of yesterday’s net load forecast errors |
| Target day | 24 | Hourly net load forecast, plus six reference features for `e1full_mse` |
| Previous two days | 48 | Hourly net load forecast, realized net load and price |

We project all three input types to the same width and add learned embeddings for hour, relative day and token type to the hourly tokens. All four models use a pre-LN Transformer encoder with four attention heads per layer and a GELU feed-forward network twice the model width. A final LayerNorm and a shared linear layer produce the hourly price forecasts. [Feature processing](bess/market/features.py) · [Model implementation](bess/forecasting/models.py)

### Model settings and blend weights

We use a proxy battery to simulate the scheduling problem when computing the SPO+ loss. Matching its parameters to the deployed battery is a natural starting point. Since the models output prices, we could also include forecasts trained with different charging and discharging efficiencies in the blend search. We selected the final weights by realized scheduling revenue. For example, we trained `dfl_44` with a lossy proxy and used it in both blends.

| Model | Layers × width | Loss | SPO+ proxy | Dropout | Learning rate | Weight decay | Lossless weight | Lossy weight |
|---|---:|---|---|---:|---:|---:|---:|---:|
| [`dfl_44`](configs/final_members2_dfl_44.json) | 2 × 64 | Mixed | Lossy | 0 | 0.001 | 0.1 | 37.5% | 25% |
| [`e5fourier_dfl`](configs/final_members2_e5fourier_dfl.json) | 3 × 128 | SPO+ | Lossless | 0.1 | 0.0003 | 0.01 | 50% | — |
| [`e1full_mse`](configs/final_members2_e1full_mse.json) | 3 × 128 | MSE | — | 0.1 | 0.0003 | 0.01 | — | 37.5% |
| [`tl_spo_a0.5`](configs/final_members.json) | 3 × 128 | Mixed | Lossless | 0.1 | 0.0003 | 0.01 | — | 12.5% |
| Day-type mean | — | — | — | — | — | — | 12.5% | 25% |

- **`dfl_44`** initializes the output layer’s weights and bias to zero.
- **`e5fourier_dfl`** adds sine and cosine features with periods of 24 and 12 hours to both target and historical tokens, evaluated at the midpoint of each hour.
- **`e1full_mse`** adds six features per hour. These are the mean, standard deviation and median price at that hour over the past seven days, yesterday’s price at that hour, the difference between today’s net load forecast and its seven-day mean, and the day-type mean price.
- **`tl_spo_a0.5`** uses the base architecture with a mix of MSE and SPO+. The `tl_spo_a0` model in the earlier comparison uses SPO+ alone.

For each hour, we average the three seed forecasts for each model, then combine those averages with the day-type mean using the weights above. To compute the day-type mean, we look back seven days and average prices at that hour using only weekdays for a weekday forecast or weekend days for a weekend forecast.

### Training procedure

1. **Set seeds and form batches.** We train each model with seeds 0, 1 and 2, setting the seed in Python, NumPy and PyTorch. Each epoch shuffles the examples into batches of 32 days. We use `seed × 1000 + 17` for shuffling and `seed + 99` for the initial state of charge in SPO+.

2. **Sample the initial state of charge.** The daily optimizer assigns no terminal value to stored energy, so the battery often ends the day nearly empty. In the 30-day lossless replay, both schedules started 29 days with a nearly empty battery. To cover that common state as well as other starting conditions, we initialize each SPO+ example at 0, 2.5 or 5 MWh with probabilities of 60%, 20% and 20%, respectively.

3. **Compute the loss.** MSE compares standardized hourly prices. For SPO+, we convert prices back to USD/MWh and solve two scheduling problems from the same initial charge. The first uses realized prices and the second uses twice the predicted prices minus the realized prices. We solve the batch by dynamic programming with charge increments of 0.5 MWh for the lossless proxy and 0.0625 MWh for the lossy proxy, whose charging and discharging efficiencies are both 95%.

   With purchases positive and sales negative, twice the difference between the first and second schedules gives a subgradient of SPO+ with respect to predicted prices. We divide the SPO+ loss by the training price standard deviation times 5 MWh. The mixed objective gives standardized MSE and scaled SPO+ a weight of 50% each.

4. **Update the model.** We use AdamW (β₁ = 0.9, β₂ = 0.98) with a linear warm-up over the first 5% of updates followed by cosine decay to zero. We clip the gradient norm at 1 and keep the final weights after 100 epochs.

[Training code](bess/training/forecaster.py) · [SPO+ and dynamic programming](bess/training/dfl.py) · [Submission settings](saved_models/manifest.json)

### Daily updates and scheduling

At the start of each evaluation period, we reload the original weights, clear the buffer and reset the optimizer. On the first day there are no forecast errors from the current period, so we schedule directly from the blend. On subsequent days we update the forecasts using newly published observations.

1. **Fine-tune the lossless models.** We define each day’s peak as the largest absolute price across its 24 hours. If yesterday’s peak exceeds three times the median peak of the preceding six days, we exclude yesterday from the buffer and skip fine-tuning today. Otherwise, we add yesterday’s inputs, initial charge and realized prices to a buffer holding the latest 100 eligible days.

   Once the buffer contains at least two days, each of the six networks in the lossless blend takes three SPO+ steps with a lossless proxy, sampling up to 25 days per step. We use AdamW with a learning rate and weight decay of 0.0001, a gradient norm limit of 1 and seed 0. We allocate 40% of the 2,400-second time limit to fine-tuning and skip an update if cumulative time spent exceeds the budget for the elapsed portion of the evaluation. The models in the lossy blend keep their original weights throughout.

2. **Correct hourly bias for both batteries.** We subtract the realized price from the uncorrected blend forecast for each hour. To limit the influence of extreme prices, we clip these errors to ±23.30 USD/MWh for the lossless battery and ±17.84 USD/MWh for the lossy battery. We then average the clipped errors at the same hour over the last five days and subtract one quarter of that average from today’s forecast.

   The thresholds are the 95th percentiles of absolute validation errors across the development folds. If fewer than five days are available, we use all available days. Yesterday’s clipped errors still enter this correction even when its peak triggers the fine-tuning exclusion.

3. **Solve the 24-hour schedule.** We call HiGHS through SciPy with a continuous state of charge and a 10-second time limit per solve. The battery can buy or sell up to 2.5 MWh each hour and store between 0 and 5 MWh. With efficiency η in each direction, buying 1 MWh adds η MWh to storage and selling 1 MWh consumes 1/η MWh.

   At 100% efficiency we solve an LP. At 95% efficiency, simultaneous charging and discharging could earn money by wasting energy when prices are negative, so the MILP uses one binary variable per hour to enforce a single direction. Neither battery has a target end-of-day charge. Both assign zero terminal value to stored energy and carry the remaining charge into the next day.

[Online updates](bess/forecasting/online.py) · [Scheduling solvers](bess/optimization/solvers.py) · [Battery constraints](bess/optimization/battery.py) · [Scheduler interface](docs/method.md#calling-the-schedulers)

## Results

### Local validation

We divided the 366 training days into 13 consecutive blocks, with 28 days in each of the first 12 blocks and 30 days in the last. We reserved blocks 4, 8 and 12 for the 84-day hold-out set, leaving 282 days for development.

- **Development validation** uses ten-fold cross-validation. We evaluate each block after training on the other nine, so some training dates can fall after the evaluation dates.
- **Forward validation** uses only earlier development data. We train on the first three development blocks and evaluate the next block, adding it to the training set before the next fit. This covers seven evaluation blocks totaling 198 days.
- **Hold-out validation** trains on all 282 development days and replays each of the three reserved blocks separately.

We use seeds 0 and 1 for development and forward validation, and 0, 1 and 2 for hold-out validation. Every block starts with a full battery and carries energy between days within the block. Online updates are off. The Oracle knows all realized prices in the block in advance and optimizes across days.

Each cell reports total revenue as a percentage of total Oracle revenue, in **lossless / lossy** order. The price sensitivity study above trained separate models to compare revenue before and after correcting daily mean prices.

| Forecast | Development · 282 days | Forward · 198 days | Hold-out · 84 days |
|---|---:|---:|---:|
| Seven-day hourly mean | 95.1 / 94.4 | 95.1 / 95.0 | 97.0 / 96.8 |
| Transformer · MSE | 95.9 / 95.7 | 95.3 / 95.5 | 95.7 / 95.5 |
| Transformer · SPO+ | 96.3 / 96.1 | 95.7 / 95.1 | 96.9 / 95.8 |
| **Final weighted blend** | **96.5 / 96.5** | **96.1 / 96.5** | **97.5 / 97.5** |

The seven-day hourly mean already earned about 95% of Oracle revenue. With perfect knowledge of just the current day’s 24 prices, daily optimization reached 98.77% and 99.02% of Oracle revenue on the development data. That left only about one percentage point for cross-day optimization to recover.

In forward validation, standalone SPO+ trailed MSE by 0.4 percentage points on the lossy track, while the final blend earned the most on both tracks. On the hold-out set, the blends earned **587 USD and 598 USD more than MSE**, and **149 USD and 203 USD more than the seven-day hourly mean**, for the lossless and lossy batteries respectively.

### Hidden course test

The competition allowed us to update the models using observations published earlier in the evaluation. We first kept the model weights frozen to measure the effect of hourly bias correction, then added error clipping to both tracks and fine-tuning to the lossless track.

| Stage | Lossless (USD) | Lossy (USD) |
|---|---:|---:|
| Frozen models (training data only) | 84,434.28 | 73,447.50 |
| Add hourly bias correction | +134.46 | +157.28 |
| Then add error clipping and fine-tuning | +399.23 | — |
| Then add error clipping | — | +42.15 |
| **Final revenue** | **84,967.97** | **73,646.93** |

Plus signs indicate gains over the previous stage for that track, and dashes mark stages that do not apply. Since the lossless track introduced clipping and fine-tuning together, the hidden test measures only their combined effect.

## Limitations

- **Model selection used the hold-out set.** We inspected the hold-out results twice and used the second inspection to choose the final blends. A paired bootstrap with seven-day blocks and 2,000 resamples yielded 95% confidence intervals for the revenue gain over the seven-day mean of −11 to +303 USD for the lossless battery and +54 to +352 USD for the lossy battery. The lossless interval includes zero, so the evidence for a consistent gain on that track remains inconclusive.
- **A few price spikes account for much of the shortfall.** Relative to daily schedules with perfect price information, the worst 10% of days accounted for 44% of the lossless gap and 39% of the lossy gap. On August 5, for example, the MSE schedule discharged in hours 19 and 20, missing the high price in hour 18 and losing about 360 USD in potential revenue.
- **Other market conditions remain untested.** Our local experiments reused the same market data. Changing the training seed alone often moved revenue by 100 USD to 200 USD, so small differences between models warrant caution.

[Experiment records and confidence intervals](docs/experiments.md)

## Reproduction

The repository includes market data, model configurations and selection records. From the repository root, create a Python 3.11 environment, install the dependencies and verify the inputs.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python scripts/reproduce.py check
```

**Rebuild the final schedulers.** The following commands train and package 12 sets of weights, then replay 366 days for each battery. These dates overlap with training, so the replay checks the pipeline. The course did not release the hidden prices, so we cannot recompute those scores locally.

```bash
python scripts/reproduce.py train --device cpu
python scripts/reproduce.py replay --device cpu
```

**Reproduce the local comparisons.** These commands correspond to the three columns of the local validation table. Each retrains the models on its own splits and saves the results to `results/reproduction/cpu/benchmark/<split>/comparison.json`. The original experiments used GPU training and CPU inference. Hardware, package versions and solver choices among equally good schedules can affect the numbers.

```bash
python scripts/reproduce.py benchmark --split dev --device cpu
python scripts/reproduce.py benchmark --split forward --device cpu
python scripts/reproduce.py benchmark --split holdout --device cpu
```

For a quick comparison of the seven-day mean and the Oracle without model training, append `--baseline-only` to any `benchmark` command. To check training, packaging and replay with one epoch per fit, run `python scripts/reproduce.py all --device cpu --smoke`.

[Full reproduction guide](docs/reproduction.md) · [Code layout](docs/layout.md) · [Recreate the hourly example](docs/walkthrough.md#recreate-the-trace)

## Team and AI assistance

**The Grateful Grid** · Cornell University, ECE 4800/5280

**Ting-Kuan Yan** ran most of the early experiments, verified the results and helped establish the model architecture and priorities for improvement. **Yi Liu** extended those experiments and refined the system. Both authors contributed to implementation and evaluation.

We used GPT to explore new training ideas and Claude to help write research code, run and log experiments, analyze results, select models and package the schedulers. OpenAI Codex helped integrate the submission settings, build the reproduction workflow, check examples and prepare documentation and figures. [Development and AI assistance](docs/experiments.md#development-and-ai-assistance)

The main results come from Ting-Kuan Yan and Yi Liu, *Battery Day-Ahead Market Scheduling: Decision-Focused Transformer Blend and Exact Optimization* (Cornell ECE 4800/5280 final report, Tables 1–6 and Section 5). We trained separate models for the hourly example and recalculated development revenue for the seven-day mean using the included course data.
