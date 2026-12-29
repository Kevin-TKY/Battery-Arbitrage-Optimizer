# From a price forecast to a feasible trade

[Overview](../README.md) · [Layout](layout.md) · [Experiments](experiments.md) · [Reproduction](reproduction.md)

Suppose the grid sells power at 40 USD/MWh now and buys it back at 43 later. A lossless battery earns 3 USD per MWh bought. At 95% efficiency in each direction, buying 1 MWh delivers only 0.9025 MWh back to the grid. The same trade **loses about 1.19 USD**. Both batteries see the same prices, yet the profitable decisions differ.

## What the scheduler knows

Before prices are published, the scheduler commits to all 24 hourly grid exchanges. It can use the day's forecast net load, the calendar, seven days of history, starting energy and the remaining horizon. Realized prices enter the score after dispatch and become available to the next day's forecast.

The [feature builder](../bess/market/features.py) and [Transformer encoder](../bess/forecasting/models.py) turn this information into 73 tokens.

| Tokens | Information |
|---|---|
| 1 context | Calendar features, seven-day hourly price means and standard deviations, yesterday's net-load forecast error statistics |
| 48 historical hours | Forecast load, realized load and realized price for the previous two days |
| 24 target hours | Forecast net load for each hour of the day being scheduled, with extra channels in one model |

The encoder attends to every input token. A shared linear layer reads each of the 24 target tokens separately. The selected price models use neither the initial energy nor the remaining horizon as forecast features. Energy constrains dispatch, and the horizon helps track run boundaries and the time budget.

## Learning which errors matter

Mean squared error (MSE) penalizes the distance between predicted and actual prices. An error that swaps two hours in the price ranking can change the schedule, even when it barely affects MSE.

[SPO+](https://doi.org/10.1287/mnsc.2020.3922) uses a surrogate for the cost of the decision made from a forecast. In [the implementation](../bess/training/dfl.py), each training example has prices `c`, forecast `f` and a starting energy. Let `w(x)` be the feasible grid purchases that minimize cost under prices `x`.

1. Solve for the purchases under the true prices, `w(c)`.
2. Solve again under the transformed prices, `w(2f − c)`, using the same battery and starting energy.
3. Backpropagate the SPO+ subgradient `2 × (w(c) − w(2f − c))` through the forecaster. Mixed objectives also include a standardized MSE term.

Training uses batched dynamic programming in PyTorch. The discrete energy grid has 11 states for the lossless proxy and 81 for the lossy proxy. Both CPU and CUDA can run these solves. At inference, [SciPy and HiGHS](../bess/optimization/solvers.py) solve a continuous-energy problem for the selected battery. The training proxy and deployment battery can differ.

## What goes into each forecast

Each neural forecast averages three independently trained seeds (0, 1 and 2). The weights below combine those averages with the mean price for the same hour on previous weekdays or weekend days, according to today's type.

| Member | Training objective and distinguishing feature | Lossless | Lossy |
|---|---|---:|---:|
| `dfl_44` | Equal MSE and scaled SPO+ terms, lossy proxy, 2 layers × 64, zero-initialized output | 37.5% | 25% |
| `e5fourier_dfl` | SPO+, lossless proxy, hourly sine and cosine features | 50% | — |
| `e1full_mse` | MSE, six extra hourly reference features | — | 37.5% |
| `tl_spo_a0.5` | Equal MSE and scaled SPO+ terms, lossless proxy | — | 12.5% |
| Day-type mean | Matching days among the past seven | 12.5% | 25% |

The three larger models use 3 layers × 128. The extra channels in `e1full_mse` are the seven-day hourly mean, standard deviation and median, yesterday's price, the forecast load anomaly and the day-type mean. See the [training recipes](../configs/) and [deployment manifest](../saved_models/manifest.json). The manifest alias `ebest` refers to a different member for each battery.

## Daily updates

[The online layer](../bess/forecasting/online.py) uses data revealed since the previous call. On the first day there is no residual history.

- **Both tracks** subtract one quarter of the average forecast error for each hour over the last five revealed days. Each raw forecast minus actual price is clipped before averaging, at ±23.30 USD/MWh for lossless and ±17.84 for lossy. These thresholds come from the 95th percentile of absolute out-of-fold errors.
- **Lossless only** updates private copies of six networks before blending and correcting the forecast. Once the buffer contains two eligible days, each network takes three AdamW steps on SPO+ with learning rate 0.0001 and gradient norm limit 1. The buffer holds up to 100 days. Each step uses up to 25 days. A day is excluded from the buffer if its peak absolute price exceeds three times the median daily peak over the preceding six days.

The update budget is 40% of the original 2,400-second allowance, prorated by elapsed days. If cumulative update time exceeds that share, the update is skipped. Forecasting and bias correction continue. The deployed lossy model keeps its weights fixed throughout.

## Dispatch and safeguards

Let `p` be signed grid energy exchanged in one hour, in MWh. Positive values charge the battery. The solver maximizes the negative sum of forecast price times `p`. The evaluator scores the same quantities using published prices. Both tracks constrain each exchange to ±2.5 MWh and stored energy to 0–5 MWh.

| Battery | Energy update | Daily optimization |
|---|---|---|
| Lossless | Add `p` to stored energy | Linear program (LP) |
| Lossy | Add `0.95 × p` if charging, or `p / 0.95` if discharging | Mixed-integer linear program (MILP) with one binary choice per hour |

With negative prices, a relaxed model could earn money by charging and discharging simultaneously, dissipating energy through losses. The binary choice rules this out. The battery starts full and carries energy across days within a run. Each solve values only the current day, with zero terminal value. The perfect-foresight benchmark can plan across the entire evaluation block.

[Deployment](../bess/deploy.py) sets a 10-second solver limit. If no schedule is returned, a grid solver provides a fallback. The [battery checks](../bess/optimization/battery.py) project each action inside the bounds with a 0.000001 MWh margin and verify the resulting trajectory at a tolerance of 0.0000001 MWh.

A failed fine-tuning step restores the original model weights and disables further tuning for that run. A failure of the online wrapper clears its state and falls back to the raw forecast unless strict mode is enabled. Missing checkpoints, invalid inputs and failed final feasibility checks surface as errors. The [replay driver](../scripts/replay.py) checks for online failures.

## Calling the schedulers

After a full build, import [schedule_lossless](../schedule_lossless.py) or [schedule_lossy](../schedule_lossy.py). Each function returns a finite NumPy array of shape `(24, 1)`. For a runnable synthetic example, see the [package guide](package.md).

| Argument | Type and order |
|---|---|
| `month`, `day`, `weekday` | Integers, Sunday = 1 through Saturday = 7 |
| `initial_energy` | MWh in [0, 5] |
| `days_remaining` | Number of days after today, zero on the last day |
| `net_load_forecast` | 24 hourly values in MW, shape `(24,)` or `(24, 1)` |
| `past_net_load_forecasts`, `past_realized_net_load`, `past_realized_da_prices` | Each is `(24, 7)`. Rows start at midnight, columns go from yesterday to seven days ago. Loads use MW and prices use USD/MWh. |

Call one day at a time in the same process. Each battery tracks its own state. Repeating the same date and remaining horizon restores the pre-call snapshot. A discontinuous date or a horizon that fails to decrement starts a new run. Use a separate process for independent concurrent replays of the same battery.
