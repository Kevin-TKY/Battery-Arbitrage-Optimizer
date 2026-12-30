# Price level versus relative price accuracy

This note reports a controlled follow-up to the observation that a uniform +7.43 USD/MWh shift of `e5fourier_dfl` left lossless revenue unchanged and reduced lossy revenue by 30 USD. The hypotheses below were treated as open questions. The deployed schedulers, frozen recipes and published README numbers were left unchanged.

**Oracle Diagnostic — Not Deployable.** Experiment B uses the realized daily mean price. Those corrected forecasts are not a deployable model and are not used in training.

The hold-out blocks were inspected during model selection. Hold-out numbers are a robustness check, not an independent test set. Forward and hold-out results are reported separately.

## Protocol

| Item | Forward | Hold-out |
|---|---|---|
| Folds | 7 expanding folds | One fit on 282 development days |
| Evaluation days | 198 | 84, in three reserved blocks |
| Seeds | 0, 1 | 0, 1, 2 |
| Training | Earlier development blocks only | Development days only |
| Online updates | Off | Off |
| Start of each block | 5 MWh, energy carried within the block | Same |

Models: seven-day hourly mean, day-type mean, `tf_03`, `tl_spo_a0`, `tl_spo_a0.5`, `dfl_44`, `e5fourier_dfl`, `e1full_mse`, the frozen lossless blend and the frozen lossy blend. Both blends were scored on both batteries. Full-year checkpoints were not used.

Run the following commands from the repository root after [setting up the environment](../reproduction.md).

```bash
python -m experiments.price_sensitivity.evaluate --split forward --device cpu
python -m experiments.price_sensitivity.evaluate --split holdout --device cpu
```

The [published tables](price_sensitivity/) summarize the full runs. Local outputs go to `results/price_sensitivity/` for full runs and `results/smoke/` for a one-epoch check of the first fold with `--smoke`. Use `--reuse` to reload completed fits and cached forecasts.

Both modes regenerate the selected split’s SVG files in `docs/figures/price_sensitivity/`. Run the check in a separate working copy to keep the published figures intact.

Ranking accuracy excludes hour pairs whose realized prices differ by at most `1e-9`. A predicted tie on a non-tied pair counts as a miss. Top-2 and bottom-2 ties break toward the earlier hour.

Paired moving-block bootstrap: block length 7, 2,000 replicates, seed 0, 95% intervals. Blocks stay inside contiguous evaluation segments and do not cross fold gaps.

## Experiment A — error decomposition

Forward, 198 days:

| Model | MAE | Daily mean MAE | Demeaned MAE | Spread MAE | Rank acc. | Lossless USD | Lossy USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seven-day mean | 8.58 | 7.76 | 6.25 | 8.37 | 0.912 | 58,900 | 52,976 |
| Day-type mean | 8.31 | 7.47 | 5.93 | 7.96 | 0.913 | 58,858 | 53,344 |
| `tf_03` | 6.55 | 4.36 | 5.87 | 7.96 | 0.928 | 59,059 | 53,214 |
| `tl_spo_a0` | 26.24 | 23.79 | 8.04 | 10.86 | 0.927 | 58,828 | 52,353 |
| `tl_spo_a0.5` | 7.24 | 3.87 | 6.71 | 9.16 | 0.926 | 58,775 | 52,981 |
| `dfl_44` | 7.36 | 4.74 | 6.28 | 8.49 | 0.927 | 58,861 | 53,242 |
| `e5fourier_dfl` | 26.31 | 23.99 | 8.37 | 11.36 | 0.928 | 59,296 | 52,906 |
| `e1full_mse` | 6.06 | 4.29 | 5.06 | 6.81 | 0.930 | 59,363 | 53,593 |
| Lossless blend | 14.25 | 12.32 | 6.75 | 9.16 | 0.931 | 59,519 | 53,475 |
| Lossy blend | 5.91 | 4.15 | 5.03 | 6.82 | 0.933 | 59,596 | 53,893 |

Hold-out, 84 days:

| Model | MAE | Daily mean MAE | Demeaned MAE | Spread MAE | Rank acc. | Lossless USD | Lossy USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seven-day mean | 9.66 | 8.47 | 7.94 | 10.66 | 0.921 | 31,675 | 29,007 |
| Day-type mean | 10.13 | 8.93 | 8.24 | 10.93 | 0.920 | 31,274 | 28,668 |
| `tf_03` | 5.60 | 3.63 | 5.04 | 7.03 | 0.933 | 31,245 | 28,609 |
| `tl_spo_a0` | 13.58 | 12.66 | 6.11 | 8.24 | 0.931 | 31,633 | 28,947 |
| `tl_spo_a0.5` | 6.26 | 4.31 | 5.35 | 7.37 | 0.930 | 31,285 | 28,702 |
| `dfl_44` | 5.83 | 4.04 | 4.91 | 6.72 | 0.932 | 31,816 | 29,177 |
| `e5fourier_dfl` | 13.62 | 12.23 | 6.74 | 8.93 | 0.935 | 31,819 | 29,070 |
| `e1full_mse` | 5.18 | 3.72 | 4.21 | 5.78 | 0.940 | 31,737 | 29,158 |
| Lossless blend | 8.84 | 7.38 | 5.49 | 7.41 | 0.939 | 31,837 | 29,164 |
| Lossy blend | 5.59 | 4.17 | 4.68 | 6.48 | 0.942 | 31,795 | 29,208 |

![Forward daily-mean MAE against pairwise spread MAE](../figures/price_sensitivity/forward_level_vs_spread.svg)

Pure SPO+ models have much larger level error on both splits. Their demeaned and pairwise-spread errors are also larger than the MSE models, not smaller. Ranking accuracy is similar across the neural models. On the forward split, `tl_spo_a0` earned 231 USD less than `tf_03` on the lossless battery (95% CI −1,199 to 394) and 862 USD less on the lossy battery (CI −1,898 to −94). On the hold-out split the same comparison favored SPO+ by 389 USD lossless (CI 1 to 1,127) and 338 USD lossy (CI −65 to 1,023). The revenue ranking of MSE and SPO+ therefore depends on the split.

Spearman correlations between model-level metrics and revenue are descriptive only. On the forward split, lossy revenue lined up more closely with spread MAE (−0.78) than with daily-mean MAE (−0.55). On the hold-out split those correlations were weaker.

## Experiment B — oracle daily-mean correction

After replacing each day's forecast mean with the realized mean, lossless revenue did not change for any model on either split, under both the deployed free terminal SoC and the fixed 2.5/2.5 MWh control. Lossy revenue did change.

Forward, deployed SoC rule, lossy revenue change after correction:

| Model | Delta USD | 95% CI |
|---|---:|---|
| `tl_spo_a0` | +640 | [315, 1,016] |
| `e5fourier_dfl` | +495 | [211, 782] |
| Lossless blend | +232 | [84, 426] |
| Seven-day mean | −120 | [−298, −4] |
| `dfl_44` | −91 | [−141, −31] |
| Lossy blend | −36 | [−99, 18] |
| `tf_03` | −5 | [−59, 44] |

Hold-out lossy changes were smaller. `e5fourier_dfl` gained 78 USD (CI 0.4 to 131). The lossy blend lost 50 USD (CI −123 to −11). Correcting a large level error does not always raise revenue: the original bias can sometimes help the lossy schedule.

![Forward revenue change after oracle level correction](../figures/price_sensitivity/forward_oracle_correction.svg)

## Experiment C — uniform forecast shifts

A constant added to every hour of the forecast, with realized prices unchanged:

- Fixed initial and terminal SoC of 2.5 MWh: lossless revenue was unchanged for every tested shift on both splits.
- Deployed free terminal SoC: lossless revenue was unchanged for shifts from −10 to +30 USD/MWh. A −30 USD/MWh shift did change some lossless schedules and revenue, so the deployed lossless problem is not fully shift-invariant.
- Lossy revenue moved under the same shifts. For `tf_03` on the forward split, +20 USD/MWh changed lossy revenue by −496 USD and left lossless revenue unchanged.

![Forward revenue sensitivity of tf_03 to uniform price shifts](../figures/price_sensitivity/forward_shift_sensitivity.svg)

Schedule changes that preserved the forecast objective within `1e-6` were recorded as possible solver ties. The revenue comparison uses realized prices, so a tie that changes the realized schedule can still change scored revenue.

## Experiment D — the two frozen blends

| Split | Battery | Lossless blend − lossy blend | After oracle correction |
|---|---|---|---|
| Forward | Lossless | −77 USD, CI [−221, 56] | unchanged |
| Forward | Lossy | −418 USD, CI [−643, −196] | −150 USD, CI [−263, 7] |
| Hold-out | Lossless | +42 USD, CI [−46, 97] | unchanged |
| Hold-out | Lossy | −44 USD, CI [−146, 28] | +19 USD, CI [−84, 85] |

On the forward split the lossy blend had much smaller daily-mean MAE (4.15 versus 12.32) and spread MAE (6.82 versus 9.16). After removing daily-mean error, the lossy-battery gap shrank and its interval included zero. That is consistent with level error contributing to the forward gap. It does not identify why each member received its weight. On the hold-out split the original lossy-battery gap was already small and the interval included zero before correction.

## Hypothesis status

| Hypothesis | Status |
|---|---|
| H1. Objectives differ in level versus spread accuracy | Supported as a descriptive difference. Pure SPO+ models are far worse on daily-mean error. They are not better on demeaned or spread MAE in these two splits. |
| H2. SPO+ trades level accuracy for better arbitrage-relevant shape | Not supported as stated. Level error is larger, but spread and demeaned errors are also larger. The revenue advantage appears on the hold-out split and not on the forward split. |
| H3. The lossy battery is more sensitive to price-level error | Supported. Oracle correction and uniform shifts move lossy revenue and leave lossless revenue unchanged except under a large negative shift with free terminal SoC. |
| H4. Level error helps explain the different blend weights | Partially consistent on the forward split only. The evidence is not strong enough to explain each member weight, and the hold-out gap is inconclusive. |

The earlier +7.43 shift result is compatible with H3. These experiments do not show that SPO+ buys better relative-price forecasts by giving up level accuracy.
