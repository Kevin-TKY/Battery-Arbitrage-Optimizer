# Battery Arbitrage Optimizer

Day-ahead scheduling for a 5 MWh battery. Transformer ensembles forecast 24 hourly prices, then an LP or MILP chooses a feasible charge/discharge schedule. This combines two ECE 4800/5280 project submissions by **The Grateful Grid**.

| Entry point | Original submission | Online adjustment |
|---|---|---|
| [Lossless](schedule_lossless.py) | 455445380 | SPO+ fine-tuning on private model copies, then hourly bias correction |
| [Lossy](schedule_lossy.py) | 455317967 | Hourly bias correction with fixed network weights |

## Reproduce from a fresh clone

The two course CSVs, model recipes, blend weights and online settings are included. **Trained checkpoints are not in Git.** Run from the repository root with Python 3.11. No original server, scheduler, model downloads or GPU are required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python scripts/reproduce.py check
python scripts/reproduce.py all --device cpu
```

For a fast integration test, use `python scripts/reproduce.py all --device cpu --smoke` instead. It trains all seeds for **one epoch**, scores the 84 hold-out days, builds a separate package and runs both schedulers for eight days. It cannot supply production weights or benchmark scores.

If you are working from an exported submission ZIP instead of Git, use its bundled weights for inference. The two data files needed for training are in the repository, not in the ZIP.

Full outputs go to `results/reproduction/cpu/` (or `cuda/` with `--device cuda`). The ready-to-run package is `submission/` there, with a matching `submission.zip`. A fresh clone also receives the 12 generated weights in the root `saved_models/` directory. Existing root weights are **not** overwritten; replay always reads the newly built package. The smoke run uses `results/smoke/` instead.

For the full shortlist cross-validation and online experiments, run these additional commands after `all`:

```bash
python scripts/reproduce.py selection --device cpu --reuse
python scripts/reproduce.py online --device cpu --reuse
```

These stages train many more models. See [experiment details](#8-reproduction-protocol) for the splits, outputs and limits. The historical scores below are reference measurements, not guarantees of identical results on different hardware.

## 1. Entry points

The evaluator imports two root-level files. Each runs on its own; they share the `bess/` package and `saved_models/`.

| File | Function |
|---|---|
| `schedule_lossless.py` | `schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast, past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)` |
| `schedule_lossy.py` | `schedule_lossy(...)`, with the same nine arguments |

| Argument | Type / shape | Meaning |
|---|---|---|
| `month`, `day`, `weekday` | integers | today's date; weekday 1 = Sunday … 7 = Saturday |
| `initial_energy` | scalar, MWh | stored energy at the start of today, in [0, 5] |
| `days_remaining` | integer ≥ 0 | trading days after today (0 on the last day) |
| `net_load_forecast` | 24 × 1 | today's day-ahead net-load forecast |
| `past_net_load_forecasts`, `past_realized_net_load`, `past_realized_da_prices` | 24 × 7 each | row 1 = hour 00–01 … row 24 = hour 23–24; column 1 = yesterday … column 7 = seven days ago |

Scalars may be Python numbers, NumPy scalars or one-element arrays. The 24-hour forecast may be shaped (24,) or (24, 1).

Each function returns a NumPy array of shape (24, 1) holding finite MWh per hour: positive values charge, negative values discharge.

## 2. How a call works

`bess/deploy.py` runs these steps:

1. It checks the inputs: calendar ranges, `initial_energy` in [0, 5], shapes, and finite values.
2. It builds the model features from the nine arguments only.
3. It runs the saved forecasters on CPU and combines them with the frozen blend weights in `saved_models/manifest.json` (§7). Lossless uses fine-tuned copies of the networks (§2a). Both batteries apply a per-hour correction before dispatch (§§2a–2b).
4. It solves the daily problem on the combined 24-hour price forecast with HiGHS through SciPy. The lossless battery uses an LP (`scipy.optimize.linprog`). The lossy battery uses a MILP (`scipy.optimize.milp`) with η = 0.95 and charge/discharge binaries.
5. It clips the schedule hour by hour onto the battery limits, keeping a 1e-6 MWh margin inside them (`bess/battery.py: project`).
6. It re-checks the schedule against the official tolerance of 1e-7: SoC in [−1e-7, 5 + 1e-7] and |p| ≤ 2.5 + 1e-7.
7. It returns the (24, 1) array.

Models are loaded once from `saved_models/` and cached. Each battery keeps its own forecast residuals across consecutive days. Only lossless also keeps private copies of the networks, optimizer state and up to 100 revealed days for fine-tuning. There is no network access, and today's realized price and load are never inputs.

**Errors are raised, not hidden.** These conditions raise an exception:

- a missing or unreadable model file;
- a malformed input;
- a non-finite price forecast;
- a schedule that fails the final check.

An uncaught exception stops the evaluator run.

Online failures fall back to the raw forecast for the affected battery and clear its online state. Set `BESS_ONLINE_STRICT=1` to surface these errors during testing. If HiGHS returns no solution at all for a day, a grid dynamic program solves the same forecast instead. Its schedule is always feasible.

Earlier versions caught every exception and returned an all-zero schedule. That fallback has been removed: it once hid a lossy-package bug that returned zero schedules.

## 2a. In-run fine-tuning and hour-bias correction (lossless battery only)

The handout allows it: "During an evaluation run, your algorithm may update its models using information supplied by the evaluator."
Both steps use only the nine inputs the evaluator supplies. The realized price of a day is read the next day from column 1 of `past_realized_da_prices`.

- **Fine-tuning.** The package keeps private copies of the six lossless forecaster networks. Each day, the day revealed since the last call (its nine inputs, its realized price and its actual starting SoC) joins a replay buffer of the last 100 revealed days. A day whose peak |price| is more than 3 times the median daily peak of the six days before it is not added. Once the buffer has at least two days, subject to the runtime guard, every network takes 3 AdamW steps (learning rate 0.0001, weight decay 1e-4, gradient norm clipped at 1) on the SPO+ loss, the decision-focused loss also used in training. Each step uses 25 buffer days: the buffer is shuffled once a day and the steps take consecutive slices, wrapping around as needed (all buffer days while there are fewer than 25). Today's forecast is the frozen-weight combination of §7, computed on the tuned networks.
- **Hour-bias rule.** p′ = p̂ − 0.25 × r. Here p̂ is today's combined forecast from the tuned networks, and r is the per-hour mean of (p̂ − y) over the last m = 5 revealed days of this run, where each day's residual is first clipped hour by hour to ±23.30 USD/MWh. On the first day of a run there is no revealed day yet, so p′ = p̂.
- **Code.** `bess/online.py: SpoFineTuneBlend` (fine-tuning) with `HourBiasPlus` (correction) as its inner step, built in `bess/deploy.py: _make_online` and called from `_online_apply`. The setting is in `saved_models/manifest.json`: `"online_lossless": {"type": "spo_finetune", "lr": 0.0001, "steps": 3, "guard": 3.0, "buffer": 100, "minibatch": 25, "freeze_after": null, "seed": 0, "time_guard": [0.4, 2400], "inner": {"type": "hour_bias", "shrink": 0.25, "m": 5, "clip": 23.2987441522995}}`.
- **Run boundaries and determinism.** The state resets when a call is not the next calendar day with `days_remaining` one smaller: the shipped weights, fresh optimizers and the seeded random stream (dropout and shuffles) are restored, so a new run starts clean. A repeated call for the same day replays from a snapshot taken before the first one, so repeated calls give the same schedule. The update steps run on one thread. Two full local replays gave bit-identical schedules.
- **Runtime guard.** The package measures its own update time. On a day when the cumulative update time already exceeds 0.4 × 2,400 s × (days seen ÷ days in the run), the update is skipped; forecasting and the correction continue. Updates therefore cannot use more than about 16 of the 40 minutes on any machine. In the local replay the guard never triggered (§4).
- **Failure handling.** If an update step fails, the shipped weights are restored and tuning stops for the rest of the run; the hour-bias correction continues. If the whole in-run step fails, the uncorrected forecast is used and the state is cleared. It never returns zeros.
- **What the evidence shows and does not show.** This upload seeks upside; it is not a proven improvement. Compared with the hour-bias correction alone (the previous upload), on the same days and solver:
  - On the 10 dev folds, where the networks had seen the neighbouring weeks of the tested block, full-batch fine-tuning at this learning rate **lowered** revenue (−176 USD over 282 days), and on the 7 forward folds it was −35 USD over 198 days (`scripts/240_last.py`).
  - On five 84-day runs whose networks were trained only on other blocks, at 0.7 × the 2024 price spread, the packaged rule gained +17.4 USD per 28-day block (9 distinct blocks, positive in 7 of 9; the full-batch rule +18.5). Chained past 84 days, up to 196 run days, the blocks after day 84 gained +14.4 USD per block (4 distinct blocks). The gain grows with how long ago the networks' training data ended (`scripts/250_explore.py`).
  - Passing the leading team needs about +13.1 USD per block at that spread. Whether the test period resembles the stale runs or the dev folds is unknown; pooled over both, the expected change is near zero. Runs longer than 196 days were not tested.
- **Local 2024 replay** (in-sample, 366 days from a full battery): 120,381.66 USD with this package, 120,575.44 USD with the hour-bias correction alone, 120,595.75 USD for the shipped package. All three are in-sample: the networks were trained on these days, and here they are also fine-tuned on them, so this number only shows that the run completes and is stable. It is 194 USD below the correction alone, the same direction as on the dev folds, where the networks had also seen the tuned days. 129 of the 366 days get a different schedule.

## 2b. Online hour-bias correction (lossy battery only)

Lossy keeps the original network weights and applies the correction directly to the combined forecast.

- **Rule.** p′ = p̂ − 0.25 × r. Here p̂ is today's combined 24-hour forecast before correction, and r is the per-hour mean of (p̂ − y) over the last m = 5 days of this run whose price is already revealed. y is the realized price of that day, read the next day from column 1 of `past_realized_da_prices`. Before averaging, each day's residual (p̂ − y) is clipped hour by hour to ±17.84 USD/MWh, so one extreme-price day cannot drag the correction for the following five days. On the first day of a run there is no revealed day yet, so p′ = p̂.
- **Code.** `bess/online.py: HourBiasPlus` (a subclass of `HourBias`, with `OnlineBase`), called from `bess/deploy.py: _online_apply`. The setting is in `saved_models/manifest.json`: `"online_lossy": {"type": "hour_bias", "shrink": 0.25, "m": 5, "clip": 17.838400490197756}`.
- **Run boundaries.** The state resets when a call is not the next calendar day with `days_remaining` one smaller, so a new run starts clean. A repeated call for the same day replays from a snapshot taken before the first one, so repeated calls give the same schedule. If the correction itself fails, the raw forecast is used and the state is cleared; it never returns zeros.
- **How it was chosen.** Several online wrappers were screened on the 10 dev folds and the 7 forward-chained folds (phase 150) and on multi-block forward runs (phase 170). The final ranking (phase 190) pooled one value per 28-day block (n = 10), scaled to the test length and price spread. For this track it gives mean +64 USD, sd 73, P(gain > 0) = 0.81, positive in 7 of 10 blocks. This ranking is a rule for choosing what to upload, not a proven effect. Against the uncorrected blend the correction changes the dev total by −80 USD (noise ruler 100) and the forward total by +17 USD (ruler 211); both are within noise.
- **The clip.** The clip level 17.84 USD/MWh is the 0.95 quantile of the absolute out-of-fold residual of the lossy blend on the 282 development days. It was compared with the unclipped correction on the same dev folds, forward folds and multi-block runs (`scripts/230_last.py`), one value per 28-day block: it changes the schedule on about 5% of the days, the dev total by +42 USD and the forward total by +31 USD, positive in 4 of 10 blocks and zero or slightly negative in the rest. These differences are within noise; the clip is a choice between two near-identical settings, not a proven effect.
- **Local 2024 replay** (in-sample, 366 days from a full battery): 108,525.27 USD with the correction, 108,550.16 USD for the shipped package. Both numbers are in-sample: the models were trained on these days.

## 3. Battery model

- Capacity: 5 MWh. Hourly limits: −2.5 to +2.5 MWh.
- Lossless: s′ = s + p.
- Lossy: s′ = s + 0.95·max(p, 0) + min(p, 0)/0.95.
- The evaluator starts the battery full and carries SoC between days. There is no terminal requirement, and energy left at the end earns nothing.
- Each daily problem therefore maximizes that day's forecast revenue, with no value on the end-of-day state.

## 4. Runtime and resources

The original evaluator limited each battery run to 40 minutes, four CPUs and 6 GB RAM. These are **inference** limits, not training estimates. The original lossless run took 573 seconds (538 seconds updating the networks); the baseline lossy time reported in the source submissions was 9.3 seconds. The per-solve time limit in the manifest is separate. Execution time, numerical rounding and online update skips depend on the machine.

## 5. Dependencies

- [requirements-reproduce.txt](requirements-reproduce.txt) pins NumPy, SciPy and PyTorch to the original reported versions, plus pandas for the data loader. The original submission reported Python 3.10.10; the reproduction workflow also runs on Python 3.11.
- [requirements.txt](requirements.txt) lists the three inference dependencies with compatible ranges.
- [requirements-experiments.txt](requirements-experiments.txt) adds scikit-learn and matplotlib for historical controls and plots. LightGBM is only used by an optional exploratory baseline. None of those extras is required by the reproduction commands above.

## 6. Package layout

```
schedule_lossless.py, schedule_lossy.py   entry points
bess/                                     shared package: battery.py (limits, projection, validation), solvers.py (LP/MILP/DP),
                                          deploy.py (inference), features.py, models.py, combo.py, data.py, train.py, dfl.py, cv.py, ...
saved_models/manifest.json                tracked inference recipe; member_00.pt ... member_11.pt are generated
scripts/                                  data processing, training, cross-validation, selection, build and check scripts
results/                                  the selection records and final member configs (small JSON files; see §8)
data/                                     original training_data.csv and initial_history.csv (not needed for inference)
requirements*.txt, README.md
```

## 7. Models and manifest

`saved_models/manifest.json` has a `"combo"` entry per battery with these fields:

- `spec`: a frozen weighted combination of logical members and a day-type anchor.
- `members`: maps each logical name to the files of its 3 seeds.
- `sources`: the training checkpoint each file was copied from.
- `dev_name`: the name of the selected combination.

The top-level settings select the online strategy independently for each battery:

- `online_lossless` (§2a): the in-run steps of §2a, `{"type": "spo_finetune", "lr": 0.0001, "steps": 3, "guard": 3.0, "buffer": 100, "minibatch": 25, "freeze_after": null, "seed": 0, "time_guard": [0.4, 2400], "inner": {"type": "hour_bias", "shrink": 0.25, "m": 5, "clip": 23.2987441522995}}`.
- `online_lossy` (§2b): `{"type":"hour_bias","shrink":0.25,"m":5,"clip":17.838400490197756}`.
- `candidate` (source manifest only): the merged package name, build time and source submissions.

The top-level `members` list is empty: every model is reached through `combo`. Each `member_XX.pt` holds `{"state", "norm", "cfg"}`:

- `state`: the PyTorch weights;
- `norm`: normalisation statistics computed from the 366 training days only;
- `cfg`: the architecture and training configuration.

| Files | Model | Seeds | Used by |
|---|---|---|---|
| member_00–02 | `dfl_44` | 0, 1, 2 | lossless (0.375), lossy (0.25) |
| member_03–05 | `e5fourier_dfl` | 0, 1, 2 | lossless (0.5) |
| member_06–08 | `e1full_mse` | 0, 1, 2 | lossy (0.375) |
| member_09–11 | `tl_spo_a0.5` | 0, 1, 2 | lossy (0.125) |
| — (no file) | same-weekday-type mean of the 7 past prices | — | lossless (0.125), lossy (0.25) |

## 8. Reproduction protocol

[The reproduction driver](scripts/reproduce.py) accepts a stage, `--device cpu|cuda`, `--smoke` and `--reuse`. It verifies SHA-256 hashes of the original CSVs and resolves the checkpoint paths in [final_combo2.json](results/final_combo2.json) against the hashes of the [model configurations](results/90_full/configs/). Use the same device and mode across commands. By default each fit starts from its seed. `--reuse` skips completed seed files; omit it after changing code or dependencies. Partial fits are never loaded.

| Stage | Computation | Main outputs under the device directory |
|---|---|---|
| `check` | Verify original data and configuration hashes; no training | Console only |
| `train` | Train the four selected networks on 366 days, 100 epochs each, seeds 0, 1, 2. Package both online strategies. | `full/`, `submission/`, `submission.zip` |
| `holdout` | Refit the six shortlisted strategies per battery on 282 development days. Use archived dev totals to identify the dev winner. Score the three held-out blocks independently. | `holdout.json` |
| `replay` | Import only the rebuilt package. Replay all 366 days from full charge, carrying energy between days. Fail on an online fallback or failed update. | `replay.json` |
| `all` | Run train, holdout and replay, in that order | All of the above |
| `selection` | Recompute the shortlist's dev totals with **10 leave-one-block-out folds** (seeds 0 and 1), then redo the 3-seed hold-out comparison and selection rule. | `dev_totals.json`, `selection.json` |
| `online` | Refit the winning members for 10 dev folds, 7 forward folds and the reverse-time training set. Compare online variants at original and 0.7× price scale. | `online.json` |

**Data and splits.** [initial_history.csv](data/initial_history.csv) provides the preceding seven days and [training_data.csv](data/training_data.csv) contains 8,784 hourly observations for 2024. The [loader](bess/data.py) creates 13 chronological blocks of 28 days, with the tail in the last block. Zero-based blocks 3, 7 and 11 are the 84-day hold-out. Normalisation is fitted on training indices only. Each independent block starts full. Known history is part of the input; the current day's realized prices and loads are not.

**Selection.** The candidates, their order and original scores are preserved in [entrants.json](results/91_holdout2/entrants.json) and [holdout2.json](results/91_holdout2/holdout2.json). The two previous blends come from phase 90a and the rank/MoE configurations from phase 90r1. Each hold-out fit uses the same 282 days for all three blocks, so it is trained once per seed. [The original selection rule](bess/selection.py) uses 2,000 paired moving-block bootstrap resamples of length seven with RNG seed 0. It compares challengers with the dev winner, plain Transformer and seven-day mean. The three blocks are **not** evaluated with full-year weights. Re-running selection reports a new pick but never silently changes the archived deployment recipe.

**Online learning.** [The online driver](scripts/reproduce_online.py) recalculates clipping thresholds from the 95th percentile of absolute out-of-fold errors. It reuses the phase 230, 240 and 250 candidate implementations, including the raw blend (W0), five-day correction (W1), analog and clipped corrections, full-batch SPO+ and the 25-day minibatch variant. It scores the five 84-day scenarios REV, LONG3, STL, STALE4 and STALE5, plus the three lossless chains across hold-out gaps. The summary averages repeated observations of the same block before averaging across blocks. Training and scoring dates are checked for overlap. The packaged model instead uses the original frozen thresholds in [manifest.json](saved_models/manifest.json). With `--smoke`, online uses one dev fold, one forward fold, the reverse set and shortened runs; selection still visits all ten folds.

**Scope.** The supported workflow reproduces the final training, shortlist comparison, online experiments and annual replay. It starts from the archived shortlist, not the initial search across every research idea. The original 54 GB research archive, private preregistration notes and external GPU queue are not part of these two submissions. Historical numbered scripts are retained for provenance; some require those intermediate artifacts (e.g. the phase 190 raw logs or the old lossless-only zip builder). They are not a sequence to run from a clean clone. The supported commands above regenerate their own inputs without those files.

### Optional: earlier strategy searches

The following Bash commands run the original S1–S5 neural searches with the local interpreter instead of the original GPU queue. This is a large, optional sweep, not needed for the final package. S1 must finish before the S2b warm starts. Every configuration trains on ten folds. Use a dedicated checkout for exploratory runs so later scripts cannot overwrite archived selection tables.

```bash
set -e
device=cpu  # or cuda
python scripts/00_headroom.py
for exp in 10_s1 11_s1b 12_s1c 20_s2 21_s2b 30_s3 31_s3b 40_s4 50_s5; do
  python "scripts/${exp}_configs.py"
  pattern=chunk
  if [ "$exp" = 10_s1 ]; then pattern=neural; fi
  for config in results/"$exp"/configs/"$pattern"_*.json; do
    python scripts/run_cv.py --exp "$exp" --configs "$config" --mode dev --seeds 0,1 --device "$device"
  done
done
python scripts/aggregate.py
```

For individual phase-90 families after that sweep, generate the configuration files with `python scripts/90c_hpsearch_configs.py`, `python scripts/90r1_configs.py` and `python scripts/90f_rl_configs.py`. Run `scripts/run_cv.py` as above with `--exp` set to `90c_hpsearch`, `90d_moe`, `90e_embed`, `90g_lit` or `90f_rl` and `--configs results/<exp>/configs/all.json`. Use seeds 0,1,2 for PPO. These are separate exploratory reruns, not prerequisites for the shortlist.

## 9. Local checks

After `train` or `all`, choose the appropriate device directory:

```bash
pkg=results/reproduction/cpu/submission.zip
python scripts/89_cleanenv_check.py --zip "$pkg"
python scripts/96_independent_check.py --zip "$pkg"
```

The first test imports both schedulers without training-only libraries. The second independently reads the CSVs, checks input shapes, dates, feasibility, stress cases and normalization statistics, and replays both batteries for the full year. The ZIP includes the trained models for local use, but not the CSVs or submission metadata. Use the repository checkout for training and validation.

**Interpretation.** The annual replay is in-sample, not a test of generalization. Even with the original weights, the operating system, CPU kernels, PyTorch version and online time guard can change the lossless trajectory. Retraining on CPUs is not expected to reproduce GPU checkpoints byte for byte.

The following replays used the **same original checkpoints** (not tracked) on the same course data. Both macOS runs used Python 3.11.16 and finished without failed updates or time skips.

| Environment | Lossless USD | Lossy USD |
|---|---:|---:|
| Original submission report | 120,381.66 | 108,525.27 |
| macOS arm64, reference dependencies (PyTorch 2.4.1) | 120,400.14 | 108,525.27 |
| macOS arm64, PyTorch 2.14.0 / NumPy 2.4.6 / SciPy 1.17.1 | 120,422.32 | 108,525.27 |

**From-scratch check (no original weights).** In a clean copy on macOS arm64 with Python 3.11.16, PyTorch 2.14.0, NumPy 2.4.6, SciPy 1.17.1 and pandas 3.0.5, CPU training completed all 12 fits (four models × three seeds × 100 epochs). The rebuilt ZIP passed the isolated import test. A 366-day replay of the rebuilt package earned **$120,396.61 lossless** and **$108,529.23 lossy**, with 358 fine-tuning days, no failed updates and no time skips. These are in-sample checks, not targets for the hold-out or the one-epoch smoke test. To run just this workflow after installation:

```bash
python scripts/reproduce.py train --device cpu
python scripts/89_cleanenv_check.py --zip results/reproduction/cpu/submission.zip
python scripts/reproduce.py replay --device cpu
```

## 10. Method summary

The original selection used a second look at the hold-out. The deployed method is predict-then-optimize with a small forecast combination.

**Lossless.** The 24-h price forecast blends three parts, then the exact daily LP is solved:

- 0.375 × `dfl_44`;
- 0.5 × `e5fourier_dfl`;
- 0.125 × the mean of the last 7 revealed days with the same weekday type.

`dfl_44` is a small 2-layer `today_linear` Transformer (d = 64, dropout 0). It is trained with the decision-focused SPO+ loss mixed with 0.5 MSE. `e5fourier_dfl` has the same architecture with Fourier hour features, trained with the SPO+ loss.

**Lossy.** The forecast blends four parts, then the daily MILP is solved with η = 0.95:

- 0.125 × `tl_spo_a0.5`;
- 0.25 × `dfl_44`;
- 0.375 × `e1full_mse`;
- 0.25 × the same-weekday-type 7-day mean.

`tl_spo_a0.5` is a `today_linear` Transformer trained with SPO+ (through the lossless proxy battery) mixed with 0.5 MSE. `e1full_mse` is an MSE-trained Transformer whose today-token carries per-hour baseline channels: the 7-day mean, standard deviation and median, yesterday's price, the net-load anomaly and the same-weekday mean.

**In-run steps (lossless, this package).** The lossless networks are fine-tuned in-run on the revealed days with the SPO+ loss, and the combined forecast is corrected by the per-hour bias of the last 5 revealed days (residuals clipped at ±23.30 USD/MWh), shrunk by 0.25 (§2a).

**In-run step (lossy).** The combined forecast receives the same five-day correction with residuals clipped at ±17.84 USD/MWh, without fine-tuning (§2b).

Every neural member is a 3-seed ensemble retrained on all 366 days. The blend weights were frozen on the dev folds and never fitted on the hold-out.

**Local evidence for the original blends, before online adjustments.** On 2024 data, the 84 hold-out days were never used for tuning; this was the second and last look.

| Comparison | Lossless | Lossy |
|---|---|---|
| Hold-out revenue | 31,825 USD (97.5 % of perfect foresight) | 29,210 USD (97.5 %) |
| vs. the plain `tf_03` forecaster | +587 USD, 95 % CI [+54, +1,629] | +598 USD, CI [+112, +1,532] |
| vs. the 7-day-mean baseline | +149 USD, CI [−11, +303] | +203 USD, CI [+54, +352] |

The intervals are paired 7-day block-bootstrap 95 % CIs.

The entrants of this look were chosen on the dev folds, so these intervals carry selection bias. On forward-chained folds, gains over the 7-day mean shrink by half or more. The expected edge on another year is 0 to +1 %.

## AI assistance

Claude (Anthropic), an AI assistant, was used:

- to write the research code: the `bess/` package, the data-processing, training and evaluation scripts, and the two scheduler entry points;
- to run and log the experiments;
- to carry out the statistical analysis and model selection: paired block-bootstrap confidence intervals, hold-out comparisons and the final-pick rule;
- to prepare and check this submission package;
- to draft the internal experiment records and this README.

All team members reviewed the original method and code. The written course report is authored by the team.

OpenAI Codex combined the two submission configurations, added the reproduction workflow and updated this README.
