# Reproduce the schedulers

[Overview](../README.md) · [Layout](layout.md) · [Method and API](method.md) · [Experiment results](experiments.md) · [Daily example](walkthrough.md)

The checkout includes the two CSVs, model configurations and selection records. It contains no trained checkpoints. The supported path starts at the archived shortlist and trains locally. The course's hidden prices and leaderboard evaluator are unavailable.

## Set up a clean checkout

From the repository root, use Python 3.11 with the reference dependencies. The shell commands below use Bash.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python scripts/reproduce.py check
```

The [driver](../scripts/reproduce.py) verifies the byte-level SHA-256 checksums of the market CSVs, resolves the archived configuration hashes in [`configs/`](../configs/README.md) and checks the blend and seed paths against the [manifest](../saved_models/manifest.json). A successful check prints `Verified course CSVs and ensemble recipes` and the environment versions. Preserve the original CSV line endings. See [repository layout](layout.md) for where weights, records and generated outputs live.

| If you want to… | Install |
|---|---|
| Run a built scheduler with weights | [Inference dependencies](../requirements.txt) |
| Retrain, compare and replay | [Pinned reference environment](../requirements-reproduce.txt) |
| Explore historical controls and plots | [Experiment dependencies](../requirements-experiments.txt), plus LightGBM for its optional baseline |

## Compare forecasts

To reproduce the seven-day reference in Table 1 directly from the CSVs, run the first command. It solves all seven forward blocks without training a network. The second command trains the MSE, SPO+ and blend members and compares them with that reference on the same dates.

```bash
python scripts/reproduce.py benchmark --device cpu --split forward --baseline-only
python scripts/reproduce.py benchmark --device cpu --split forward
```

| `--split` | Training targets | Evaluation | Seeds per model |
|---|---|---|---|
| `forward` (default) | Expand from the first three development blocks | Seven later blocks, 198 days | 0, 1 |
| `dev` | Nine development blocks per fit, possibly including later dates | Ten omitted blocks, 282 days | 0, 1 |
| `holdout` | Fit once on all 282 development days | Three reserved blocks, 84 days | 0, 1, 2 |

[The benchmark](../experiments/reproduction/benchmark.py) fixes the selected blend and disables online corrections. Each contiguous evaluation block starts with 5 MWh and carries energy between days. Each day uses the previous seven observed days for history, even at block boundaries. Divide total realized revenue by the sum of block oracle revenues. A nonoptimal oracle stops the comparison. MAE weights every hour equally.

Results are in `results/reproduction/cpu/benchmark/<split>/`. The baseline writes `baseline.json`. The comparison writes `comparison.json` with versions, CSV hashes, seeds, training indices, config paths, evaluation days, daily revenue and summary metrics. Day indices start at zero on January 1. Keep the run directory with its JSON file. Running the same protocol again replaces those outputs.

For a quick integration check, add `--smoke`. This uses a single epoch and the first training set of the requested protocol, including all three test blocks for the hold-out. Smoke outputs live under `results/smoke/`. The `holdout` **stage** below instead compares six shortlisted entries per battery for model selection. Neither path reveals hidden leaderboard prices.

## Check the pipeline first

```bash
python -m unittest discover -s tests -v
python scripts/reproduce.py all --device cpu --smoke
python scripts/check_package.py --zip results/smoke/cpu/submission.zip
```

Smoke mode trains for one epoch per fit, runs the 84-day shortlist comparison, and replays both packaged schedulers for eight days. Check `results/smoke/cpu/replay.json` for the day count, revenue, update days and time skips. The package check tests imports and both entry points with training-only dependencies blocked. Smoke scores have no benchmark meaning. Root model files stay untouched.

## Build and evaluate

```bash
python scripts/reproduce.py all --device cpu
```

For CUDA training, substitute `cuda` for `cpu` in both commands and paths. Inference runs on CPU. The driver writes full outputs under `results/reproduction/<device>/`. The stages below can also be run individually, including `python scripts/reproduce.py train --device cpu`.

| Stage | What runs | Output in the device directory |
|---|---|---|
| `train` | Fit four members on 366 days for 100 epochs at seeds 0, 1 and 2, then package both tracks | `full/`, `combo.json`, `submission/`, `submission.zip` |
| `holdout` | Use archived development totals, refit shortlist members on 282 days, evaluate six candidates per battery on three separate blocks | `holdout.json` with daily scores |
| `replay` | Import the built package in an isolated interpreter and carry energy across 366 days. Requires `train` on the same device and mode | `replay.json` |
| `all` | Run the three stages above in order | All three sets of outputs |
| `selection` | Recompute development totals over ten folds with seeds 0 and 1, then repeat the three-seed hold-out comparison | `dev_totals.json`, `selection.json` |
| `online` | Refit members for the online comparisons across development, forward and reverse-time splits | `online.json` |

A full build also copies the 12 checkpoints into the root `saved_models/` **only if no** `member_*.pt` **files are present there**. To use a specific build, import from its extracted directory. The [replay driver](../scripts/replay.py) always uses the selected build. It fails on an online fallback or failed update. For a short replay without overwriting the annual replay record, use a separate copy of the package and its parent directory.

The ZIP contains inference weights, a [standalone guide](package.md) and code. It omits market CSVs. The [build script](../scripts/build_submission.py) replaces the output package directory and ZIP when rerun. Keep your own results outside generated directories.

### Optional selection and online experiments

```bash
python scripts/reproduce.py selection --device cpu --reuse
python scripts/reproduce.py online --device cpu --reuse
```

These are substantially larger runs. Use the same device and mode throughout. `--reuse` skips completed fits, so omit it after changing code, data or dependencies. A new selection result leaves the archived deployment recipe unchanged.

The [online comparison](../experiments/reproduction/online.py) recalculates clipping thresholds from development residuals. It compares the raw blend, bias corrections and tuning variants at the original and 0.7× price scales. Five longer scenarios reuse some dates, so the summary averages repeat observations within each block before averaging blocks. The deployment manifest retains its original thresholds. With `--smoke`, the online stage shortens runs and uses one development fold, one forward fold and the reverse set. Selection still visits all ten folds.

### Verify a full package

```bash
pkg=results/reproduction/cpu/submission.zip
python scripts/check_package.py --zip "$pkg"
python scripts/check_independent.py --zip "$pkg"
```

The [independent check](../scripts/check_independent.py) reads the CSVs separately, reconstructs the nine inputs, checks the battery equations, and runs stress cases including different initial energies, repeated calls and extreme price histories. It also checks checkpoint normalization statistics. The [input contract](method.md#calling-the-schedulers) explains history order and the sign convention.

## Interpreting a replay

All 366 days trained the full package. A full-year replay tests integration and feasibility on those same dates. For a performance comparison see [forward validation and hold-out results](experiments.md).

Historical 366-day checks from the project records, in USD with a full battery at the start, give a sense of numerical variation.

| Run | Lossless | Lossy |
|---|---:|---:|
| Original package | 120,381.66 | 108,525.27 |
| Same weights, macOS arm64, PyTorch 2.4.1 | 120,400.14 | 108,525.27 |
| Same weights, macOS arm64, PyTorch 2.14.0 | 120,422.32 | 108,525.27 |
| Retrained on CPU, macOS arm64, PyTorch 2.14.0 | 120,396.61 | 108,529.23 |

The CPU retrain used Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1 and pandas 3.0.5. The original weights are absent from this checkout. Numerical differences, solver ties and the online time budget can change the trajectory. None of these totals is a smoke-test target.

## Reading the research scripts

The numbered files in [`experiments/`](../experiments/README.md) record separate experiments. Some expect intermediate predictions and logs outside this checkout. Start with the supported driver above. Use a separate checkout for exploratory scripts that write into `results/`. Find the original IDs under the corresponding [research area](../experiments/README.md). Generated files retain their `results/<id>/` paths. See [repository layout](layout.md) for the full restore map.

| Question | Starting points |
|---|---|
| What can simple baselines and perfect forecasts earn? | [Oracle and baseline sweeps](../experiments/baselines/00_headroom.py) |
| Which training objective helps? | [Forecast architectures](../experiments/search/10_s1_configs.py), [decision losses](../experiments/search/20_s2_configs.py), [batched DP](../bess/training/dfl.py) |
| Can we bypass price prediction? | [Direct policies](../bess/baselines/imitation.py), [PPO](../bess/baselines/rl.py), [diffusion scenarios](../bess/baselines/diffusion.py) |
| Which models complement each other? | [Blend search](../experiments/selection/90h_combo.py), [hold-out comparison](../experiments/selection/91_holdout2.py), [selection rule](../bess/evaluation/selection.py) |
| How does the model age? | [Forward chaining](../experiments/robustness/100_forward.py), [online comparisons](../experiments/reproduction/online.py) |

<details>
<summary>Optional historical neural sweeps</summary>

The early S1–S5 searches span ten folds per configuration. S2b uses S1 checkpoints. These commands can take considerably longer than the final build.

```bash
set -e
device=cpu  # or cuda
python experiments/baselines/00_headroom.py
for exp in 10_s1 11_s1b 12_s1c 20_s2 21_s2b 30_s3 31_s3b 40_s4 50_s5; do
  python "experiments/search/${exp}_configs.py"
  pattern=chunk
  if [ "$exp" = 10_s1 ]; then pattern=neural; fi
  for config in results/"$exp"/configs/"$pattern"_*.json; do
    python experiments/run_cv.py --exp "$exp" --configs "$config" --mode dev --seeds 0,1 --device "$device"
  done
done
python experiments/aggregate.py
```

For later configuration families, [90c](../experiments/selection/90c_hpsearch_configs.py) generates the hyperparameter sweep, [90r1](../experiments/selection/90r1_configs.py) reads the earlier Transformer runs to prepare architecture and loss variants, and [90f](../experiments/selection/90f_rl_configs.py) defines the PPO controls. The corresponding experiment names are `90c_hpsearch`, `90d_moe`, `90e_embed`, `90g_lit` and `90f_rl`. Use the CV runner with each family's `configs/all.json` and seeds 0, 1 and 2 for PPO.

</details>
