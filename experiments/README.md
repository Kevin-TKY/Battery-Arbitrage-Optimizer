# Experiment catalog

[Local results](../docs/experiments.md) · [Setup and commands](../docs/reproduction.md) · [Package layout](../docs/layout.md)

## Start from the released data

Run commands from the repository root with [reproduction dependencies](../requirements-reproduce.txt). These workflows use the checked-in CSVs, configurations and selection records. They require no pre-existing run directories.

| Question | Command | Implementation |
|---|---|---|
| How close is a seven-day average to perfect foresight? | `python scripts/reproduce.py benchmark --baseline-only` | [Block scoring](reproduction/benchmark.py) |
| Does SPO+ improve revenue? | `python scripts/reproduce.py benchmark --split forward` | [Comparison](reproduction/benchmark.py) with `dev` and `holdout` alternatives |
| How does an error change a trade? | `python -m experiments.reproduction.walkthrough` | [December replay](reproduction/walkthrough.py) |
| How do price levels and hourly spreads affect revenue? | `python -m experiments.price_sensitivity.evaluate --split forward --device cpu` | [Analysis and hold-out results](../docs/experiments/price_sensitivity.md) · [Implementation](price_sensitivity/evaluate.py) |
| How was the blend chosen? | `python scripts/reproduce.py selection` | [Shortlist](reproduction/recipes.py) and [selection](reproduction/holdout.py) |
| When do online updates help? | `python scripts/reproduce.py online` | [Adaptation tests](reproduction/online.py) |
| How do I rebuild both schedulers? | `python scripts/reproduce.py all` | [Training and packaging](reproduction/training.py) |

For a quick test of a driver command, add `--device cpu --smoke`. The standalone December example always trains both networks for the full 100 epochs. See [generated outputs](../results/README.md).

## Research history

The numeric prefixes preserve the original experiment IDs. The shared [runner](run_cv.py) trains configurations, and the [aggregator](aggregate.py) collects results. Earlier outputs keep their original `results/<id>/` directories.

| Area | IDs | Studies |
|---|---|---|
| [Baselines](baselines/) | 00–05 | Oracle headroom, historical prices and low-cost controls |
| [Search](search/) | 10–51 | Forecast architectures, decision losses, direct policies, diffusion scenarios and multiday control |
| [Selection](selection/) | 70–95 | Perturbations, two hold-out comparisons, hyperparameters, blend search and package checks |
| [Robustness](robustness/) | 100–120 | Forward validation, terminal value, supply features and price transformations |
| [Online](online/) | 150–250 | Bias corrections, seasonal shifts, fine-tuning, candidate packaging and stress tests |

Phases 230, 240 and 250 now expose [lossy candidates](online/lossy_candidates.py), [lossless candidates](online/lossless_candidates.py) and [adaptation experiments](online/adaptation.py) as importable modules. The online reproduction workflow calls these original candidate factories directly.

## Running an earlier sweep

Install [experiment dependencies](../requirements-experiments.txt). Generate the phase 10 configurations before starting its first group of models.

```bash
python experiments/search/10_s1_configs.py
python experiments/run_cv.py --exp 10_s1 --configs results/10_s1/configs/neural_00.json --mode dev --seeds 0,1 --device cpu
```

Later sweeps may require intermediate predictions, checkpoints or logs from previous phases. The [archive resolver](archive.py) can supply the frozen selection records only. The two original cluster launchers (83 and 90) use `gpusched`. For local training use `run_cv.py` directly. The historical [phase 250 upload script](online/250_package.py) depends on an external course packaging helper and candidate ZIPs. Use [the supported builder](../scripts/build_submission.py) for a new package.
