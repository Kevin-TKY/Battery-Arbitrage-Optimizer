# Repository layout

[Overview](../README.md) · [Method](method.md) · [Experiments](experiments.md) · [Reproduction](reproduction.md)

The checkout separates the deployed scheduler, the frozen training inputs, and the numbered research trail. Experiment IDs such as `10_s1` and `90_full` stay unchanged so a later run can write into the same `results/<id>/` folders.

```
Battery-Arbitrage-Optimizer/
├── schedule_lossless.py      Official lossless entry point
├── schedule_lossy.py         Official lossy entry point
├── bess/                     Shared forecasting, solving and deployment package
├── saved_models/             Deployment manifest and generated checkpoints
├── data/                     Course market CSVs
├── configs/                  Frozen member recipes used by the final blend
├── records/                  Frozen selection and build records
├── scripts/                  Reproduce, package, replay and verify
├── experiments/              Reproduction workflows and historical studies by topic
├── tests/                    Battery, learning, evaluation and trace checks
├── results/                  Generated training runs, scores and packages
├── docs/                     Method, evidence, walkthrough and figures
└── requirements*.txt         Inference, reproduction and experiment environments
```

## Runtime

The course evaluator imports `schedule_lossless` and `schedule_lossy` from the repository root. Both call `bess.deploy`, which reads `saved_models/manifest.json`. Keep those three locations stable if you rebuild a package.

`saved_models/*.pt` files are generated locally and stay out of Git. After a full `python scripts/reproduce.py train`, the driver copies the twelve member checkpoints into `saved_models/` only when that directory has no existing `member_*.pt` files.

## Frozen inputs

| Path | Role |
|---|---|
| `data/training_data.csv`, `data/initial_history.csv` | Byte-identical course files. `scripts/reproduce.py check` verifies their SHA-256 hashes. |
| `configs/final_members*.json` | Training recipes for the four neural members and the walkthrough pair. |
| `records/final_combo2.json` | Frozen blend weights and historical checkpoint provenance. |
| `records/final_build2.json` | Second-look hold-out pick and the original packaging command. |
| `records/90h_combo/table.json` | Member aliases used by later blend and stress scripts. |
| `records/91_holdout2/` | Shortlist and hold-out scores that selected the deployed blend. |
| `saved_models/manifest.json` | Blend, online settings and `saved_models/member_XX.pt` paths. |

The provenance strings inside the frozen JSON files still mention `results/90_full/<name>_<hash>/ckpt/...`. Those paths are the original training folders. Recreate them by retraining from `configs/`; the supported driver does that automatically.

## Generated outputs

`results/` holds regenerated work only:

- `results/reproduction/<device>/` and `results/smoke/<device>/` from the supported driver
- `results/<experiment-id>/` from the numbered research scripts
- `results/walkthrough/` from the December example

Do not commit those folders. The frozen copies that the checkout needs are in `configs/` and `records/`.

## Code

| Package | Responsibility |
|---|---|
| [market](../bess/market/) | CSV validation, the nine observations, time splits and feature engineering |
| [forecasting](../bess/forecasting/) | Transformer architectures, inference, forecast blending and online adaptation |
| [optimization](../bess/optimization/) | Physical constraints, LP, MILP, energy grids and perfect-foresight oracles |
| [training](../bess/training/) | Fitting loops, batched dynamic programming and decision-focused losses |
| [evaluation](../bess/evaluation/) | Forecast scoring, chronological rollouts, fold runners and paired selection |
| [baselines](../bess/baselines/) | Classical models, imitation learning, diffusion and PPO controls |
| [deploy.py](../bess/deploy.py) | Manifest loading, input validation, state management and dispatch |

The [driver](../scripts/reproduce.py) delegates to [reproduction workflows](../experiments/reproduction/). For example, the benchmark loads verified recipes, fits models on specified day indices and passes forecasts to the same scoring routine for both batteries. The scheduler ZIP includes the nested `bess` package and the two root entry points. It runs without `experiments/`, `scripts/` or any market CSV.

## Finding earlier experiments

The [catalog](../experiments/README.md) maps historical IDs to research areas. The phase 10 generator now runs as `python experiments/search/10_s1_configs.py`. The fold runner and aggregator remain at `experiments/run_cv.py` and `experiments/aggregate.py`.

The original phase 89 and 96 checks are now `scripts/check_package.py` and `scripts/check_independent.py`. Research scripts that call [record_path](../experiments/archive.py) prefer regenerated `results/` files and fall back to archived `records/`. The supported reproduction driver reads the frozen recipes and selection inputs directly. Intermediate predictions, candidate packages and the original GPU queue are outside this checkout.
