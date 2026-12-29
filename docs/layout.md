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
├── experiments/              Numbered research scripts, grouped by original ID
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

| Path | Contents |
|---|---|
| `bess/` | Data loader, features, models, SPO+ training, solvers, online updates, deployment |
| `scripts/` | Supported commands: `reproduce.py`, `replay.py`, `build_submission.py`, package checks |
| `experiments/` | Historical search, hold-out, robustness and online studies. See [experiments/README.md](../experiments/README.md). |

Research scripts that need an archived selection file look first in `results/` and then in `records/`. That lets a fresh clone reuse the frozen records, while a full rerun can overwrite the live copies under `results/`.

## Restore map

Historical commands used `python scripts/<name>.py`. The same files now live at `python experiments/<name>.py`. Experiment IDs, config hashes and `results/<id>/` outputs are unchanged.

| Original location | Current location |
|---|---|
| `scripts/10_s1_configs.py` and the other numbered research files | `experiments/` |
| `scripts/run_cv.py`, `scripts/aggregate.py` | `experiments/run_cv.py`, `experiments/aggregate.py` |
| `scripts/89_cleanenv_check.py` | `scripts/check_package.py` |
| `scripts/96_independent_check.py` | `scripts/check_independent.py` |
| `results/90_full/configs/` | `configs/` |
| `results/final_combo2.json`, `results/91_holdout2/`, `results/90h_combo/table.json` | `records/` |
| `submission_README.md` | `docs/package.md` |
| `data/README.txt` | `data/README.md` |

The original preregistration notes, intermediate checkpoints and the full search archive were never part of this checkout. Recreate the intermediate `results/<id>/` trees by running the scripts in [experiments/README.md](../experiments/README.md).
