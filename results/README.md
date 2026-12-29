# Generated results

This directory is the workspace for training runs, scores and packages. Git ignores its contents except this note.

| Path | Produced by |
|---|---|
| `results/smoke/<device>/` | `python scripts/reproduce.py all --smoke` |
| `results/reproduction/<device>/` | `python scripts/reproduce.py all` |
| `results/walkthrough/` | `python -m experiments.reproduction.walkthrough` |
| `results/reproduction/<device>/benchmark/<split>/` | `python scripts/reproduce.py benchmark --split forward`, `dev` or `holdout` |
| `results/<experiment-id>/` | The matching script in `experiments/` |

Frozen recipes and selection records live in `configs/` and `records/`, not here. After a full build, inspect `results/reproduction/<device>/submission/` rather than assuming the root `saved_models/` directory was overwritten.
