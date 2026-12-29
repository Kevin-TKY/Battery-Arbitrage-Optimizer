# Frozen training recipes

These JSON files are the member configurations used by the deployed blend and by the December walkthrough.

| File | Members |
|---|---|
| `final_members.json` | Plain MSE (`tf_03`), pure SPO+ (`tl_spo_a0`) and mixed loss (`tl_spo_a0.5`) |
| `final_members2_dfl_44.json` | Shared `dfl_44` member |
| `final_members2_e5fourier_dfl.json` | Lossless `e5fourier_dfl` member |
| `final_members2_e1full_mse.json` | Lossy `e1full_mse` member |

`scripts/reproduce.py` hashes each recipe and matches it to the provenance folders recorded in `records/final_combo2.json`. The original training outputs lived under `results/90_full/<name>_<hash>/`. Retrain from these files; do not edit them if you want the archived hashes to match.

The walkthrough uses the first two recipes. The lossy deployment uses the mixed-loss model alongside two other neural models and a day-type anchor.
