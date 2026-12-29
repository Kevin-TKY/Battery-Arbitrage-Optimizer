# Frozen selection records

These files are the archived outputs of the second hold-out look and the final packaging decision. They are inputs to `scripts/reproduce.py`. Regenerated copies, if you rerun the research scripts, go to `results/`.

| File | Contents |
|---|---|
| `90h_combo/table.json` | Blend search table and the member alias map (`cbest`, `ebest`, `tlspo`, …) |
| `91_holdout2/entrants.json` | Six hold-out entrants per battery |
| `91_holdout2/holdout2.json` | Hold-out totals, paired intervals and the selection rule outcome |
| `final_combo2.json` | Frozen blend weights and historical checkpoint provenance |
| `final_build2.json` | Selected names, hold-out totals and the original packaging command |

Checkpoint paths inside these files still use the original `results/90_full/<name>_<hash>/ckpt/full_seed{0,1,2}.pt.final` layout. Those checkpoints are not stored in Git. `scripts/reproduce.py train` rebuilds equivalent members from `configs/` and writes a new package under `results/reproduction/`.
