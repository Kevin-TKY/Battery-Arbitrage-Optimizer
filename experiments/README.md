# Research experiments

[Repository layout](../docs/layout.md) · [Reproduction](../docs/reproduction.md) · [Evidence](../docs/experiments.md)

These scripts are the original numbered research trail. They keep their experiment IDs, write into `results/<id>/`, and can rebuild the search that produced the frozen records in `configs/` and `records/`.

The supported way to rebuild the deployed schedulers is still `python scripts/reproduce.py`. Use this directory when you need the earlier sweeps, hold-out looks, robustness checks or online studies.

## Restore the experimental process

Run commands from the repository root. Install [experiment dependencies](../requirements-experiments.txt) first. Several later scripts expect intermediate `results/<id>/` folders from earlier stages.

1. **Baselines.** `00_headroom.py`, `01_naive_family.py`, `05_s5_cheap.py`.
2. **Phase 1 search.** Generate configs, then train with `run_cv.py`:
   - `10_s1`, `11_s1b`, `12_s1c` forecast architectures
   - `20_s2`, `21_s2b` decision-focused losses
   - `30_s3`, `31_s3b` direct policies
   - `40_s4` diffusion scenarios
   - `50_s5`, `51_s5_online` horizon-2 MPC and early online checks
3. **Hold-out and combinations.** `70_robustness.py`, then `80`–`85` for the first hold-out look and strategy combinations.
4. **Phase 2 selection.** `90_*` searches, `90h_combo.py`, `91_holdout2.py`, then `93_final_build2.py`.
5. **Later studies.** `100` robustness and forward chaining, `110` supply features, `120` price-augmentation readout, `150`–`250` online packaging.

A full historical restore regenerates `results/`. The checkout already contains the frozen selection snapshot, so you can inspect the deployed blend without repeating every sweep.

```bash
python scripts/reproduce.py check
python experiments/00_headroom.py
python experiments/10_s1_configs.py
python experiments/run_cv.py --exp 10_s1 --configs results/10_s1/configs/neural_00.json --mode dev --seeds 0,1 --device cpu
```

The original command for a numbered file was `python scripts/<name>.py`. Use `python experiments/<name>.py` now. `results/<id>/` is still the output directory.

## Catalog

| Stage | Scripts | Writes |
|---|---|---|
| Shared runner | `run_cv.py`, `aggregate.py`, `90_launch.py`, `83_holdout_launch.py`, `archive.py` | `results/<exp>/`, `results/aggregate_dev.csv` |
| Baselines | `00_headroom.py`, `01_naive_family.py`, `05_s5_cheap.py` | `results/00_headroom/`, related ledgers |
| Phase 1 configs | `10_s1_configs.py` … `50_s5_configs.py`, `51_s5_online.py` | `results/<id>/configs/` |
| First hold-out | `70_robustness.py`, `80_holdout_configs.py`, `81_holdout_analysis.py`, `81b_pick_sensitivity.py`, `82_holdout_online.py`, `84_quant_combo.py`, `85_holdout_combo.py` | `results/70_robustness/`, `results/80_holdout/`, `results/84_quant_combo/` |
| Phase 2 | `90_nested_score.py`, `90a_generalization.py`, `90c_*.py`, `90f_rl_configs.py`, `90h_*.py`, `90r1_configs.py`, `91_holdout2.py`, `93_final_build2.py`, `94_e2e_check2.py`, `95_a5_shipped.py` | `results/90*/`, `results/91_holdout2/`, `results/final_combo2.json` |
| Phase 3–4 | `100_*.py`, `110_*.py`, `120_r2_forward.py`, `lib100.py` | `results/100_*/`, `results/110_*/`, `results/120_r2_forward/` |
| Online packaging | `150_*.py`, `170_*.py`, `190_score.py`, `230_last.py`, `240_last.py`, `250_*.py`, `lib150.py`, `lib170.py`, `lib180.py`, `lib190.py` | `results/150_online/`, `results/170_online/`, `candidates/` |

`archive.py` resolves a selection file from `results/` when a rerun has written it, otherwise from `records/`.

## What this checkout does not contain

The original GPU server kept preregistration notes, per-fold predictions and the full checkpoint archive under `results/`. Those generated files are absent here. Recreate them with the scripts above, or use `scripts/reproduce.py` if you only need the deployed members, the shortlist comparison and the online study.

`250_package.py` still expects `scripts/build_final_zips.py` and the original candidate zips from the course upload. That packaging helper was not part of this repository.
