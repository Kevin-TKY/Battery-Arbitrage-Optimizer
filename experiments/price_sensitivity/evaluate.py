"""Train fold models, cache forecasts and run the price-sensitivity diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

from bess.evaluation.rollout import run_rollout
from bess.forecasting import blend
from bess.market.data import load_market
from bess.optimization.battery import eta_of, validate
from bess.optimization.solvers import oracle_full
from bess.paths import RESULTS, ROOT
from experiments.reproduction.benchmark import protocol
from experiments.reproduction.recipes import DATA, recipes, write
from experiments.reproduction.training import train

from .diagnostics import (
    ORACLE_LABEL,
    dispatch_day,
    oracle_level_correct,
    paired_block_bootstrap_ci,
    uniform_shift,
)
from .metrics import forecast_metrics, spearman
from .plots import bars_oracle_correction, lines_shift_sensitivity, scatter_level_vs_spread

CONFIG_PATH = Path(__file__).with_name("config.json")
BATTERIES = ("lossless", "lossy")


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def day_of(market, obs):
    hits = np.where((market.month == obs["month"]) & (market.dom == obs["day"]))[0]
    hits = [i for i in hits if i >= 7]
    return int(hits[0]) - 7


def forecast_fn(market, pred_by_day):
    def fn(obs_list):
        rows = [pred_by_day[day_of(market, obs)] for obs in obs_list]
        return np.stack(rows)[:, None, :, None]

    return fn


def output_root(args):
    base = RESULTS / ("smoke" if args.smoke else "price_sensitivity") / args.device / args.split
    base.mkdir(parents=True, exist_ok=True)
    return base


def seeds_for(split):
    return (0, 1, 2) if split == "holdout" else (0, 1)


def cache_path(out, tag, name):
    path = out / "cache" / tag
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{name}.npz"


def save_pred(path, days, pred):
    np.savez(path, days=np.asarray(days, dtype=int), pred=np.asarray(pred, dtype=float))


def load_pred(path):
    data = np.load(path)
    return {int(d): row for d, row in zip(data["days"], data["pred"])}


def predict_days(market, days, fn):
    obs = [market.obs(int(d), 5.0, 0) for d in days]
    pred = fn(obs)
    return np.stack([np.asarray(row[0, :, 0], dtype=float) for row in pred])


def array_forecast(market, days, pred):
    lookup = {int(d): row for d, row in zip(days, pred)}

    def fn(obs_list):
        rows = [lookup[day_of(market, obs)] for obs in obs_list]
        return np.stack(rows)[:, None, :, None]

    return fn


def score_rollout(market, days, battery, pred, terminal=None, s0=5.0):
    fn = array_forecast(market, days, pred)
    if terminal is None:
        result = run_rollout(
            _pto(fn, battery),
            market,
            days,
            battery,
            s0=s0,
        )
        return result
    daily = []
    actions = []
    revenues = []
    for i, day in enumerate(days):
        obs = market.obs(int(day), s0, 0)
        prices = pred[i]
        solved = dispatch_day(prices, s0, battery, terminal=terminal)
        actual = market.trading_prices()[int(day)]
        revenues.append(float(-(actual * solved["actions"]).sum()))
        actions.append(solved["actions"])
        daily.append(solved)
        validate(solved["actions"], s0, eta_of(battery))
    return {
        "daily_revenue": np.asarray(revenues),
        "actions": np.asarray(actions),
        "total_revenue": float(np.sum(revenues)),
        "end_energy": float(s0),
    }


def _pto(fn, battery):
    from bess.evaluation.scoring import pto_scheduler

    return pto_scheduler(fn, battery)


def block_oracle(market, days, battery):
    result = oracle_full(market.trading_prices()[days], battery)
    if result["status"] != "optimal":
        raise RuntimeError(f"{battery} oracle failed on day {days[0]}: {result['status']}")
    return float(result["revenue"])


def daily_fixed_oracle(market, days, battery, s0):
    total = 0.0
    for day in days:
        prices = market.trading_prices()[int(day)]
        solved = dispatch_day(prices, s0, battery, terminal=s0)
        total += float(-(prices * solved["actions"]).sum())
    return total


def schedule_stats(base_actions, other_actions, base_obj, other_obj, action_tol, obj_tol):
    changed = []
    ties = []
    abs_change = []
    for a0, a1, o0, o1 in zip(base_actions, other_actions, base_obj, other_obj):
        delta = np.max(np.abs(a1 - a0))
        abs_change.append(float(np.mean(np.abs(a1 - a0))))
        raw = delta > action_tol
        tie = raw and abs(o1 - o0) <= obj_tol
        changed.append(raw)
        ties.append(tie)
    n = len(changed)
    return {
        "schedule_change_rate": float(np.mean(changed)) if n else 0.0,
        "tie_rate": float(np.mean(ties)) if n else 0.0,
        "mean_abs_dispatch_change": float(np.mean(abs_change)) if n else 0.0,
    }


def collect_actions(market, days, battery, pred, terminal=None, s0=5.0):
    result = score_rollout(market, days, battery, pred, terminal=terminal, s0=s0)
    objectives = []
    if terminal is None:
        s = s0
        for i, day in enumerate(days):
            solved = dispatch_day(pred[i], s, battery)
            objectives.append(solved["objective"])
            s = float(solved["energies"][-1])
    else:
        for i, day in enumerate(days):
            objectives.append(dispatch_day(pred[i], s0, battery, terminal=terminal)["objective"])
    result["objectives"] = np.asarray(objectives)
    return result


def ci_sum(diff, days, cfg):
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    return paired_block_bootstrap_ci(
        diff, days, rng, block=cfg["bootstrap"]["block"], reps=cfg["bootstrap"]["reps"]
    )


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    cfg = load_config()
    configs, aliases, specs = recipes()
    market = load_market()
    seeds = seeds_for(args.split)
    out = output_root(args)
    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "pandas": pd.__version__,
        "device": args.device,
        "smoke": args.smoke,
        "split": args.split,
        "seeds": list(seeds),
        "online": False,
        "csv_sha256": DATA,
    }
    write(out / "environment.json", env)
    torch.set_num_threads(2)

    model_days = {name: [] for name in cfg["models"]}
    model_pred = {name: [] for name in cfg["models"]}
    model_actual = []
    eval_days = []
    fold_records = []
    deploy = {cond: {name: {b: [] for b in BATTERIES} for name in cfg["models"]} for cond in ("free", "fixed")}
    actions = {cond: {name: {b: [] for b in BATTERIES} for name in cfg["models"]} for cond in ("free", "fixed")}
    objectives = {cond: {name: {b: [] for b in BATTERIES} for name in cfg["models"]} for cond in ("free", "fixed")}
    oracles = {cond: {b: 0.0 for b in BATTERIES} for cond in ("free", "fixed")}

    fits = list(protocol(args.split, market.n_days))
    if args.smoke:
        fits = fits[:1]

    for tag, train_days, tests in fits:
        eval_block = np.concatenate(tests)
        if np.intersect1d(train_days, eval_block).size:
            raise ValueError(f"Training and evaluation days overlap in {tag}")
        print(f"{tag}: train {len(train_days)} days, evaluate {len(eval_block)}", flush=True)
        folders = train(configs, cfg["neural_models"], train_days, tag, seeds, args, out / "fits")
        members = {}
        for name, folder in folders.items():
            path = cache_path(out, tag, name)
            if args.reuse and path.is_file():
                members[name] = load_pred(path)
            else:
                fn = blend.CachedForecast(blend.load_forecast_fn(folder, tag, seeds))
                pred = predict_days(market, eval_block, fn)
                save_pred(path, eval_block, pred)
                members[name] = {int(d): row for d, row in zip(eval_block, pred)}
        # Rebuild arrays in evaluation order.
        member_arrays = {
            name: np.stack([members[name][int(d)] for d in eval_block]) for name in cfg["neural_models"]
        }
        fold_pred = {
            "mean7": predict_days(market, eval_block, blend.mean7_fn),
            "daytype": predict_days(market, eval_block, blend.daytype_fn),
            **member_arrays,
        }
        ctx = {
            "lossless": {
                "cbest": array_forecast(market, eval_block, fold_pred["dfl_44"]),
                "ebest": array_forecast(market, eval_block, fold_pred["e5fourier_dfl"]),
            },
            "lossy": {
                "tlspo": array_forecast(market, eval_block, fold_pred["tl_spo_a0.5"]),
                "cbest": array_forecast(market, eval_block, fold_pred["dfl_44"]),
                "ebest": array_forecast(market, eval_block, fold_pred["e1full_mse"]),
            },
        }
        for battery, alias in (("lossless", "blend_lossless"), ("lossy", "blend_lossy")):
            _, fn = blend.build(specs[battery]["spec"], blend.Context(ctx[battery], hist_days=2), battery)
            fold_pred[alias] = predict_days(market, eval_block, fn)

        actual = market.trading_prices()[eval_block]
        eval_days.extend(eval_block.tolist())
        model_actual.append(actual)
        for name in cfg["models"]:
            model_days[name].extend(eval_block.tolist())
            model_pred[name].append(fold_pred[name])

        # Hold-out blocks are separated by development days. Score each contiguous block on its own.
        block_preds = {}
        offset = 0
        for test in tests:
            n = len(test)
            block_preds[tuple(test.tolist())] = {
                name: fold_pred[name][offset : offset + n] for name in cfg["models"]
            }
            offset += n
            for battery in BATTERIES:
                oracles["free"][battery] += block_oracle(market, test, battery)
                oracles["fixed"][battery] += daily_fixed_oracle(
                    market, test, battery, cfg["fixed_soc"]
                )
        fold_records.append(
            {
                "fit": tag,
                "train_days": train_days.tolist(),
                "eval_days": eval_block.tolist(),
                "blocks": [test.tolist() for test in tests],
            }
        )

        for name in cfg["models"]:
            for battery in BATTERIES:
                for cond, terminal, s0 in (("free", None, 5.0), ("fixed", cfg["fixed_soc"], cfg["fixed_soc"])):
                    daily_parts, action_parts, objective_parts = [], [], []
                    for test in tests:
                        pred = block_preds[tuple(test.tolist())][name]
                        scored = collect_actions(
                            market, test, battery, pred, terminal=terminal, s0=s0
                        )
                        daily_parts.append(scored["daily_revenue"])
                        action_parts.append(scored["actions"])
                        objective_parts.append(scored["objectives"])
                    deploy[cond][name][battery].append(np.concatenate(daily_parts))
                    actions[cond][name][battery].append(np.concatenate(action_parts))
                    objectives[cond][name][battery].append(np.concatenate(objective_parts))

    days = np.asarray(eval_days, dtype=int)
    actual = np.concatenate(model_actual)
    summary = {
        "split": args.split,
        "label": "local chronological evaluation; online adaptation disabled",
        "oracle_diagnostic": ORACLE_LABEL,
        "holdout_note": (
            "The hold-out blocks participated in model selection and are not an independent test set."
            if args.split == "holdout"
            else None
        ),
        "environment": env,
        "fits": fold_records,
        "days": days.tolist(),
        "oracles": oracles,
        "models": {},
    }

    metric_rows = []
    correction_rows = []
    shift_rows = []
    ensemble_rows = []

    for name in cfg["models"]:
        pred = np.concatenate(model_pred[name])
        metrics = forecast_metrics(pred, actual)
        model_row = {"forecast": metrics, "conditions": {}}
        for cond in ("free", "fixed"):
            cond_row = {}
            for battery in BATTERIES:
                daily = np.concatenate(deploy[cond][name][battery])
                revenue = float(daily.sum())
                oracle = oracles[cond][battery]
                cond_row[battery] = {
                    "revenue_usd": revenue,
                    "oracle_pct": 100 * revenue / oracle if oracle else None,
                    "daily_revenue": daily.tolist(),
                }
            model_row["conditions"][cond] = cond_row
        summary["models"][name] = model_row
        metric_rows.append({"model": name, **metrics,
                            "lossless_revenue": model_row["conditions"]["free"]["lossless"]["revenue_usd"],
                            "lossy_revenue": model_row["conditions"]["free"]["lossy"]["revenue_usd"],
                            "lossless_oracle_pct": model_row["conditions"]["free"]["lossless"]["oracle_pct"],
                            "lossy_oracle_pct": model_row["conditions"]["free"]["lossy"]["oracle_pct"]})

        corrected = oracle_level_correct(pred, actual)
        corr_metrics = forecast_metrics(corrected, actual)
        corr = {"label": ORACLE_LABEL, "forecast": corr_metrics, "conditions": {}}
        for cond, terminal, s0 in (("free", None, 5.0), ("fixed", cfg["fixed_soc"], cfg["fixed_soc"])):
            corr["conditions"][cond] = {}
            for battery in BATTERIES:
                pieces = []
                offset = 0
                for record in fold_records:
                    for block in record["blocks"]:
                        block = np.asarray(block)
                        n = len(block)
                        scored = collect_actions(
                            market,
                            block,
                            battery,
                            corrected[offset : offset + n],
                            terminal=terminal,
                            s0=s0,
                        )
                        pieces.append(scored["daily_revenue"])
                        offset += n
                daily = np.concatenate(pieces)
                original = np.asarray(model_row["conditions"][cond][battery]["daily_revenue"])
                delta = daily - original
                lo, hi = ci_sum(delta, days, cfg)
                corr["conditions"][cond][battery] = {
                    "revenue_usd": float(daily.sum()),
                    "delta_usd": float(delta.sum()),
                    "delta_oracle_pp": 100 * float(delta.sum()) / oracles[cond][battery],
                    "ci": [lo, hi],
                    "daily_revenue": daily.tolist(),
                }
            corr["conditions"][cond]["delta_gap_lossy_minus_lossless"] = (
                corr["conditions"][cond]["lossy"]["delta_usd"]
                - corr["conditions"][cond]["lossless"]["delta_usd"]
            )
        summary["models"][name]["oracle_correction"] = corr
        correction_rows.append(
            {
                "model": name,
                "lossless_original": model_row["conditions"]["free"]["lossless"]["revenue_usd"],
                "lossless_corrected": corr["conditions"]["free"]["lossless"]["revenue_usd"],
                "lossless_delta": corr["conditions"]["free"]["lossless"]["delta_usd"],
                "lossy_original": model_row["conditions"]["free"]["lossy"]["revenue_usd"],
                "lossy_corrected": corr["conditions"]["free"]["lossy"]["revenue_usd"],
                "lossy_delta": corr["conditions"]["free"]["lossy"]["delta_usd"],
                "delta_gap": corr["conditions"]["free"]["delta_gap_lossy_minus_lossless"],
                "lossless_ci_low": corr["conditions"]["free"]["lossless"]["ci"][0],
                "lossless_ci_high": corr["conditions"]["free"]["lossless"]["ci"][1],
                "lossy_ci_low": corr["conditions"]["free"]["lossy"]["ci"][0],
                "lossy_ci_high": corr["conditions"]["free"]["lossy"]["ci"][1],
            }
        )

        shift_block = {"label": "controlled uniform shift of the forecast only", "conditions": {}}
        for cond, terminal, s0 in (("free", None, 5.0), ("fixed", cfg["fixed_soc"], cfg["fixed_soc"])):
            shift_block["conditions"][cond] = {}
            for battery in BATTERIES:
                base_daily = np.asarray(model_row["conditions"][cond][battery]["daily_revenue"])
                base_actions = np.concatenate(actions[cond][name][battery])
                base_obj = np.concatenate(objectives[cond][name][battery])
                series = []
                for delta in cfg["shifts"]:
                    shifted = uniform_shift(pred, delta)
                    pieces = []
                    act_pieces = []
                    obj_pieces = []
                    offset = 0
                    for record in fold_records:
                        for block in record["blocks"]:
                            block = np.asarray(block)
                            n = len(block)
                            scored = collect_actions(
                                market,
                                block,
                                battery,
                                shifted[offset : offset + n],
                                terminal=terminal,
                                s0=s0,
                            )
                            pieces.append(scored["daily_revenue"])
                            act_pieces.append(scored["actions"])
                            obj_pieces.append(scored["objectives"])
                            offset += n
                    daily = np.concatenate(pieces)
                    stats = schedule_stats(
                        base_actions,
                        np.concatenate(act_pieces),
                        base_obj,
                        np.concatenate(obj_pieces),
                        cfg["tie_action_tol"],
                        cfg["tie_objective_tol"],
                    )
                    change = daily - base_daily
                    lo, hi = ci_sum(change, days, cfg)
                    series.append(
                        {
                            "shift": delta,
                            "revenue_usd": float(daily.sum()),
                            "delta_usd": float(change.sum()),
                            "ci": [lo, hi],
                            **stats,
                        }
                    )
                    shift_rows.append(
                        {
                            "model": name,
                            "condition": cond,
                            "battery": battery,
                            "shift": delta,
                            "revenue_usd": float(daily.sum()),
                            "delta_usd": float(change.sum()),
                            **stats,
                        }
                    )
                shift_block["conditions"][cond][battery] = series
        summary["models"][name]["shifts"] = shift_block

    # Experiment D and descriptive correlations.
    correlations = {}
    for metric in (
        "mae",
        "daily_mean_mae",
        "demeaned_mae",
        "pairwise_spread_mae",
        "pairwise_ranking_accuracy",
        "top2_hit_rate",
        "bottom2_hit_rate",
    ):
        correlations[metric] = {
            battery: spearman(
                [summary["models"][name]["forecast"][metric] for name in cfg["models"]],
                [
                    summary["models"][name]["conditions"]["free"][battery]["revenue_usd"]
                    for name in cfg["models"]
                ],
            )
            for battery in BATTERIES
        }
    summary["correlations_spearman"] = correlations
    summary["correlations_note"] = (
        "Descriptive only. The model set is small and the blends share members."
    )

    for battery in BATTERIES:
        left = np.asarray(summary["models"]["blend_lossless"]["conditions"]["free"][battery]["daily_revenue"])
        right = np.asarray(summary["models"]["blend_lossy"]["conditions"]["free"][battery]["daily_revenue"])
        gap = left - right
        lo, hi = ci_sum(gap, days, cfg)
        left_c = np.asarray(
            summary["models"]["blend_lossless"]["oracle_correction"]["conditions"]["free"][battery]["daily_revenue"]
        )
        right_c = np.asarray(
            summary["models"]["blend_lossy"]["oracle_correction"]["conditions"]["free"][battery]["daily_revenue"]
        )
        gap_c = left_c - right_c
        lo_c, hi_c = ci_sum(gap_c, days, cfg)
        ensemble_rows.append(
            {
                "battery": battery,
                "lossless_blend_minus_lossy_blend": float(gap.sum()),
                "ci_low": lo,
                "ci_high": hi,
                "corrected_gap": float(gap_c.sum()),
                "corrected_ci_low": lo_c,
                "corrected_ci_high": hi_c,
                "lossless_blend_daily_mean_mae": summary["models"]["blend_lossless"]["forecast"]["daily_mean_mae"],
                "lossy_blend_daily_mean_mae": summary["models"]["blend_lossy"]["forecast"]["daily_mean_mae"],
                "lossless_blend_demeaned_mae": summary["models"]["blend_lossless"]["forecast"]["demeaned_mae"],
                "lossy_blend_demeaned_mae": summary["models"]["blend_lossy"]["forecast"]["demeaned_mae"],
                "lossless_blend_spread_mae": summary["models"]["blend_lossless"]["forecast"]["pairwise_spread_mae"],
                "lossy_blend_spread_mae": summary["models"]["blend_lossy"]["forecast"]["pairwise_spread_mae"],
            }
        )
    summary["ensemble"] = ensemble_rows

    # Pairwise MSE vs SPO+ revenue.
    mse = np.asarray(summary["models"]["tf_03"]["conditions"]["free"]["lossless"]["daily_revenue"])
    spo = np.asarray(summary["models"]["tl_spo_a0"]["conditions"]["free"]["lossless"]["daily_revenue"])
    summary["mse_vs_spo"] = {}
    for battery in BATTERIES:
        diff = (
            np.asarray(summary["models"]["tl_spo_a0"]["conditions"]["free"][battery]["daily_revenue"])
            - np.asarray(summary["models"]["tf_03"]["conditions"]["free"][battery]["daily_revenue"])
        )
        lo, hi = ci_sum(diff, days, cfg)
        summary["mse_vs_spo"][battery] = {"spo_minus_mse": float(diff.sum()), "ci": [lo, hi]}

    write(out / "summary.json", summary)
    write_csv(out / "metrics.csv", metric_rows)
    write_csv(out / "oracle_correction.csv", correction_rows)
    write_csv(out / "shifts.csv", shift_rows)
    write_csv(out / "ensemble.csv", ensemble_rows)

    fig_dir = ROOT / "docs/figures/price_sensitivity"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scatter_level_vs_spread(metric_rows, fig_dir / f"{args.split}_level_vs_spread.svg", args.split)
    bars_oracle_correction(correction_rows, fig_dir / f"{args.split}_oracle_correction.svg", args.split)
    lossless_series = summary["models"]["tf_03"]["shifts"]["conditions"]["free"]
    lines_shift_sensitivity(
        {
            "shifts": cfg["shifts"],
            "lossless": [row["delta_usd"] for row in lossless_series["lossless"]],
            "lossy": [row["delta_usd"] for row in lossless_series["lossy"]],
        },
        fig_dir / f"{args.split}_shift_sensitivity.svg",
        args.split,
        "tf_03",
    )
    # Also plot the two blends, still without dropping models from the tables.
    for alias in ("blend_lossless", "blend_lossy"):
        series = summary["models"][alias]["shifts"]["conditions"]["free"]
        lines_shift_sensitivity(
            {
                "shifts": cfg["shifts"],
                "lossless": [row["delta_usd"] for row in series["lossless"]],
                "lossy": [row["delta_usd"] for row in series["lossy"]],
            },
            fig_dir / f"{args.split}_shift_{alias}.svg",
            args.split,
            alias,
        )
    print(f"Results: {out / 'summary.json'}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("forward", "holdout"), default="forward")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu")
    run(args)


if __name__ == "__main__":
    main()
