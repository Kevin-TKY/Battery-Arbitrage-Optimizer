"""Compare the archived entrants using the original selection rule."""

import numpy as np

from bess.evaluation.rollout import run_rollout
from bess.evaluation.scoring import pto_scheduler
from bess.evaluation.selection import select
from bess.forecasting import blend as combo
from bess.market.data import cv_folds, split
from bess.optimization.solvers import oracle_full
from bess.paths import ROOT

from .recipes import SEEDS, read, shortlist, write
from .training import train


def score_blocks(market, folders, tag, seeds, blocks, recipes, aliases):
    fns = {
        n: combo.CachedForecast(combo.load_forecast_fn(d, tag, seeds)) for n, d in folders.items()
    }
    scores = {}
    for b, entrants in recipes.items():
        ctx = combo.Context({a: fns[n] for a, n in aliases[b].items()}, hist_days=2)
        scores[b] = {}
        for name, spec in entrants.items():
            _, fn = combo.build(spec, ctx, b)
            scores[b][name] = np.concatenate(
                [
                    run_rollout(pto_scheduler(fn, b), market, days, b)["daily_revenue"]
                    for days in blocks
                ]
            )
    return scores


def holdout(market, configs, args, out):
    configs, recipes, aliases = shortlist(configs)
    names = {n for members in aliases.values() for n in members.values()}
    if args.stage == "selection":
        dev = {b: {name: 0.0 for name in row} for b, row in recipes.items()}
        for i, (days, test) in enumerate(cv_folds()):
            tag = f"dev_fold_{i}"
            folders = train(configs, names, days, tag, (0, 1), args, out / "online")
            scores = score_blocks(market, folders, tag, (0, 1), [test], recipes, aliases)
            for b, rows in scores.items():
                for name, daily in rows.items():
                    dev[b][name] += float(daily.sum())
        write(out / "dev_totals.json", dev)
    else:
        archive = read(ROOT / "records/91_holdout2/holdout2.json")["batteries"]
        dev = {
            b: {r["entrant"]: r["dev_total"] for r in entry["rows"]} for b, entry in archive.items()
        }

    sp = split(market.n_days)
    # Identical training indices and seeds in all three blocks. Reset SoC for each block.
    folders = train(configs, names, sp["dev_days"], "holdout", SEEDS, args, out)
    blocks = sp["holdout_blocks"]
    scores = score_blocks(market, folders, "holdout", SEEDS, blocks, recipes, aliases)
    rng = np.random.default_rng(0)
    results = {}
    for b, rows in scores.items():
        base = np.concatenate(
            [
                run_rollout(pto_scheduler(combo.mean7_fn, b), market, d, b)["daily_revenue"]
                for d in blocks
            ]
        )
        oracle = sum(
            oracle_full(market.trading_prices()[d], b, time_limit=300)["revenue"] for d in blocks
        )
        results[b] = select(b, rows, dev[b], base, oracle, rng)
        results[b]["daily"] = {name: daily.tolist() for name, daily in rows.items()}
        results[b]["daily"]["mean7"] = base.tolist()
        print("Holdout", b, results[b]["pick"], flush=True)
    stage = "selection" if args.stage == "selection" else "holdout"
    write(
        out / f"{stage}.json",
        {"dev_scores": "retrained" if stage == "selection" else "archived", "batteries": results},
    )
