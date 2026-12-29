"""Compare fixed forecasts on the three local protocols from Table 1."""

import numpy as np

from bess.evaluation.scoring import evaluate_forecaster
from bess.forecasting import blend
from bess.market.data import cv_folds, forward_folds, split
from bess.optimization.solvers import oracle_full

from .recipes import DATA, SEEDS, write
from .training import train


def protocol(name, n_days):
    """Yield a training set and one or more independent evaluation blocks."""
    if name == "holdout":
        parts = split(n_days)
        yield "holdout", parts["dev_days"], parts["holdout_blocks"]
    elif name == "dev":
        for i, (days, test) in enumerate(cv_folds(n_days)):
            yield f"dev_fold_{i}", days, [test]
    elif name == "forward":
        for i, (days, test) in enumerate(forward_folds(n_days), 3):
            yield f"fwd_{i}", days, [test]
    else:
        raise ValueError(name)


def score_block(market, days, battery, methods):
    """Each method and the multi-day oracle start the block with a full battery."""
    optimum = oracle_full(market.trading_prices()[days], battery)
    if optimum["status"] != "optimal":
        raise RuntimeError(f"{battery} oracle for day {days[0]}: {optimum['status']}")
    scores = {}
    for name, fn in methods.items():
        result = evaluate_forecaster(fn, market, days, batteries=(battery,))
        scores[name] = {
            "mae": result["mae"],
            "daily_revenue": result[battery]["daily_revenue"].tolist(),
        }
    return {"days": days.tolist(), "oracle_usd": float(optimum["revenue"]), "methods": scores}


def summarize(blocks):
    """Weight MAE by hours and divide total revenue by total oracle revenue."""
    days = sum(len(block["days"]) for block in blocks)
    oracle = sum(block["oracle_usd"] for block in blocks)
    methods = {}
    for name in blocks[0]["methods"]:
        total = sum(sum(b["methods"][name]["daily_revenue"]) for b in blocks)
        mae = sum(b["methods"][name]["mae"] * len(b["days"]) for b in blocks) / days
        methods[name] = {"mae": mae, "revenue_usd": total, "oracle_pct": 100 * total / oracle}
    return {"days": days, "oracle_usd": oracle, "methods": methods}


def benchmark(market, configs, aliases, specs, args, out, env):
    name = args.split or "forward"
    seeds = SEEDS if name == "holdout" else (0, 1)
    runs = out / "benchmark" / name
    runs.mkdir(parents=True, exist_ok=True)
    blocks = {b: [] for b in specs}
    fits = {}
    for tag, days, tests in protocol(name, market.n_days):
        if np.intersect1d(days, np.concatenate(tests)).size:
            raise ValueError(f"Training and evaluation days overlap in {tag}")
        models = {}
        if not args.baseline_only:
            names = {"tf_03", "tl_spo_a0"} | {n for row in aliases.values() for n in row.values()}
            folders = train(configs, names, days, tag, seeds, args, runs)
            fits[tag] = {
                "train_days": days.tolist(),
                "configs": {
                    n: (folder / "config.json").relative_to(runs).as_posix()
                    for n, folder in folders.items()
                },
            }
            models = {
                n: blend.CachedForecast(blend.load_forecast_fn(folder, tag, seeds))
                for n, folder in folders.items()
            }
        for b, entry in specs.items():
            methods = {"mean7": blend.mean7_fn}
            if models:
                ctx = blend.Context({a: models[n] for a, n in aliases[b].items()}, hist_days=2)
                _, selected = blend.build(entry["spec"], ctx, b)
                methods.update(mse=models["tf_03"], spo_plus=models["tl_spo_a0"], blend=selected)
            for test in tests:
                block = score_block(market, test, b, methods)
                blocks[b].append({"fit": tag if models else None, **block})
        if args.smoke:
            break

    summary = {b: summarize(rows) for b, rows in blocks.items()}
    dest = runs / ("baseline.json" if args.baseline_only else "comparison.json")
    write(
        dest,
        {
            "split": name,
            "online": False,
            "environment": env,
            "csv_sha256": DATA,
            "seeds": [] if args.baseline_only else seeds,
            "fits": fits,
            "summary": summary,
            "blocks": blocks,
        },
    )
    for b, row in summary.items():
        for label, scores in row["methods"].items():
            print(
                f"{b:8} {row['days']} days  {label:10} MAE {scores['mae']:.2f}  "
                f"${scores['revenue_usd']:,.2f}  {scores['oracle_pct']:.2f}% of oracle"
            )
    print(f"Results: {dest}")
