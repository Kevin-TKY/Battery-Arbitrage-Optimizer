"""Rebuild the phase 230/240/250 comparisons without the original research server's caches."""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import torch

from bess.forecasting import blend as combo
from bess.market.data import cv_folds, split
from experiments.online import adaptation as explore
from experiments.online import lossless_candidates as lossless
from experiments.online import lossy_candidates as lossy
from experiments.online.harness import SEEDS, blend_fns, day0, rollout, transformed
from experiments.online.seasonal import RUNS, library_days


def load(folders, tag, names):
    return {a: combo.load_members(folders[n], tag, SEEDS) for a, n in names.items()}


def candidates(battery, market, train_days, spec, members, seasonal):
    """Use the original candidate factories and start every comparison with fresh state."""
    yield "W0", None
    if battery == "lossy":
        library = lossy.arrays(market, train_days)
        for name, make in lossy.wrappers(library, gates=False).items():
            yield name, make()
    else:
        for name, make in lossless.plain(gates=False).items():
            yield name, make()
        for name, (lr, inner) in lossless.ft_cells().items():
            yield name, lossless.ft_wrapper(spec, members, lr, inner() if inner else None)[0]
        if seasonal:
            for name in ("FT100", *explore.CHEAP):
                yield name, explore.wrapper_of(name, members)


def evaluate(market, train_days, days, b, spec, members, seasonal):
    if np.intersect1d(train_days, days).size:
        raise ValueError("Test dates overlap training dates")
    rows = {}
    for scale in ("identity", "x0.7"):
        mk = transformed(market, scale)
        fn, _ = blend_fns(spec, members, b)
        raw = partial(day0, fn)
        cells = {}
        for name, wrapper in candidates(b, market, train_days, spec, members, seasonal):
            total, daily = rollout(mk, days, b, raw, wrapper)
            if getattr(wrapper, "n_failed", 0):
                raise RuntimeError(f"Online update failed: {b}/{name}")
            cells[name] = {"total": total, "daily": daily}
        rows[scale] = cells
    return rows


def summarize(rows):
    summary = {}
    for b, experiments in rows.items():
        summary[b] = {}
        for scale in ("identity", "x0.7"):
            summary[b][scale] = stats = {}
            for kind in ("dev", "fwd"):
                folds = [v[scale] for k, v in experiments.items() if k.startswith(kind + "_")]
                stats[kind + "_vs_W1"] = {
                    name: sum(f[name]["total"] - f["W1"]["total"] for f in folds)
                    for name in folds[0]
                }
            # Several stale runs score the same weeks. Average within each block first.
            metric = "M25" if b == "lossless" else "K2:CLIP"
            deltas = {}
            for name, run in RUNS.items():
                if name not in experiments:
                    continue
                cells = experiments[name][scale]
                d = np.array(cells[metric]["daily"]) - np.array(cells["W1"]["daily"])
                for i, block in enumerate(run["blocks"]):
                    if 28 * i < len(d):
                        deltas.setdefault(block, []).append(float(d[28 * i : 28 * (i + 1)].sum()))
            means = {k: float(np.mean(v)) for k, v in deltas.items()}
            stats[metric + "_vs_W1_by_block"] = means
            stats["mean_gain_per_block"] = float(np.mean(list(means.values())))
    return summary


def compare(market, configs, aliases, specs, args, out, train):
    # Each source maps to (training days, trained model directories).
    blocks = split()["dev_blocks"]
    names = {n for members in aliases.values() for n in members.values()}
    fits = {}
    tests = {}
    residuals = {b: [] for b in specs}

    def fit(tag, days):
        fits[tag] = days, train(configs, names, days, tag, SEEDS, args, out / "online")

    for i, (days, test) in enumerate(cv_folds()):
        tag = f"dev_fold_{i}"
        fit(tag, days)
        tests[tag] = (tag, test)
        obs = [market.obs(int(d), 5.0, 0) for d in test]
        for b in specs:
            members = load(fits[tag][1], tag, aliases[b])
            fn, _ = blend_fns(specs[b]["spec"], members, b)
            residuals[b].append(fn(obs)[:, 0, :, 0] - market.trading_prices()[test])
        if args.smoke:
            break
    clips = {
        b: float(np.quantile(np.abs(np.concatenate(values)), 0.95))
        for b, values in residuals.items()
    }
    for i in range(3, 4 if args.smoke else len(blocks)):
        tag = f"fwd_{i}"
        fit(tag, library_days("fwd", tag))
        tests[tag] = (tag, blocks[i])
    fit("rev", library_days("sets", "rev"))
    for name, run in RUNS.items():
        tag = run["static"][1]
        if tag in fits:
            tests[name] = (tag, np.concatenate([blocks[i] for i in run["blocks"]]))

    lossy.init(clips["lossy"])
    lossless.init(clips["lossless"])
    explore.init(clips["lossless"])
    torch.set_num_threads(1)
    rows = {b: {} for b in specs}
    for b, entry in specs.items():
        for label, (tag, days) in tests.items():
            print(f"Online: {b} {label}", flush=True)
            train_days, folders = fits[tag]
            members = load(folders, tag, aliases[b])
            rows[b][label] = evaluate(
                market,
                train_days,
                days[:5] if args.smoke else days,
                b,
                entry["spec"],
                members,
                label in RUNS,
            )

    # Phase 250 chained runs: no target from a hold-out block; carry SoC and drop the unmatched day.
    chains = {}
    for name, ((_, tag), groups) in explore.CHAINS.items():
        if tag not in fits:
            continue
        train_days, folders = fits[tag]
        members = load(folders, tag, aliases["lossless"])
        segments = [np.concatenate([blocks[i] for i in group]) for group in groups]
        if np.intersect1d(train_days, np.concatenate(segments)).size:
            raise ValueError("Chain overlaps training dates")
        if args.smoke:
            segments = [seg[:3] for seg in segments]
        chains[name] = {}
        for scale in ("identity", "x0.7"):
            mk = transformed(market, scale)
            fn, _ = blend_fns(specs["lossless"]["spec"], members, "lossless")
            chains[name][scale] = scores = {}
            for cell in ("W1", "CLIPW1", "FT100", "FT400", "FTfreeze84", "M25", "M25freeze84"):
                wrapper = explore.wrapper_of(cell, members)
                daily, *_ = explore.roll(mk, segments, partial(day0, fn), wrapper)
                if getattr(wrapper, "n_failed", 0):
                    raise RuntimeError(f"Failed update: {name}/{cell}")
                scores[cell] = daily
    report = {
        "smoke": args.smoke,
        "clip": clips,
        "summary": summarize(rows),
        "runs": rows,
        "chains": chains,
    }
    (out / "online.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
