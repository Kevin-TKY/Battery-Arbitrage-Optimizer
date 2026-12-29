"""Rebuild the frozen winning strategies from course CSVs, without pre-trained weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess import combo
from bess.cv import Runner, cfg_hash, pto_scheduler
from bess.data import cv_folds, load_market, split
from bess.selection import select
from bess.evaluator import run_rollout
from bess.solvers import oracle_full

DATA = {
    "initial_history.csv": "015dbe706730c296060b3c27c56d2334785b0c97934f27f4d4fe1c388dd02c4f",
    "training_data.csv": "de8067291c28737db2b3867155d0e8c973d5202423ac64e1d8e4299260fb1092",
}
SEEDS = (0, 1, 2)
MANIFEST = ROOT / "saved_models/manifest.json"
RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def recipes():
    """Resolve aliases via the archived config hashes, not guesses or glob order."""
    for file, digest in DATA.items():
        if hashlib.sha256((ROOT / "data" / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"data/{file} does not match the released course file")
    configs = {c["name"]: c for path in sorted((ROOT / "configs").glob("final_members*.json"))
               for c in read(path)}
    names = {f"{n}_{cfg_hash(c)}": n for n, c in configs.items()}
    specs = read(ROOT / "records/final_combo2.json")
    manifest = read(MANIFEST)
    aliases = {}
    for b, entry in specs.items():
        saved = manifest["combo"][b]
        if entry["spec"] != saved["spec"] or entry["members"] != saved["sources"]:
            raise ValueError(f"{b}: inconsistent frozen blend or checkpoint paths")
        aliases[b] = {}
        for alias, paths in entry["members"].items():
            folder = Path(paths[0]).parents[1]
            if paths != [f"{folder.as_posix()}/ckpt/full_seed{s}.pt.final" for s in SEEDS]:
                raise ValueError(f"{b}/{alias}: unexpected seed files")
            aliases[b][alias] = names[folder.name]
    return configs, aliases, specs


def train(configs, names, days, tag, seeds, args, out):
    """Only reuse complete fits on request. Never resume an incomplete RNG stream."""
    folders = {}
    for name in sorted(names):
        cfg = dict(configs[name])
        if args.smoke:
            cfg["epochs"] = 1
        runner = Runner(str(out.relative_to(RESULTS) / tag), cfg, seeds, args.device, mode="full")
        folders[name] = runner.dir
        checkpoints = runner.dir / "ckpt"
        checkpoints.mkdir(exist_ok=True)
        for seed in seeds:
            final = checkpoints / f"{tag}_seed{seed}.pt.final"
            if args.reuse and final.is_file():
                continue
            print(f"{tag}: {name}, seed {seed}, {cfg['epochs']} epochs, {len(days)} days", flush=True)
            with tempfile.TemporaryDirectory(dir=checkpoints) as tmp:
                ckpt = Path(tmp) / "fit.pt"
                _, info = runner.fit(days, seed, ckpt, tag)
                write(runner.dir / f"seed{seed}.json", info)
                Path(str(ckpt) + ".final").replace(final)
    return folders


def package(market, configs, aliases, specs, args, out):
    names = {n for members in aliases.values() for n in members.values()}
    folders = train(configs, names, np.arange(market.n_days), "full", SEEDS, args, out)
    build = {}
    for b, entry in specs.items():
        members = {a: [(folders[n].relative_to(ROOT) / "ckpt" / f"full_seed{s}.pt.final").as_posix()
                       for s in SEEDS] for a, n in aliases[b].items()}
        build[b] = {**entry, "members": members}
    write(out / "combo.json", build)
    subprocess.run([sys.executable, "scripts/build_submission.py", "--combo-json", out / "combo.json",
                    "--online-manifest", MANIFEST, "--out", out / "submission",
                    "--zip", out / "submission.zip"], cwd=ROOT, check=True)
    saved = out / "submission/saved_models"
    merged = read(saved / "manifest.json")
    for b in specs:
        if merged["combo"][b]["members"] != read(MANIFEST)["combo"][b]["members"]:
            raise ValueError("Generated checkpoint order does not match the deployed manifest")
    if not args.smoke:
        if any(MANIFEST.parent.glob("member_*.pt")):
            print("Existing root weights left intact. Use the rebuilt submission/ for the new models.")
        else:
            for path in sorted(saved.glob("member_*.pt")):
                shutil.copyfile(path, MANIFEST.parent / path.name)


def shortlist(configs):
    """Recover the six entrants per battery from phases 90a, 90r1 and 91."""
    configs = dict(configs)
    configs["rank_l3.0"] = dict(configs["tf_03"], name="rank_l3.0", loss="mse+rank",
                                rank_lambda=3.0, rank_margin=0.1)
    configs["moe4k2_dfl"] = dict(configs["tl_spo_a0"], name="moe4k2_dfl", ff="moe",
                                 n_experts=4, top_k=2, moe_aux=0.01)
    for name in ("rank_l3.0", "moe4k2_dfl"):
        configs[name].pop("src", None)
    members = read(ROOT / "records/90h_combo/table.json")["members"]
    entrants = read(ROOT / "records/91_holdout2/entrants.json")["entrants"]
    # The two previous blends are recorded in 90a_generalization.py (A2).
    tf = {"type": "member", "name": "tf03"}
    previous = {
        "lossless": {"type": "weighted", "parts": [tf, {"type": "member", "name": "tlspo"}],
                     "weights": [0.25, 0.75]},
        "lossy": {"type": "weighted", "parts": [{"type": "anchor", "kind": "daytype"}, tf],
                  "weights": [0.5, 0.5]},
    }
    recipes, aliases = {}, {}
    for b, entries in entrants.items():
        existing = {f"incumbent:combo_best_single_{b}": previous[b], "ref:s1_tf_03": tf}
        recipes[b] = {e["name"]: e["spec"] if e["kind"] == "combo" else existing[e["name"]]
                      for e in entries}
        used = {p["name"] for spec in recipes[b].values() for p in spec.get("parts", [spec])
                if p["type"] == "member"}
        aliases[b] = {a: members[a][b].split("/")[1] for a in used}
    return configs, recipes, aliases


def score_blocks(market, folders, tag, seeds, blocks, recipes, aliases):
    fns = {n: combo.CachedForecast(combo.load_forecast_fn(d, tag, seeds)) for n, d in folders.items()}
    scores = {}
    for b, entrants in recipes.items():
        ctx = combo.Context({a: fns[n] for a, n in aliases[b].items()}, hist_days=2)
        scores[b] = {}
        for name, spec in entrants.items():
            _, fn = combo.build(spec, ctx, b)
            scores[b][name] = np.concatenate([
                run_rollout(pto_scheduler(fn, b), market, days, b)["daily_revenue"] for days in blocks
            ])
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
        dev = {b: {r["entrant"]: r["dev_total"] for r in entry["rows"]} for b, entry in archive.items()}

    sp = split(market.n_days)
    # Identical training indices and seeds in all three blocks. Reset SoC for each block.
    folders = train(configs, names, sp["dev_days"], "holdout", SEEDS, args, out)
    blocks = sp["holdout_blocks"]
    scores = score_blocks(market, folders, "holdout", SEEDS, blocks, recipes, aliases)
    rng = np.random.default_rng(0)
    results = {}
    for b, rows in scores.items():
        base = np.concatenate([run_rollout(pto_scheduler(combo.mean7_fn, b), market, d, b)["daily_revenue"]
                               for d in blocks])
        oracle = sum(oracle_full(market.trading_prices()[d], b, time_limit=300)["revenue"] for d in blocks)
        results[b] = select(b, rows, dev[b], base, oracle, rng)
        results[b]["daily"] = {name: daily.tolist() for name, daily in rows.items()}
        results[b]["daily"]["mean7"] = base.tolist()
        print("Holdout", b, results[b]["pick"], flush=True)
    stage = "selection" if args.stage == "selection" else "holdout"
    write(out / f"{stage}.json", {"dev_scores": "retrained" if stage == "selection" else "archived",
                                  "batteries": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "train", "holdout", "replay", "all", "online", "selection"), default="all", nargs="?")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="isolated 1-epoch integration test; not a benchmark")
    parser.add_argument("--reuse", action="store_true", help="reuse completed seed fits in this output folder")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu")
    torch.set_num_threads(2)
    configs, aliases, specs = recipes()
    market = load_market()
    env = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "torch": torch.__version__, "pandas": pd.__version__, "device": args.device, "smoke": args.smoke}
    print("Verified course CSVs and ensemble recipes:", env, flush=True)
    if args.stage == "check":
        return
    out = RESULTS / ("smoke" if args.smoke else "reproduction") / args.device
    out.mkdir(parents=True, exist_ok=True)
    write(out / f"{args.stage}_environment.json", env)
    if args.stage in ("train", "all"):
        package(market, configs, aliases, specs, args, out)
    if args.stage in ("holdout", "all", "selection"):
        holdout(market, configs, args, out)
    if args.stage in ("replay", "all"):
        # Import only the packaged code/weights, never the checkout's saved_models.
        pkg = out / "submission"
        if not (pkg / "saved_models/manifest.json").is_file():
            parser.error("Run train with the same --device and --smoke options first")
        subprocess.run([sys.executable, "-I", ROOT / "scripts/replay.py", pkg,
                        "--days", str(8 if args.smoke else market.n_days)], check=True,
                       env={**os.environ, "BESS_ONLINE_STRICT": "1"})
    if args.stage == "online":
        from reproduce_online import compare
        compare(market, configs, aliases, specs, args, out, train)
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
