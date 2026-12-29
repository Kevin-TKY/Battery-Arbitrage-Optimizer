"""Rebuild the frozen winning strategies from course CSVs, without pre-trained weights."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess.market.data import load_market
from bess.paths import RESULTS
from experiments.reproduction.holdout import holdout
from experiments.reproduction.recipes import recipes, write
from experiments.reproduction.training import package, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("check", "train", "holdout", "replay", "all", "online", "selection", "benchmark"),
        default="all",
        nargs="?",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="isolated 1-epoch integration test; not a benchmark"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="reuse completed seed fits in this output folder"
    )
    parser.add_argument(
        "--split",
        choices=("dev", "holdout", "forward"),
        help="benchmark protocol (default: forward)",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="compare the seven-day mean to perfect foresight without training",
    )
    args = parser.parse_args()
    if args.stage != "benchmark" and (args.split or args.baseline_only):
        parser.error("--split and --baseline-only apply only to benchmark")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu")
    torch.set_num_threads(2)
    configs, aliases, specs = recipes()
    market = load_market()
    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "pandas": pd.__version__,
        "device": args.device,
        "smoke": args.smoke,
    }
    print("Verified course CSVs and ensemble recipes:", env, flush=True)
    if args.stage == "check":
        return
    out = RESULTS / ("smoke" if args.smoke else "reproduction") / args.device
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "benchmark":
        from experiments.reproduction.benchmark import benchmark

        benchmark(market, configs, aliases, specs, args, out, env)
        return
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
        subprocess.run(
            [
                sys.executable,
                "-I",
                ROOT / "scripts/replay.py",
                pkg,
                "--days",
                str(8 if args.smoke else market.n_days),
            ],
            check=True,
            env={**os.environ, "BESS_ONLINE_STRICT": "1"},
        )
    if args.stage == "online":
        from experiments.reproduction.online import compare

        compare(market, configs, aliases, specs, args, out, train)
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
