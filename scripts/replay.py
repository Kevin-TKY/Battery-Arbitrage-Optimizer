"""Run both official entry points in a fresh interpreter on the released year."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--days", type=int, default=366)
    args = parser.parse_args()
    pkg = args.package.resolve()
    for f in ("schedule_lossless.py", "schedule_lossy.py", "saved_models/manifest.json"):
        if not (pkg / f).is_file():
            parser.error(f"missing {pkg / f}")
    os.environ["BESS_ONLINE_STRICT"] = "1"
    sys.path.insert(0, str(pkg))
    from bess import deploy
    from bess.evaluation.rollout import run_rollout
    from bess.market.data import load_market
    from schedule_lossless import schedule_lossless
    from schedule_lossy import schedule_lossy

    if deploy.ROOT != pkg:
        raise RuntimeError(f"Loaded wrong package: {deploy.ROOT}")
    market = load_market(ROOT / "data")
    if not 1 <= args.days <= market.n_days:
        parser.error("days must be between 1 and 366")
    report = {}
    for b, fn in (("lossless", schedule_lossless), ("lossy", schedule_lossy)):
        result = run_rollout(fn, market, range(args.days), b)
        w = deploy._ONLINE[b]["w"]
        if deploy._ONLINE_FALLBACKS or getattr(w, "n_failed", 0):
            raise RuntimeError(f"{b}: online update failed")
        row = {k: result[k] for k in ("total_revenue", "runtime_s", "end_energy")}
        row.update(
            days=args.days,
            strategy=type(w).__name__,
            update_days=getattr(w, "n_steps_days", 0),
            time_skips=getattr(w, "n_time_skips", 0),
        )
        print(b, row, flush=True)
        report[b] = {**row, "daily_revenue": result["daily_revenue"].tolist()}
    target = pkg.parent / "replay.json" if pkg != ROOT else ROOT / "results/replay.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
