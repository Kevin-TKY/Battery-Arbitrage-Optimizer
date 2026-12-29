"""Regenerate the 30-day MSE and SPO+ dispatch trace from the README."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bess.evaluation.runner import Runner
from bess.evaluation.scoring import evaluate_forecaster
from bess.market.data import load_market
from bess.paths import RESULTS
from experiments.reproduction.recipes import recipes


def main():
    torch.set_num_threads(2)
    market = load_market()
    train, test = np.arange(336), np.arange(336, 366)
    configs, _, _ = recipes()
    series = {"actual": market.trading_prices()[test]}

    for name, label in [("tf_03", "mse"), ("tl_spo_a0", "spo")]:
        cfg = configs[name]
        runner = Runner("walkthrough", cfg, [0], "cpu", mode="full")
        with TemporaryDirectory() as tmp:
            predict, _ = runner.fit(train, 0, Path(tmp) / "fit.pt", "december")
            scores = evaluate_forecaster(predict, market, test, batteries=("lossless",))
        series[label] = scores["pred_day0"]
        series[label + "_mwh"] = scores["lossless"]["actions"]
        print(label, scores["mae"], scores["lossless"]["total_revenue"])

    with (RESULTS / "walkthrough/december.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["day", "hour", *series])
        for i in range(len(test)):
            for h in range(24):
                out.writerow([i + 2, h + 1, *(float(x[i, h]) for x in series.values())])


if __name__ == "__main__":
    main()
