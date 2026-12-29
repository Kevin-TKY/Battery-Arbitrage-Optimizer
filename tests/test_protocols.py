"""Release consistency and chronological evaluation without training or checkpoints."""

import unittest

import numpy as np
import pandas as pd

from bess.evaluation.rollout import run_rollout
from bess.evaluation.selection import block_bootstrap_ci
from bess.market.data import _frame_to_arrays, load_market, split
from bess.paths import DATA, ROOT
from experiments.reproduction.benchmark import protocol, summarize
from experiments.reproduction.recipes import recipes


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = load_market()

    def test_frozen_recipes_match_deployment(self):
        configs, aliases, specs = recipes()
        self.assertEqual(set(aliases), {"lossy", "lossless"})
        for battery, entry in specs.items():
            self.assertAlmostEqual(sum(entry["spec"]["weights"]), 1)
            self.assertTrue(set(aliases[battery].values()) <= configs.keys())

    def test_observation_has_only_previous_prices_and_realized_load(self):
        o = self.market.obs(3, 2.5, 0)
        self.assertEqual(len(o), 9)
        for field, values in (
            ("past_realized_da_prices", self.market.price),
            ("past_realized_net_load", self.market.load),
        ):
            np.testing.assert_array_equal(o[field], values[3:10][::-1].T)
        np.testing.assert_array_equal(o["net_load_forecast"][:, 0], self.market.fc[10])

    def test_malformed_second_day_is_rejected(self):
        frame = pd.read_csv(DATA / "training_data.csv", nrows=48)
        frame.loc[25, "hour"] = 1
        with self.assertRaisesRegex(ValueError, "Hours"):
            _frame_to_arrays(frame)

    def test_protocol_membership_and_chronology(self):
        parts = split()
        for name, count, n in [("dev", 10, 282), ("forward", 7, 198), ("holdout", 1, 84)]:
            fits = list(protocol(name, self.market.n_days))
            self.assertEqual(len(fits), count)
            seen = []
            for _, train, blocks in fits:
                self.assertFalse(np.intersect1d(train, parts["holdout_days"]).size)
                for days in blocks:
                    seen.extend(days)
                    self.assertFalse(np.intersect1d(train, days).size)
                    if name == "forward":
                        self.assertLess(train.max(), days.min())
            expected = parts["holdout_days"] if name == "holdout" else parts["dev_days"][-n:]
            np.testing.assert_array_equal(seen, expected)

    def test_rollout_carries_energy_but_rejects_gaps(self):
        def discharge(**obs):
            return np.r_[-min(2.5, obs["initial_energy"]), np.zeros(23)]

        result = run_rollout(discharge, self.market, [0, 1], "lossless")
        np.testing.assert_allclose(result["energies"][:, 0], [5, 2.5])
        self.assertAlmostEqual(result["end_energy"], 0)
        for days in ([], [0, 2], [-1], [366]):
            with self.assertRaises(ValueError):
                run_rollout(discharge, self.market, days, "lossless")

    def test_summary_weights_days_and_aggregates_oracle_before_division(self):
        blocks = [
            {
                "days": list(range(n)),
                "oracle_usd": oracle,
                "methods": {"model": {"daily_revenue": [5] * n, "mae": mae}},
            }
            for n, oracle, mae in [(1, 5, 4), (2, 25, 1)]
        ]
        row = summarize(blocks)["methods"]["model"]
        self.assertEqual(row["mae"], 2)
        self.assertEqual(row["oracle_pct"], 50)

    def test_paired_bootstrap_preserves_constant_difference(self):
        self.assertEqual(block_bootstrap_ci(np.ones(84), np.random.default_rng(0), Bn=20), (84, 84))

    def test_published_dispatch_trace(self):
        df = pd.read_csv(ROOT / "docs/figures/december.csv")
        np.testing.assert_allclose(df.actual, self.market.trading_prices()[-30:].ravel(), atol=1e-5)
        difference = df.actual * (df.mse_mwh - df.spo_mwh)
        self.assertAlmostEqual(difference[df.day == 24].sum(), 5.16, places=2)
        self.assertAlmostEqual(difference.sum(), -12.15, places=2)
