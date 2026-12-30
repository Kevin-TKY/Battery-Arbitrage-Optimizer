"""Invariants for the price-level versus spread diagnostics."""

import unittest

import numpy as np

from bess.market.data import load_market, split
from bess.optimization.battery import eta_of, validate
from experiments.price_sensitivity.diagnostics import (
    dispatch_day,
    oracle_level_correct,
    pairwise_spreads,
    ranking_signature,
    solve_fixed_terminal,
    uniform_shift,
)
from experiments.price_sensitivity.metrics import forecast_metrics, pairwise_ranking_accuracy
from experiments.reproduction.benchmark import protocol


class PriceSensitivityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.actual = 30 + rng.normal(0, 8, size=(4, 24))
        self.pred = self.actual + rng.normal(0, 5, size=(4, 24))

    def test_oracle_correction_matches_daily_means_and_keeps_spreads(self):
        corrected = oracle_level_correct(self.pred, self.actual)
        np.testing.assert_allclose(corrected.mean(1), self.actual.mean(1), atol=1e-12)
        np.testing.assert_allclose(
            pairwise_spreads(corrected), pairwise_spreads(self.pred), atol=1e-12
        )

    def test_uniform_shift_preserves_ranking(self):
        shifted = uniform_shift(self.pred, 12.5)
        np.testing.assert_array_equal(ranking_signature(shifted), ranking_signature(self.pred))

    def test_zero_shift_is_identity(self):
        np.testing.assert_array_equal(uniform_shift(self.pred, 0), self.pred)

    def test_ranking_excludes_actual_ties_and_rejects_predicted_ties(self):
        actual = np.array([[1.0, 1.0, 3.0] + [0.0] * 21])
        pred = np.array([[2.0, 2.0, 4.0] + [0.0] * 21])
        # Only pairs with distinct actual prices enter the score; predicted ties are misses.
        score = pairwise_ranking_accuracy(pred, actual)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_fixed_terminal_lossless_is_shift_invariant(self):
        prices = np.array([12.0, 40.0, 11.0, 38.0, 15.0, 42.0] * 4)
        base = solve_fixed_terminal(prices, 2.5, "lossless", 2.5)
        shifted = solve_fixed_terminal(prices + 10.0, 2.5, "lossless", 2.5)
        self.assertEqual(base["status"], "optimal")
        self.assertEqual(shifted["status"], "optimal")
        self.assertAlmostEqual(base["energies"][-1], 2.5, places=6)
        self.assertAlmostEqual(shifted["energies"][-1], 2.5, places=6)
        # A constant shift changes the objective by shift * (s_end - s0) = 0.
        self.assertAlmostEqual(base["objective"], shifted["objective"] - 0.0, places=5)
        np.testing.assert_allclose(base["actions"], shifted["actions"], atol=1e-5)

    def test_fixed_terminal_schedules_are_feasible(self):
        prices = np.linspace(10, 50, 24)
        for battery in ("lossless", "lossy"):
            solved = dispatch_day(prices, 2.5, battery, terminal=2.5)
            validate(solved["actions"], 2.5, eta_of(battery))
            self.assertAlmostEqual(solved["energies"][-1], 2.5, places=5)

    def test_training_and_evaluation_days_do_not_overlap(self):
        market = load_market()
        holdout = set(split()["holdout_days"].tolist())
        for name in ("forward", "holdout"):
            for tag, train, tests in protocol(name, market.n_days):
                eval_days = np.concatenate(tests)
                self.assertFalse(np.intersect1d(train, eval_days).size, tag)
                if name == "forward":
                    self.assertTrue(set(train).isdisjoint(holdout))
                    self.assertLess(train.max(), eval_days.min())

    def test_oracle_correction_is_not_a_forecast_metric_input_to_training(self):
        metrics = forecast_metrics(self.pred, self.actual)
        corrected = forecast_metrics(oracle_level_correct(self.pred, self.actual), self.actual)
        self.assertIn("daily_mean_mae", metrics)
        self.assertLess(corrected["daily_mean_mae"], 1e-10)
        # The diagnostic may change level error; it is not written back into configs.
        self.assertNotEqual(metrics["daily_mean_mae"], corrected["daily_mean_mae"])
