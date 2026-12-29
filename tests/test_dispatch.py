"""Financial sign convention, physical constraints and decision-focused training."""

import unittest

import numpy as np
import torch

from bess.optimization.battery import project, revenue, transition, validate
from bess.optimization.solvers import GridDP, solve_lp, solve_milp
from bess.training.dfl import TorchGridDP, spo_plus


class DispatchTests(unittest.TestCase):
    def test_round_trip_includes_both_efficiency_losses(self):
        stored = transition(0, 2.5, 0.95)
        sold = 2.5 * 0.95**2
        self.assertAlmostEqual(transition(stored, -sold, 0.95), 0)
        self.assertAlmostEqual(revenue([2.5, -sold], [10, 30]), sold * 30 - 25)

    def test_projection_under_extreme_requests(self):
        for start in (0, 2.5, 5):
            for eta in (1, 0.95):
                actions = project(np.tile([100, 100, -100, -100], 6), start, eta)
                energy = validate(actions, start, eta, tol=1e-7)
                self.assertLessEqual(abs(actions).max(), 2.5)
                self.assertTrue(np.all((energy >= -1e-7) & (energy <= 5 + 1e-7)))

    def test_invalid_schedules_are_rejected(self):
        for actions in (np.zeros(23), np.ones(24), np.full(24, np.nan)):
            with self.assertRaises(ValueError):
                validate(actions, 5, 1)

    def test_full_battery_cannot_collect_negative_price_in_one_hour(self):
        result = solve_milp([-100], 5)
        self.assertEqual(result["status"], "optimal")
        self.assertAlmostEqual(result["revenue"], 0)

    def test_lossless_grid_matches_continuous_optimum(self):
        prices = np.tile([-10, 5, 25, 50], 6)
        result = solve_lp(prices, 0)
        self.assertEqual(result["status"], "optimal")
        self.assertAlmostEqual(result["revenue"], 6 * 2.5 * (50 + 25 - 5 + 10))
        self.assertAlmostEqual(GridDP(1, step=0.5).solve(prices, 0)["revenue"], result["revenue"])

    def test_spo_gradient_corrects_reversed_spread(self):
        dp = TorchGridDP(1, 0.5, "cpu")
        truth = torch.tensor([[10.0, 30.0]])
        forecast = torch.tensor([[25.0, 20.0]], requires_grad=True)
        initial = torch.zeros(1)
        loss = spo_plus(forecast, truth, initial, dp)
        loss.sum().backward()
        torch.testing.assert_close(forecast.grad, torch.tensor([[5.0, -5.0]]))
        self.assertEqual(spo_plus(truth, truth, initial, dp).item(), 0)
