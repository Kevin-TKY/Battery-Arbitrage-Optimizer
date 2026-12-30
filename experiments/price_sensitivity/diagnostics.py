"""Oracle level correction, uniform shifts, terminal-SoC solvers and paired bootstrap."""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from bess.optimization.battery import ETA_LOSSY, P_MAX, P_MIN, S_MAX, eta_of, project, validate
from bess.optimization.solvers import solve_exact

ORACLE_LABEL = "Oracle Diagnostic — Not Deployable"


def oracle_level_correct(pred, actual):
    """Shift each day's forecast so its mean matches the realized daily mean."""
    pred = np.asarray(pred, dtype=float)
    actual = np.asarray(actual, dtype=float)
    return pred + (actual.mean(1, keepdims=True) - pred.mean(1, keepdims=True))


def uniform_shift(pred, delta):
    return np.asarray(pred, dtype=float) + float(delta)


def pairwise_spreads(curve):
    curve = np.asarray(curve, dtype=float)
    hours = curve.shape[-1]
    out = []
    for i in range(hours):
        for j in range(i + 1, hours):
            out.append(curve[..., j] - curve[..., i])
    return np.stack(out, axis=-1)


def ranking_signature(curve, tie_tol=1e-9):
    curve = np.asarray(curve, dtype=float)
    hours = curve.shape[-1]
    signs = []
    for i in range(hours):
        for j in range(i + 1, hours):
            diff = curve[..., j] - curve[..., i]
            signs.append(np.where(np.abs(diff) <= tie_tol, 0, np.sign(diff)))
    return np.stack(signs, axis=-1)


def solve_fixed_terminal(prices, s0, battery, s_end, time_limit=20.0):
    """Daily solve that pins both the initial and terminal stored energy.

    This helper is local to the diagnostic. It does not change the deployed solvers.
    """
    if battery == "lossless":
        return _solve_lp_terminal(prices, s0, s_end, time_limit)
    return _solve_milp_terminal(prices, s0, s_end, time_limit)


def _solve_lp_terminal(prices, s0, s_end, time_limit):
    c = np.asarray(prices, dtype=float).reshape(-1)
    n = len(c)
    i = np.arange(n)
    rows = np.r_[i, i, i[1:]]
    cols = np.r_[i, n + i, n + i[:-1]]
    vals = np.r_[-np.ones(n), np.ones(n), -np.ones(n - 1)]
    A = coo_matrix((vals, (rows, cols)), shape=(n, 2 * n)).tocsc()
    b = np.zeros(n)
    b[0] = float(s0)
    bounds = [(P_MIN, P_MAX)] * n + [(0.0, S_MAX)] * (n - 1) + [(float(s_end), float(s_end))]
    result = linprog(
        np.r_[c, np.zeros(n)],
        A_eq=A,
        b_eq=b,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": float(time_limit)},
    )
    if result.x is None:
        return {"status": "failed", "actions": None}
    actions = result.x[:n]
    return {
        "status": "optimal" if result.status == 0 else "feasible",
        "actions": actions,
        "energies": np.r_[s0, result.x[n : 2 * n]],
        "objective": float(-result.fun),
    }


def _solve_milp_terminal(prices, s0, s_end, time_limit, eta=ETA_LOSSY):
    c = np.asarray(prices, dtype=float).reshape(-1)
    n = len(c)
    i = np.arange(n)
    rows = np.r_[i, i, i, i[1:], n + i, n + i, 2 * n + i, 2 * n + i]
    cols = np.r_[i, n + i, 2 * n + i, 2 * n + i[:-1], i, 3 * n + i, n + i, 3 * n + i]
    vals = np.r_[
        -eta * np.ones(n),
        np.ones(n) / eta,
        np.ones(n),
        -np.ones(n - 1),
        np.ones(n),
        -P_MAX * np.ones(n),
        np.ones(n),
        P_MAX * np.ones(n),
    ]
    A = coo_matrix((vals, (rows, cols)), shape=(3 * n, 4 * n)).tocsc()
    rhs = np.zeros(n)
    rhs[0] = float(s0)
    lb_e = np.full(n, -np.inf)
    ub_e = np.zeros(n)
    # Pin the final stored energy with an extra equality on e[n-1].
    pin = coo_matrix(([1.0], ([0], [3 * n - 1])), shape=(1, 4 * n)).tocsc()
    constraints = [
        LinearConstraint(
            A, np.r_[rhs, np.full(2 * n, -np.inf)], np.r_[rhs, np.zeros(n), np.full(n, P_MAX)]
        ),
        LinearConstraint(pin, [float(s_end)], [float(s_end)]),
    ]
    result = milp(
        c=np.r_[c, -c, np.zeros(2 * n)],
        integrality=np.r_[np.zeros(3 * n), np.ones(n)],
        bounds=Bounds(
            np.zeros(4 * n), np.r_[np.full(2 * n, P_MAX), np.full(n, S_MAX), np.ones(n)]
        ),
        constraints=constraints,
        options={"time_limit": float(time_limit), "mip_rel_gap": 0.0, "presolve": True},
    )
    if result.x is None:
        return {"status": "failed", "actions": None}
    actions = result.x[:n] - result.x[n : 2 * n]
    return {
        "status": "optimal" if result.status == 0 else "feasible",
        "actions": actions,
        "energies": np.r_[s0, result.x[2 * n : 3 * n]],
        "objective": float(-result.fun),
    }


def forecast_objective(prices, actions):
    return float(-(np.asarray(prices, dtype=float) * np.asarray(actions, dtype=float)).sum())


def dispatch_day(prices, s0, battery, terminal=None, time_limit=20.0):
    if terminal is None:
        solved = solve_exact(prices, s0, battery, terminal_value=0.0, time_limit=time_limit)
    else:
        solved = solve_fixed_terminal(prices, s0, battery, terminal, time_limit=time_limit)
    eta = eta_of(battery)
    raw = solved["actions"][:24] if solved.get("actions") is not None else np.zeros(24)
    actions = project(np.asarray(raw, dtype=float), s0, eta)
    energies = validate(actions, s0, eta)
    return {
        "actions": actions,
        "energies": energies,
        "objective": forecast_objective(prices, actions),
        "status": solved.get("status"),
    }


def contiguous_segments(days):
    days = np.asarray(days, dtype=int)
    if days.size == 0:
        return []
    cuts = np.where(np.diff(days) != 1)[0] + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(days)]
    return [np.arange(a, b) for a, b in zip(starts, ends)]


def paired_block_bootstrap_ci(diff, days, rng, block=7, reps=2000):
    """Paired moving-block bootstrap that never crosses a fold or date gap."""
    diff = np.asarray(diff, dtype=float)
    days = np.asarray(days, dtype=int)
    segments = contiguous_segments(days)
    totals = []
    for _ in range(reps):
        total = 0.0
        for idx in segments:
            piece = diff[idx]
            n = len(piece)
            if n == 0:
                continue
            length = min(block, n)
            n_blocks = int(np.ceil(n / length))
            starts = rng.integers(0, n - length + 1, n_blocks)
            take = np.concatenate([np.arange(s, s + length) for s in starts])[:n]
            total += float(piece[take].sum())
        totals.append(total)
    return float(np.percentile(totals, 2.5)), float(np.percentile(totals, 97.5))
