"""Turn predictions into feasible schedules and evaluate fixed models."""

import numpy as np

from bess.evaluation.rollout import run_rollout
from bess.optimization.battery import eta_of, project
from bess.optimization.solvers import solve_exact


def point_from_pred(pred, kind="point"):
    """pred (H,24,n_out) -> (H,24) point forecast: median of quantiles, mean of samples, else [...,0]."""
    if pred.shape[-1] == 1:
        return pred[..., 0]
    if kind == "samples":
        return pred.mean(-1)
    return pred[..., pred.shape[-1] // 2]


def pto_scheduler(
    forecast_fn, battery, horizon=1, terminal_value=0.0, time_limit=20.0, kind="point"
):
    """forecast_fn(obs_list)->(B,H,24,n_out). Solve LP/MILP on the point forecast; project; return 24 actions."""
    eta = eta_of(battery)

    def f(**o):
        p = point_from_pred(forecast_fn([o])[0], kind)  # (H,24)
        h = 1 if o["days_remaining"] == 0 else min(horizon, p.shape[0])
        tv = terminal_value if o["days_remaining"] > 0 else 0.0
        r = solve_exact(
            p[:h].reshape(-1),
            o["initial_energy"],
            battery,
            terminal_value=tv,
            time_limit=time_limit,
        )
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return project(a, o["initial_energy"], eta)

    return f


def evaluate_forecaster(
    forecast_fn,
    market,
    days,
    batteries=("lossless", "lossy"),
    horizon=1,
    terminal_value=0.0,
    kind="point",
    scheduler_factory=None,
):
    out = {}
    obs = [market.obs(int(d), 5.0, 0) for d in days]
    pred = forecast_fn(obs)  # (B,H,24,n_out)
    p0 = np.stack([point_from_pred(pr, kind)[0] for pr in pred])
    truth = np.stack([market.price[int(d) + 7] for d in days])
    out["mae"] = float(np.abs(p0 - truth).mean())
    out["pred_day0"] = p0
    for b in batteries:
        sched = (
            scheduler_factory(forecast_fn, b)
            if scheduler_factory
            else pto_scheduler(forecast_fn, b, horizon, terminal_value, kind=kind)
        )
        out[b] = run_rollout(sched, market, days, b)
    return out


def evaluate_policy(policy_members, market, days, batteries):
    """policy_members: list of objects with .raw_actions(obs, battery)->(24,) unprojected."""
    out = {"mae": float("nan"), "pred_day0": np.zeros((len(days), 24))}
    for b in batteries:
        eta = eta_of(b)

        def sched(b=b, eta=eta, **o):
            raw = np.mean([m.raw_actions(o, b) for m in policy_members], 0)
            return project(raw, o["initial_energy"], eta)

        out[b] = run_rollout(sched, market, days, b)
    return out
