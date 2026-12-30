"""Forecast-error decomposition for daily 24-hour price curves."""

from __future__ import annotations

import numpy as np

RANK_TIE_TOL = 1e-9


def overall_mae(pred, actual):
    return float(np.mean(np.abs(pred - actual)))


def daily_mean_mae(pred, actual):
    return float(np.mean(np.abs(pred.mean(1) - actual.mean(1))))


def demeaned_mae(pred, actual):
    pred_c = pred - pred.mean(1, keepdims=True)
    actual_c = actual - actual.mean(1, keepdims=True)
    return float(np.mean(np.abs(pred_c - actual_c)))


def pairwise_spread_mae(pred, actual):
    """MAE of all 276 unordered hour pairs, averaged over days."""
    n_days, n_hours = pred.shape
    err = []
    for i in range(n_hours):
        for j in range(i + 1, n_hours):
            err.append(np.abs((pred[:, j] - pred[:, i]) - (actual[:, j] - actual[:, i])))
    return float(np.mean(err))


def pairwise_ranking_accuracy(pred, actual, tie_tol=RANK_TIE_TOL):
    """Share of hour pairs whose predicted order matches the realized order.

    Actual ties (|p_j - p_i| <= tie_tol) are excluded from the denominator.
    A predicted tie on a non-tied actual pair counts as incorrect.
    """
    n_hours = pred.shape[1]
    correct = 0
    total = 0
    for i in range(n_hours):
        for j in range(i + 1, n_hours):
            actual_diff = actual[:, j] - actual[:, i]
            pred_diff = pred[:, j] - pred[:, i]
            mask = np.abs(actual_diff) > tie_tol
            if not np.any(mask):
                continue
            total += int(mask.sum())
            matched = np.sign(pred_diff[mask]) == np.sign(actual_diff[mask])
            matched &= np.abs(pred_diff[mask]) > tie_tol
            correct += int(matched.sum())
    return float(correct / total) if total else float("nan")


def _topk_hours(values, k, largest):
    """Return the k hour indices. Ties break toward the earlier hour."""
    order = np.argsort(-values if largest else values, kind="mergesort")
    return set(order[:k].tolist())


def top_bottom_hit_rate(pred, actual, k=2):
    top = []
    bottom = []
    for p, a in zip(pred, actual):
        top.append(len(_topk_hours(p, k, True) & _topk_hours(a, k, True)) / k)
        bottom.append(len(_topk_hours(p, k, False) & _topk_hours(a, k, False)) / k)
    return float(np.mean(top)), float(np.mean(bottom))


def forecast_metrics(pred, actual):
    top2, bottom2 = top_bottom_hit_rate(pred, actual)
    return {
        "mae": overall_mae(pred, actual),
        "daily_mean_mae": daily_mean_mae(pred, actual),
        "demeaned_mae": demeaned_mae(pred, actual),
        "pairwise_spread_mae": pairwise_spread_mae(pred, actual),
        "pairwise_ranking_accuracy": pairwise_ranking_accuracy(pred, actual),
        "top2_hit_rate": top2,
        "bottom2_hit_rate": bottom2,
    }


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")
    rx = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float)
    ry = np.argsort(np.argsort(y, kind="mergesort"), kind="mergesort").astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
