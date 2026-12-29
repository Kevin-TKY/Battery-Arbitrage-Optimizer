"""Shared tensor inputs and price predictions, independent of the training loop."""

import numpy as np
import torch

from bess.market.features import obs_to_inputs, stack_inputs, target_to_price

INPUT_KEYS = ("today", "hist", "cal", "cal_idx", "extra", "soc", "days_remaining", "base")


def to_torch(X, device):
    return {k: torch.as_tensor(X[k], device=device) for k in INPUT_KEYS if k in X}


@torch.no_grad()
def predict_obs(model, norm, cfg, obs_list, device=None):
    """Return de-normalised predictions (B,H,24,n_out) for a list of observation dicts."""
    device = device or next(model.parameters()).device
    X = stack_inputs(
        [
            obs_to_inputs(
                o,
                cfg["hist_days"],
                norm,
                today_channels=cfg.get("today_channels"),
                hist_clip=cfg.get("hist_clip"),
            )
            for o in obs_list
        ]
    )
    out = model(to_torch(X, device)).cpu().numpy()  # (B,H,24,n_out)
    tm = cfg.get("target_mode", "mean")
    if tm == "resid_mean7":
        return out * norm["price_std"] + X["base"][:, None, :, None]
    return target_to_price(out, norm, norm["price_mean"], tm)


class ForecastEnsemble:
    """Average of several (model, norm, cfg) forecasters; callable on an observation list."""

    def __init__(self, members):
        self.members = members

    def __call__(self, obs_list):
        preds = [predict_obs(m, n, c, obs_list) for m, n, c in self.members]
        return np.mean(preds, 0)
