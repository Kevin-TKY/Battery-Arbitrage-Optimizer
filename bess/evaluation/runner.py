"""Cross-validation / hold-out runner: train -> forecast/policy -> rollout -> ledger."""

from __future__ import annotations

import glob
import hashlib
import json
import time

import numpy as np

from bess.evaluation.rollout import append_ledger
from bess.evaluation.scoring import evaluate_forecaster, evaluate_policy
from bess.market.data import cv_folds, forward_folds, load_market, split
from bess.paths import RESULTS


def cfg_hash(cfg):
    s = json.dumps({k: v for k, v in sorted(cfg.items()) if k not in ("name",)}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:8]


class Runner:
    """Runs one config over folds x seeds with resume, then seed-ensemble; logs everything."""

    def __init__(
        self,
        exp,
        cfg,
        seeds=(0,),
        device="cuda",
        batteries=("lossless", "lossy"),
        mode="dev",
        log=print,
    ):
        self.exp, self.cfg, self.seeds, self.device = exp, dict(cfg), list(seeds), device
        self.batteries = tuple(cfg.get("batteries", batteries))
        self.market = load_market()
        self.mode = mode
        if mode == "dev":
            self.folds = [(tr, te, f"dev_fold_{i}") for i, (tr, te) in enumerate(cv_folds())]
        elif mode == "holdout":
            sp = split()
            self.folds = [
                (sp["dev_days"], b, f"holdout_{i}") for i, b in enumerate(sp["holdout_blocks"])
            ]
        elif mode == "full":
            self.folds = [(np.arange(self.market.n_days), np.arange(0), "full")]
        elif mode == "forward":
            self.folds = [(tr, te, f"fwd_{i}") for i, (tr, te) in enumerate(forward_folds(), 3)]
        else:
            raise ValueError(mode)
        self.h = cfg_hash(self.cfg)
        self.name = self.cfg.get(
            "name", f"{self.cfg.get('model', self.cfg.get('kind', 'cfg'))}_{self.h}"
        )
        self.dir = RESULTS / exp / f"{self.name}_{self.h}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(self.cfg, indent=1))
        self.log = log
        self.kind = self.cfg.get("kind", "forecast")

    # ---- warm start support
    def init_state(self, fname, seed):
        src = self.cfg.get("init_from")
        if not src:
            return None
        import torch

        pat = str(RESULTS / src["exp"] / f"{src['name']}_*" / "ckpt" / f"{fname}_seed{seed}.pt")
        hits = glob.glob(pat)
        if not hits:
            raise FileNotFoundError(pat)
        return torch.load(hits[0], map_location="cpu", weights_only=False)["model"]

    # ---- one fold/seed -> (predict_fn or policy member, info)
    def fit(self, train_days, seed, ckpt, fname):
        cfg = self.cfg
        if self.kind == "policy":
            from bess.baselines.imitation import train_policy

            return train_policy(cfg, self.market, train_days, self.device, seed, ckpt), None
        if self.kind == "ppo":
            from bess.baselines.rl import train_ppo

            return train_ppo(cfg, self.market, train_days, self.device, seed, ckpt), None
        if self.kind == "diffusion":
            from bess.baselines.diffusion import train_diffusion

            return train_diffusion(cfg, self.market, train_days, self.device, seed, ckpt), None
        if cfg["model"] in ("ridge", "lgbm"):
            from bess.baselines.classical import ClassicalForecaster

            m = ClassicalForecaster(cfg).fit(self.market, train_days, seed)
            return m.predict_obs, None
        from bess.forecasting.inference import predict_obs
        from bess.training.forecaster import train_forecaster

        loss_fn = None
        if str(cfg.get("loss", "")).startswith("dfl:"):
            import torch

            from bess.market.features import fit_norm
            from bess.training.dfl import make_dfl_loss

            dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
            loss_fn = make_dfl_loss({**cfg, "seed": seed}, fit_norm(self.market, train_days), dev)
        model, norm, info = train_forecaster(
            cfg,
            self.market,
            train_days,
            self.device,
            seed,
            ckpt,
            loss_fn=loss_fn,
            init_state=self.init_state(fname, seed),
        )
        import torch

        torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
        return (lambda obs: predict_obs(model, norm, cfg, obs)), info

    def pred_kind(self):
        return "samples" if self.kind == "diffusion" else "point"

    def scheduler_factory(self):
        if self.kind == "diffusion" and self.cfg.get("rule", "mean") != "mean":
            from bess.baselines.diffusion import scenario_scheduler_factory

            return scenario_scheduler_factory(self.cfg)
        return None

    def run(self):
        summary = {"exp": self.exp, "name": self.name, "hash": self.h, "cfg": self.cfg, "folds": {}}
        for train_days, test_days, fname in self.folds:
            preds, members = [], []
            for seed in self.seeds:
                fpath = self.dir / f"{fname}_seed{seed}.json"
                ckpt = self.dir / "ckpt" / f"{fname}_seed{seed}.pt"
                if fpath.exists() and self.mode != "full":
                    rec = json.loads(fpath.read_text())
                    if self.kind not in ("policy", "ppo"):
                        preds.append(np.load(self.dir / f"{fname}_seed{seed}_pred.npy"))
                    elif self.kind == "ppo":
                        from bess.baselines.rl import load_ppo_policy

                        members.append(load_ppo_policy(str(ckpt) + ".final", self.device))
                    else:
                        from bess.baselines.imitation import load_policy

                        members.append(load_policy(str(ckpt) + ".final", self.device))
                    summary["folds"][f"{fname}/{seed}"] = {
                        k: rec[k] for k in ("mae", "lossless", "lossy", "train_time_s") if k in rec
                    }
                    continue
                t0 = time.time()
                obj, info = self.fit(train_days, seed, ckpt, fname)
                if self.mode == "full":
                    continue
                if self.kind in ("policy", "ppo"):
                    members.append(obj)
                    ev = evaluate_policy([obj], self.market, test_days, self.batteries)
                else:
                    ev = evaluate_forecaster(
                        obj,
                        self.market,
                        test_days,
                        self.batteries,
                        self.cfg.get("horizon_used", 1),
                        self.cfg.get("terminal_value", 0.0),
                        self.pred_kind(),
                        self.scheduler_factory(),
                    )
                    np.save(self.dir / f"{fname}_seed{seed}_pred.npy", ev["pred_day0"])
                    preds.append(ev["pred_day0"])
                rec = {
                    "exp": self.exp,
                    "name": self.name,
                    "hash": self.h,
                    "fold": fname,
                    "seed": seed,
                    "mae": ev["mae"],
                    "train_time_s": time.time() - t0,
                    "n_days": int(len(test_days)),
                }
                for b in self.batteries:
                    rec[b] = ev[b]["total_revenue"]
                    rec[b + "_daily"] = ev[b]["daily_revenue"].tolist()
                    rec[b + "_runtime_s"] = ev[b]["runtime_s"]
                fpath.write_text(json.dumps(rec))
                append_ledger(
                    {
                        "exp": self.exp,
                        "strategy": self.name,
                        "config": self.h,
                        "seed": seed,
                        "segment": fname,
                        "battery": "both",
                        "n_days": int(len(test_days)),
                        "mae": ev["mae"],
                        **{b: ev[b]["total_revenue"] for b in self.batteries},
                    }
                )
                summary["folds"][f"{fname}/{seed}"] = {
                    k: rec[k] for k in ("mae", "lossless", "lossy", "train_time_s") if k in rec
                }
                self.log(
                    f"[{self.exp}/{self.name}] {fname} seed{seed} "
                    + " ".join(f"{b}=${ev[b]['total_revenue']:.0f}" for b in self.batteries)
                    + f" mae={ev['mae']:.2f} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
            if self.mode == "full":
                continue
            if len(self.seeds) > 1:
                epath = self.dir / f"{fname}_ens.json"
                if not epath.exists():
                    if self.kind in ("policy", "ppo"):
                        ev = evaluate_policy(members, self.market, test_days, self.batteries)
                    else:
                        P = np.mean(preds, 0)
                        lookup = {int(d): i for i, d in enumerate(test_days)}

                        def fc(obs, predictions=P, index=lookup):
                            return np.stack([predictions[index[self._day_of(o)]] for o in obs])[
                                :, None, :, None
                            ]

                        ev = evaluate_forecaster(
                            fc,
                            self.market,
                            test_days,
                            self.batteries,
                            1,
                            self.cfg.get("terminal_value", 0.0),
                        )
                    rec = {
                        "fold": fname,
                        "mae": ev["mae"],
                        **{b: ev[b]["total_revenue"] for b in self.batteries},
                        **{b + "_daily": ev[b]["daily_revenue"].tolist() for b in self.batteries},
                    }
                    epath.write_text(json.dumps(rec))
                    append_ledger(
                        {
                            "exp": self.exp,
                            "strategy": self.name + "+ens",
                            "config": self.h,
                            "seed": -1,
                            "segment": fname,
                            "battery": "both",
                            "n_days": int(len(test_days)),
                            "mae": ev["mae"],
                            **{b: ev[b]["total_revenue"] for b in self.batteries},
                        }
                    )
                rec = json.loads(epath.read_text())
                summary["folds"][f"{fname}/ens"] = {
                    k: rec[k] for k in ("mae", "lossless", "lossy") if k in rec
                }
        if self.mode != "full":
            summary["totals"] = self.totals(summary["folds"])
            self.log(f"[{self.exp}/{self.name}] TOTAL {json.dumps(summary['totals'])}", flush=True)
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=1))
        return summary

    def _day_of(self, o):
        m = self.market
        k = np.where((m.month == o["month"]) & (m.dom == o["day"]))[0]
        k = [i for i in k if i >= 7]
        return int(k[0]) - 7

    def totals(self, folds):
        out = {}
        for b in list(self.batteries) + ["mae"]:
            per_seed = {}
            for key, rec in folds.items():
                fname, s = key.split("/")
                if b in rec:
                    per_seed.setdefault(s, []).append(rec[b])
            vals = {
                s: (float(np.nansum(v)) if b != "mae" else float(np.nanmean(v)))
                for s, v in per_seed.items()
                if len(v) == len(self.folds)
            }
            seed_vals = [v for s, v in vals.items() if s != "ens"]
            out[b] = {
                "seed_mean": float(np.mean(seed_vals)) if seed_vals else None,
                "seed_sd": float(np.std(seed_vals)) if len(seed_vals) > 1 else None,
                "ens": vals.get("ens"),
            }
        return out
