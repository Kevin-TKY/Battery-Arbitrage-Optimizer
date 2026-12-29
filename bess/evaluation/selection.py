"""Shared second-look paired bootstrap and selection rule (phase 91)."""

import numpy as np


def block_bootstrap_ci(diff, rng, L=7, Bn=2000):
    n = len(diff)
    idx = np.arange(n)
    nb = int(np.ceil(n / L))
    sums = []
    for _ in range(Bn):
        starts = rng.integers(0, n - L + 1, nb)
        take = np.concatenate([idx[s : s + L] for s in starts])[:n]
        sums.append(diff[take].sum())
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


def select(b, rows, dev_tot, base, oracle, rng):
    """Score ordered daily revenues against mean7, tf_03 and the dev winner."""
    D = max([n for n in rows if dev_tot.get(n) is not None], key=lambda n: dev_tot[n])
    ref = rows["ref:s1_tf_03"]
    out = []
    for n, d in rows.items():
        row = {
            "entrant": n,
            "total": round(float(d.sum())),
            "pct_oracle": round(100 * d.sum() / oracle, 2),
            "dev_total": dev_tot.get(n),
        }
        for tag, other in (("mean7", base), ("tf03", ref), ("D", rows[D])):
            if tag == "D" and n == D:
                continue
            diff = d - other
            lo, hi = block_bootstrap_ci(diff, rng)
            pct = 100 * diff.sum() / other.sum()
            verdict = "採用" if (lo > 0 and pct >= 2) else ("不採用" if hi < 0 else "無差異")
            row[f"vs_{tag}"] = {
                "diff": round(float(diff.sum())),
                "ci": [round(lo), round(hi)],
                "pct": round(pct, 2),
                "verdict": verdict,
            }
        out.append(row)
    better = [r for r in out if r["entrant"] != D and r["vs_D"]["ci"][0] > 0]
    if better:
        pick = max(better, key=lambda r: r["total"])["entrant"]
        rule = "step 3: paired CI vs D entirely > 0"
    elif next(r for r in out if r["entrant"] == D)["vs_tf03"]["diff"] < 0 and D != "ref:s1_tf_03":
        pick = "ref:s1_tf_03"
        rule = "step 4: D not directionally better than tf_03 -> tf_03"
    else:
        pick = D
        rule = "step 5: D stands"
    incumbent = f"incumbent:combo_best_single_{b}"
    return {
        "oracle": round(oracle),
        "mean7_total": round(float(base.sum())),
        "D": D,
        "pick": pick,
        "rule": rule,
        "pick_is_incumbent": pick == incumbent,
        "rows": out,
    }
