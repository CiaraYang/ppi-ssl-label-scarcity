"""Empirical break-even cost ratio with a paired mask bootstrap (runs/labelled_svrg_v2 -> report/labelled_svrg_v2).

For an arm A at horizon h: the smallest number of bounded-PPI updates u* at which the mask-averaged PPI accuracy
curve (checkpoints every 25 updates, monotone envelope, linear interpolation) first reaches A's mean accuracy at h.
Ratio = u* / h: how many times more PPI updates (= gradients) buy A's per-update gain. Bootstrap: resample the 20
masks with replacement, carrying each mask's whole PPI curve together with its arm result; replicates where the
curve never reaches the target inside the observed range are counted, not extrapolated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def ratio(curve_updates, curve, target, h):
    env = np.maximum.accumulate(curve)
    ok = np.where((curve_updates >= h) & (env >= target))[0]
    if not len(ok):
        return np.nan
    i = ok[0]
    if curve_updates[i] == h or env[i - 1] >= target:
        return curve_updates[i] / h
    u0, u1, a0, a1 = curve_updates[i - 1], curve_updates[i], env[i - 1], env[i]
    return (u0 + (target - a0) / (a1 - a0) * (u1 - u0)) / h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default="labelled_svrg_v2")
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    s = pd.read_csv(args.runs / args.name / "scores.csv", encoding="utf-8-sig")
    rng = np.random.default_rng(20261201)
    rows = []
    for regime, g in s.groupby("regime"):
        ppi = g[g.method == "ppi"].pivot_table(index="mask_seed", columns="updates", values="accuracy_pct")
        grid = [u for u in ppi.columns if u % 25 == 0]
        ppi = ppi[grid]
        u = np.array(grid)
        seeds = ppi.index.values
        for arm in ("lsvrg", "saga", "full_rectifier"):
            for h in (200, 350, 500):
                a = g[(g.method == arm) & (g.updates == h)].set_index("mask_seed").reindex(seeds)
                if a.accuracy_pct.isna().all():
                    continue
                cost = a.gradient_examples.mean() / (512 * h)
                point = ratio(u, ppi.values.mean(0), a.accuracy_pct.mean(), h)
                boots = []
                for _ in range(args.draws):
                    idx = rng.integers(0, len(seeds), len(seeds))
                    boots.append(ratio(u, ppi.values[idx].mean(0), a.accuracy_pct.values[idx].mean(), h))
                boots = np.array(boots)
                done = boots[~np.isnan(boots)]
                rows.append({"regime": regime, "arm": arm, "horizon": h, "arm_cost_ratio": cost,
                             "break_even_ratio": point, "ci95_low": np.quantile(done, 0.025),
                             "ci95_high": np.quantile(done, 0.975), "never_reached_fraction": float(np.isnan(boots).mean()),
                             "p_break_even_above_cost": float(np.mean(np.nan_to_num(boots, nan=np.inf) >= cost))})
    out = pd.DataFrame(rows)
    path = ROOT / "report" / args.name
    path.mkdir(parents=True, exist_ok=True)
    out.to_csv(path / "break_even_bootstrap.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
