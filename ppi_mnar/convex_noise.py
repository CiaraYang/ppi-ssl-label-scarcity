"""Mechanism check at lambda 1, severe MNAR, masks 140-159: Adam at a fixed learning rate with the labelled-rectifier
sampling noise scaled by gamma.

    g = g_pc(theta, B) + gamma (c_B' - c_bar),   c_bar = Problem.const_grad("pc")

gamma 0 = adam_pc, gamma 1 with B' = B = the original minibatch gradient, "decoupled" draws B' independently (not tied
to the batch). At lambda 1 an item contributes to either a (pool) or c (labelled), never both, so E[a.c] per item is 0,
but trCov(a, c) = -E[a].E[c] is not; noise_moments includes it. Here it is about 2e4 times smaller than trVar(c), so the
decoupled arm's gradient noise matches gamma 1 to within 0.01%. Same learning rate, initialisation, minibatch
sequence and number of updates in every arm; compared at equal updates. Gradient noise is computed exactly
(noise_moments), because the labelled term is heavy-tailed and Monte Carlo probes miss its rare large batches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppi_mnar import convex as X
from ppi_mnar import core as C
from ppi_mnar.convex_accuracy import ACC_EVAL_GRID, _mu, _problem
from ppi_mnar.convex_baselines import PC_MASKS, PC_SCENARIO, _pc_extra

NOISE_LRS = (3e-4, 1e-3)
NOISE_ARMS = {"gamma0": (0.0, False), "gamma0.5": (0.5, False), "gamma1": (1.0, False), "decoupled": (1.0, True)}
NOISE_LAM = 1.0


def _const_batch(problem, items):
    """Minibatch estimate of the labelled rectifier a_qlab (q - y) x, same scaling as batch_grad (mean = const_grad('pc'))."""
    lab = items[items < problem.n]
    g = np.zeros((10, problem.X.shape[1]))
    if len(lab):
        g += (problem.scale_lab[lab, None] * problem.a_qlab * (problem.Ql[lab] - problem.Y[lab])).T @ problem.Xl[lab]
    return g / len(items)


def noise_moments(problem, th):
    """Exact single-item moments of the two parts of the minibatch gradient (items uniform over M, residual times x):
    a = theta-dependent part (what g_pc samples), c = labelled rectifier a_qlab (q - y) x. Returns trVar(a), trVar(c),
    trCov(a, c); a batch of b i.i.d. items divides each by b. Exact because ||r x^T||^2 = ||r||^2 ||x||^2."""
    pl, pp = X.softmax(problem.Xl @ th.T), X.softmax(problem.X @ th.T)
    sl = problem.scale_lab[:, None]
    ra_l = (problem.a_lab - problem.a_qlab) * sl * (pl - problem.Y)
    rc_l = problem.a_qlab * sl * (problem.Ql - problem.Y)
    ra_p = problem.scale_pool * problem.a_pool * (pp - problem.Q)
    xl, xp, M = (problem.Xl ** 2).sum(1), (problem.X ** 2).sum(1), problem.M
    a_bar, c_bar = (ra_l.T @ problem.Xl + ra_p.T @ problem.X) / M, rc_l.T @ problem.Xl / M
    var_a = (((ra_l ** 2).sum(1) * xl).sum() + ((ra_p ** 2).sum(1) * xp).sum()) / M - (a_bar ** 2).sum()
    var_c = ((rc_l ** 2).sum(1) * xl).sum() / M - (c_bar ** 2).sum()
    cov = ((ra_l * rc_l).sum(1) * xl).sum() / M - (a_bar * c_bar).sum()
    return float(var_a), float(var_c), float(cov)


def noise_job(scenario, seed, mu, lam, lr):
    """Adam with g = g_pc(theta, B) + gamma (c_B' - c_bar), c_bar = const_grad('pc'). B' = B, except 'decoupled' draws B'
    independently (same distribution, uncoupled from B). gamma 1 with B' = B is exactly the original minibatch gradient;
    gamma 0 is adam_pc. Every arm uses the same learning rate, initialisation, minibatch sequence (adam's stream) and
    number of updates; no precomputation cost is charged (mechanism comparison at equal updates)."""
    C.configure_threads(1)
    problem, (th_hat, f_hat, funcs, ses) = _problem(scenario, seed, mu, lam)
    cbar = problem.const_grad("pc")
    M, b = problem.M, X.BATCH
    targets = [p * M for p in ACC_EVAL_GRID]
    out = []
    for arm, (gamma, decoupled) in NOISE_ARMS.items():
        rng = np.random.default_rng([seed, 4040, X.SOLVERS.index("adam")])
        rng_c = np.random.default_rng([seed, 5050])
        th = np.zeros_like(th_hat)
        m1, v1 = np.zeros_like(th), np.zeros_like(th)
        step, gi, work, step_norm = 0, 0, 0.0, []

        def grad(t, items, items_c):
            return problem.batch_grad_pc(t, items, "pc") + gamma * (_const_batch(problem, items_c) - cbar)

        while gi < len(targets):
            items = rng.integers(0, M, b)
            items_c = rng_c.integers(0, M, b) if decoupled else items
            step += 1
            g = grad(th, items, items_c)
            m1, v1 = 0.9 * m1 + 0.1 * g, 0.999 * v1 + 0.001 * g * g
            upd = lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(v1 / (1 - 0.999 ** step)) + 1e-8)
            th = th - upd
            work += b
            step_norm.append(float(np.sqrt((upd ** 2).sum())))
            while gi < len(targets) and work >= targets[gi]:
                p = ACC_EVAL_GRID[gi]
                row = {"scenario": scenario, "seed": seed, "lam": lam, "lr": lr, "arm": arm, "passes": p,
                       "suboptimality": max(float(problem.loss(th) - f_hat), 0.0),
                       "max_err_over_se": float((np.abs((funcs * (th - th_hat)).sum((1, 2))) / ses).max()),
                       "mean_step_norm": float(np.mean(step_norm)),
                       "mean_sqrt_v": float(np.sqrt(v1 / (1 - 0.999 ** step)).mean()), **problem.test_metrics(th)}
                va, vc, cv = noise_moments(problem, th)
                row.update(var_a=va, var_c=vc, cov_ac=cv,
                           grad_mse=(va + gamma ** 2 * vc + (0.0 if decoupled else 2 * gamma * cv)) / b)
                out.append(row)
                step_norm = []
                gi += 1
    return out


def noise_study(jobs_n=6):
    mu, out = _mu(), C.RESULTS_DIR / "accuracy"
    keyed = [(f"noise_l{NOISE_LAM:g}_lr{lr:g}_{PC_SCENARIO}_{m}", (PC_SCENARIO, m, mu, NOISE_LAM, lr))
             for lr in NOISE_LRS for m in PC_MASKS]
    extra = {**_pc_extra(), "noise_arms": NOISE_ARMS}
    d = pd.DataFrame([r for chunk in X._cached(noise_job, keyed, C.CACHE_DIR / "convex_acc", jobs_n, extra) for r in chunk])
    d.to_csv(out / "adam_noise.csv", index=False)
    from ppi_mnar import runs
    r = runs.from_convex(d.rename(columns={"arm": "solver"}).assign(solver=lambda x: x.solver + "@" + x.lr.map(lambda v: f"{v:g}")),
                         "adam_noise", "none", "new_masks")
    rows = []
    for lr in NOISE_LRS:
        for arm in NOISE_ARMS:
            if arm != "gamma0":
                rows.append(runs.paired(r, "adam_noise", f"{arm}@{lr:g}", f"gamma0@{lr:g}", list(ACC_EVAL_GRID),
                                        "same_updates", "accuracy_pct"))
        rows.append(runs.paired(r, "adam_noise", f"decoupled@{lr:g}", f"gamma1@{lr:g}", list(ACC_EVAL_GRID),
                                "same_updates", "accuracy_pct"))
    p = pd.concat(rows, ignore_index=True)
    p.to_csv(out / "adam_noise_paired.csv", index=False)
    return d
