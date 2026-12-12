"""Convex PPI precision study (solvers tuned for distance to the exact solution; the accuracy study is in
convex_accuracy.py): multinomial logistic regression on unit-norm pixels (784 + bias -> 10), L2 strength mu.

PPI objective (teacher soft labels q = softmax(out-of-fold logits)):
    L(theta) = (1/W) sum_lab w_i [CE(theta; x_i, y_i) - lam CE(theta; x_i, q_i)] + lam (1/N) sum_pool CE(theta; x_j, q_j)
               + mu/2 |theta|^2
w = 1 under MCAR; under MNAR w_i = pi_hat_{y_i} / labelled share (BBSE prior, mean one). Convex for 0 <= lam <= 1.
Written as a finite sum over M = n + N items, sampled uniformly. Cost unit: one item gradient; one effective pass =
M of them. SVRG (Johnson & Zhang 2013) takes a full-gradient snapshot after every 2M inner samples and evaluates each
minibatch at theta and at the snapshot, so its snapshot and double gradients are counted.

Studies
    select_mu      mu in {1e-4, 1e-3, 1e-2} by weighted validation accuracy of the exact PPI solution (dev masks)
    tune           learning rate per solver by suboptimality after TUNE_PASSES passes (dev masks), per lambda
    convergence    20 masks x 2 scenarios x lambda in {1, 0.5}: distance to the exact solution in PPI standard errors
    methods        exact solutions of labelled-only, soft distillation and PPI (lambda 1, 0.5): test metrics
    coverage       fixed teacher (mask 100, its labels removed from the population); 200 labelled resamples per
                   scenario; CIs for 10 mean centred pool logits centred at each solver's estimate
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg

from ppi_mnar import core as C

MU_GRID = (1e-4, 1e-3, 1e-2)
LAMBDAS = (1.0, 0.5)
BATCH = 8
BUDGET = 50.0
GRID = tuple(np.round(np.arange(0.5, BUDGET + 1e-9, 0.5), 2))
TARGET_SE = 0.1
TUNE_PASSES = 10.0
# sgd_avg = constant-step SGD with Polyak-Ruppert averaging of the iterates after a 1-pass burn-in. It is appended
# last so that the random streams of the other solvers (seeded by their index) are unchanged.
SOLVERS = ("sgd_const", "sgd_decay", "adam", "svrg", "sgd_avg")
BASE_SOLVERS = SOLVERS[:4]
# "_pc" / "_pcall" variants: the same update rule with theta-free parts of the gradient precomputed (Problem.const_grad).
# Kept out of SOLVERS so existing cache fingerprints and random streams are unchanged; each shares its base solver's
# random stream (common random numbers).
PC_SOLVERS = tuple(f"{b}_{v}" for v in ("pc", "pcall") for b in ("sgd_decay", "adam", "sgd_avg"))
LR_GRID = {"sgd_const": (0.003, 0.01, 0.03, 0.1, 0.3), "sgd_decay": (0.1, 0.3, 1.0, 3.0, 10.0),
           "adam": (3e-4, 1e-3, 3e-3, 1e-2), "svrg": (0.1, 0.3, 1.0, 3.0), "sgd_avg": (0.003, 0.01, 0.03, 0.1, 0.3)}
AVG_BURN_IN = 1.0
COVERAGE_TEACHER = 100
COVERAGE_RESAMPLES = 200
COVERAGE_CHUNK = 25
COVERAGE_BUDGETS = (5.0, 10.0, 20.0)
COVERAGE_SOLVERS = ("sgd_const", "adam", "svrg", "sgd_avg")
Z = 1.959964


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def logsumexp(z):
    m = z.max(1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(1, keepdims=True)))[:, 0]


def unit_rows(images):
    x = images.reshape(len(images), -1).double().numpy()
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.hstack([x, np.ones((len(x), 1))])


class Problem:
    """PPI logistic objective as a finite sum; a_lab, a_qlab, a_pool generalise it to other estimators."""

    def __init__(self, X, Q, lab_rows, y_lab, weights, mu, lam=1.0, Xt=None, yt=None, a_lab=1.0, a_qlab=None, a_pool=None):
        self.X, self.Q, self.mu = X, Q, mu
        self.Xl, self.Ql = X[lab_rows], Q[lab_rows]
        self.Y = np.eye(10)[y_lab]
        self.w = weights / weights.mean()
        self.n, self.N = len(lab_rows), len(X)
        self.M, self.W = self.n + self.N, self.w.sum()
        self.lam = lam
        self.a_lab, self.a_qlab = a_lab, lam if a_qlab is None else a_qlab
        self.a_pool = lam if a_pool is None else a_pool
        self.scale_lab, self.scale_pool = self.M * self.w / self.W, self.M / self.N
        self.Xt, self.yt = Xt, yt
        self.val = None     # optional (Xv, yv, weights) for weighted validation accuracy
        self._c = {}

    def loss(self, th):
        zl, zp = self.Xl @ th.T, self.X @ th.T
        lse = logsumexp(zl)
        ce_y, ce_q = lse - (self.Y * zl).sum(1), lse - (self.Ql * zl).sum(1)
        pool = (logsumexp(zp) - (self.Q * zp).sum(1)).mean()
        return (self.w * (self.a_lab * ce_y - self.a_qlab * ce_q)).sum() / self.W + self.a_pool * pool + 0.5 * self.mu * (th ** 2).sum()

    def _res_lab(self, pl, rows=slice(None)):
        return self.a_lab * (pl - self.Y[rows]) - self.a_qlab * (pl - self.Ql[rows])

    def full_grad(self, th):
        pl, pp = softmax(self.Xl @ th.T), softmax(self.X @ th.T)
        return ((self.w[:, None] * self._res_lab(pl)).T @ self.Xl / self.W + self.a_pool * (pp - self.Q).T @ self.X / self.N
                + self.mu * th)

    def batch_grad(self, th, items):
        lab, pool = items[items < self.n], items[items >= self.n] - self.n
        g = np.zeros_like(th)
        if len(lab):
            g += (self.scale_lab[lab, None] * self._res_lab(softmax(self.Xl[lab] @ th.T), lab)).T @ self.Xl[lab]
        if len(pool):
            g += self.scale_pool * self.a_pool * (softmax(self.X[pool] @ th.T) - self.Q[pool]).T @ self.X[pool]
        return g / len(items) + self.mu * th

    def const_grad(self, variant):
        """Theta-free parts of the full gradient. Residuals are a_lab (p - y) - a_qlab (p - q) = (a_lab - a_qlab)(p - y)
        + a_qlab (q - y) on labelled items and a_pool (p - q) on pool items.
        pc:    the labelled rectifier a_qlab (q - y) x (at lambda 1 the whole labelled term).
        pcall: every theta-free term, i.e. also -a_lab y x on labelled and -a_pool q x on pool items.
        Computing either touches the items once."""
        if variant not in self._c:
            c = (self.w[:, None] * self.a_qlab * (self.Ql - self.Y)).T @ self.Xl / self.W
            if variant == "pcall":
                c = (self.w[:, None] * (self.a_qlab * self.Ql - self.a_lab * self.Y)).T @ self.Xl / self.W \
                    - self.a_pool * self.Q.T @ self.X / self.N
            self._c[variant] = c
        return self._c[variant]

    def batch_grad_pc(self, th, items, variant="pc"):
        """Unbiased minibatch gradient of the same objective with the same uniform sampler and scaling as batch_grad:
        only the theta-dependent part is sampled, const_grad(variant) is added exactly."""
        lab, pool = items[items < self.n], items[items >= self.n] - self.n
        g = np.zeros_like(th)
        if len(lab) and self.a_lab != self.a_qlab:
            r = softmax(self.Xl[lab] @ th.T) - (0.0 if variant == "pcall" else self.Y[lab])
            g += ((self.a_lab - self.a_qlab) * self.scale_lab[lab, None] * r).T @ self.Xl[lab]
        if len(pool):
            r = softmax(self.X[pool] @ th.T) - (0.0 if variant == "pcall" else self.Q[pool])
            g += self.scale_pool * self.a_pool * r.T @ self.X[pool]
        return g / len(items) + self.const_grad(variant) + self.mu * th

    def hvp(self, th, v):
        out = self.mu * v
        for X, coef in ((self.Xl, (self.a_lab - self.a_qlab) * self.w / self.W), (self.X, np.full(self.N, self.a_pool / self.N))):
            if not np.any(coef):
                continue
            p = softmax(X @ th.T)
            a = X @ v.T
            out = out + (coef[:, None] * (p * (a - (p * a).sum(1, keepdims=True)))).T @ X
        return out

    def test_metrics(self, th):
        pred = (self.Xt @ th.T).argmax(1)
        out = {"accuracy_pct": float(100 * (pred == self.yt).mean()),
               "low_group_recall_pct": float(100 * np.mean([(pred[self.yt == k] == k).mean() for k in range(5)]))}
        if self.val is not None:
            Xv, yv, wv = self.val
            out["validation_accuracy_pct"] = float(100 * (wv * ((Xv @ th.T).argmax(1) == yv)).sum() / wv.sum())
        return out


def exact(problem):
    shape = (10, problem.X.shape[1])

    def f(t):
        th = t.reshape(shape)
        return problem.loss(th), problem.full_grad(th).ravel()

    res = minimize(f, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 20000, "gtol": 1e-10, "ftol": 1e-16, "maxcor": 30})
    th = res.x.reshape(shape)
    gnorm = float(np.linalg.norm(problem.full_grad(th)))
    # strong convexity (mu > 0): f(th) - f* <= |grad f(th)|^2 / (2 mu)
    problem.exact_info = {"lbfgs_success": bool(res.success), "lbfgs_message": str(res.message), "lbfgs_iterations": int(res.nit),
                          "grad_norm": gnorm, "gap_bound": gnorm ** 2 / (2 * problem.mu)}
    return th, float(problem.loss(th))


def functionals(problem):
    xbar = problem.X.mean(0)
    out = []
    for k in range(10):
        c = np.tile(-xbar / 10, (10, 1))
        c[k] += xbar
        out.append(c)
    return np.stack(out)


def bread(problem, th, funcs):
    shape = th.shape
    op = LinearOperator((th.size, th.size), dtype=float, matvec=lambda v: problem.hvp(th, v.reshape(shape)).ravel())
    vs = []
    for c in funcs:
        v, info = cg(op, c.ravel(), rtol=1e-8, maxiter=5000)
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info}).")
        vs.append(v.reshape(shape))
    return np.stack(vs)


def standard_errors(problem, th, vs):
    pl, pp = softmax(problem.Xl @ th.T), softmax(problem.X @ th.T)
    res_l, res_p = problem._res_lab(pl), problem.a_pool * (pp - problem.Q)
    ses = []
    for v in vs:
        a = ((res_l @ v) * problem.Xl).sum(1)
        b = ((res_p @ v) * problem.X).sum(1)
        abar = (problem.w * a).sum() / problem.W
        ses.append(np.sqrt((problem.w ** 2 * (a - abar) ** 2).sum() / problem.W ** 2 + b.var() / problem.N))
    return np.array(ses)


def solve(problem, solver, lr, seed, th_hat, f_hat, funcs, ses, grid=GRID, keep_theta=False):
    solver, _, pc = solver.partition("_pc")
    pc = "pc" + pc if _ else None
    rng = np.random.default_rng([seed, 4040, SOLVERS.index(solver)])
    th = np.zeros_like(th_hat)
    M, b = problem.M, BATCH
    work, rows, gi, step, inner = 0.0, [], 0, 0, 0
    grad = (lambda t, i: problem.batch_grad_pc(t, i, pc)) if pc else problem.batch_grad
    m1 = v1 = snap = mu_snap = avg = None
    n_avg = 0
    targets = [g * M for g in grid]

    def record():
        nonlocal gi
        while gi < len(targets) and work >= targets[gi]:
            cur = avg if (solver == "sgd_avg" and avg is not None) else th
            err = np.abs((funcs * (cur - th_hat)).sum((1, 2))) / ses
            gap = float(problem.loss(cur) - f_hat)
            row = {"passes": grid[gi], "suboptimality": max(gap, 0.0), "objective_gap_signed": gap,
                   "max_err_over_se": float(err.max()), **problem.test_metrics(cur)}
            if keep_theta:
                row["theta"] = cur.copy()
            rows.append(row)
            gi += 1

    if pc:
        problem.const_grad(pc)
        work += M     # precomputing the constant part is charged one effective pass
        record()
    work0 = work      # averaging burn-in counts update passes only
    while gi < len(targets):
        if solver == "svrg" and (snap is None or inner >= 2 * M):
            snap, mu_snap, inner = th.copy(), problem.full_grad(th), 0
            work += M
            record()
            if gi >= len(targets):
                break
        items = rng.integers(0, M, b)
        step += 1
        if solver == "svrg":
            th = th - lr * (problem.batch_grad(th, items) - problem.batch_grad(snap, items) + mu_snap)
            work += 2 * b
            inner += b
        else:
            g = grad(th, items)
            work += b
            if solver in ("sgd_const", "sgd_avg"):
                th = th - lr * g
                if solver == "sgd_avg" and work - work0 >= AVG_BURN_IN * M:
                    n_avg += 1
                    avg = th.copy() if avg is None else avg + (th - avg) / n_avg
            elif solver == "sgd_decay":
                th = th - lr / (1 + step * b / M) * g
            else:
                if m1 is None:
                    m1, v1 = np.zeros_like(th), np.zeros_like(th)
                m1, v1 = 0.9 * m1 + 0.1 * g, 0.999 * v1 + 0.001 * g * g
                th = th - lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(v1 / (1 - 0.999 ** step)) + 1e-8)
        if not np.isfinite(th).all():
            for g_ in grid[gi:]:
                rows.append({"passes": g_, "suboptimality": 1e30, "max_err_over_se": 1e30, "accuracy_pct": 0.0,
                             "low_group_recall_pct": 0.0, "diverged": True})
            break
        record()
    return rows


# ----------------------------------------------------------------------------- per-mask problems

def mask_problem(scenario, seed, mu, lam, label_fraction=None, **coefs):
    case = C.mask_case(scenario, seed, label_fraction)
    X = unit_rows(case["images"])
    Q = softmax(case["teacher"].double().numpy())
    y = case["labels"]
    w = (C.class_weights(case["prior"], y[case["train"]]).double().numpy() if scenario != "mcar"
         else np.ones(len(case["train"])))
    Xt = unit_rows(case["test"][0])
    problem = Problem(X, Q, case["train"], y[case["train"]], w, mu, lam, Xt, case["test"][1].numpy(), **coefs)
    Xv, yv = X[case["val"]], y[case["val"]]
    return problem, (Xv, yv, case["val_weights"].double().numpy())


def prepare(problem):
    th, f = exact(problem)
    funcs = functionals(problem)
    return th, f, funcs, standard_errors(problem, th, bread(problem, th, funcs))


def mu_job(scenario, seed):
    C.configure_threads(1)
    out = []
    for mu in MU_GRID:
        problem, (Xv, yv, wv) = mask_problem(scenario, seed, mu, 1.0)
        th, _ = exact(problem)
        out.append({"scenario": scenario, "seed": seed, "mu": mu,
                    "validation_accuracy_pct": float(100 * (wv * ((Xv @ th.T).argmax(1) == yv)).sum() / wv.sum())})
    return out


def tune_job(scenario, seed, mu, lam, solvers=BASE_SOLVERS):
    C.configure_threads(1)
    problem, _ = mask_problem(scenario, seed, mu, lam)
    th, f, funcs, ses = prepare(problem)
    out = []
    for solver in solvers:
        for lr in LR_GRID[solver]:
            r = solve(problem, solver, lr, seed, th, f, funcs, ses, (TUNE_PASSES,))[-1]
            out.append({"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, "lr": lr, **r})
    return out


def convergence_job(scenario, seed, mu, lam, lrs, solvers=BASE_SOLVERS):
    C.configure_threads(1)
    problem, _ = mask_problem(scenario, seed, mu, lam)
    th, f, funcs, ses = prepare(problem)
    rows = []
    for solver in solvers:
        rows += [{"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, **r}
                 for r in solve(problem, solver, lrs[solver], seed, th, f, funcs, ses)]
    return {"rows": rows, "ess": float(problem.w.sum() ** 2 / (problem.w ** 2).sum()),
            "exact_test": problem.test_metrics(th), "se_mean": float(ses.mean())}


def methods_job(scenario, seed, mu):
    C.configure_threads(1)
    out = {"scenario": scenario, "seed": seed}
    for name, coefs in {"labelled_only": dict(a_lab=1.0, a_qlab=0.0, a_pool=0.0),
                        "soft_distill": dict(a_lab=1.0, a_qlab=0.0, a_pool=1.0),
                        "ppi_lam1": dict(lam=1.0), "ppi_lam05": dict(lam=0.5)}.items():
        lam = coefs.pop("lam", 1.0)
        problem, _ = mask_problem(scenario, seed, mu, lam, **coefs)
        th, _ = exact(problem)
        for k, v in problem.test_metrics(th).items():
            out[f"{name}_{k}"] = v
    return out


# ----------------------------------------------------------------------------- coverage

def coverage_population(scenario):
    case = C.mask_case(scenario, COVERAGE_TEACHER)
    keep = np.setdiff1d(np.arange(len(case["labels"])), case["train"])
    _, pi = C.reveal(case["labels"], scenario, COVERAGE_TEACHER)
    X = unit_rows(case["images"])[keep]
    return {"X": X, "Q": softmax(case["teacher"].double().numpy())[keep], "y": case["labels"][keep],
            "pi": pi[keep], "logits": case["teacher"][keep], "Xt": unit_rows(case["test"][0]), "yt": case["test"][1].numpy()}


def coverage_job(scenario, start, mu, lrs, solvers=COVERAGE_SOLVERS[:3]):
    C.configure_threads(1)
    pop = coverage_population(scenario)
    everyone = np.arange(len(pop["y"]))
    truth_problem = Problem(pop["X"], pop["Q"], everyone, pop["y"], np.ones(len(everyone)), mu, a_lab=1.0, a_qlab=0.0, a_pool=0.0)
    theta_star, _ = exact(truth_problem)
    rows = []
    for r in range(start, min(start + COVERAGE_CHUNK, COVERAGE_RESAMPLES)):
        rng = np.random.default_rng([COVERAGE_TEACHER, 3141, r, 0 if scenario == "mcar" else 1])
        lab = np.flatnonzero(rng.random(len(pop["pi"])) < pop["pi"])
        if scenario == "mcar":
            w = np.ones(len(lab))
        else:
            prior = C.bbse_prior(pop["logits"], lab, pop["y"])
            w = C.class_weights(prior, pop["y"][lab]).double().numpy()
        problem = Problem(pop["X"], pop["Q"], lab, pop["y"][lab], w, mu, 1.0, pop["Xt"], pop["yt"])
        th, f = exact(problem)
        funcs = functionals(problem)
        vs = bread(problem, th, funcs)
        se = standard_errors(problem, th, vs)
        truth = (funcs * theta_star).sum((1, 2))
        est = (funcs * th).sum((1, 2))
        base = {"scenario": scenario, "resample": r, "labels": len(lab), "ess": float(w.sum() ** 2 / (w ** 2).sum())}
        if "sgd_const" in solvers:     # the exact row is written once, by the base job
            rows.append({**base, "estimator": "exact", "passes": 0.0, **cover(est, se, truth, est, se)})
        for solver in solvers:
            for o in solve(problem, solver, lrs[solver], 10_000 + r, th, f, funcs, se, COVERAGE_BUDGETS, keep_theta=True):
                if "theta" not in o:
                    continue
                th_b = o["theta"]
                est_b = (funcs * th_b).sum((1, 2))
                rows.append({**base, "estimator": solver, "passes": o["passes"],
                             **cover(est_b, standard_errors(problem, th_b, vs), truth, est, se)})
    return rows


def cover(est, se, truth, est_hat, se_hat):
    hit = np.abs(est - truth) <= Z * se
    return {"coverage": float(hit.mean()), "all_covered": bool(hit.all()), "half_width": float((Z * se).mean()),
            "opt_error_over_se": float((np.abs(est - est_hat) / se_hat).max()),
            "bias_over_se_mean": float(((est - truth) / se).mean())}


# ----------------------------------------------------------------------------- drivers

def _pool(jobs_n):
    return ProcessPoolExecutor(max_workers=jobs_n, mp_context=get_context("spawn"))


def settings(**extra):
    """Module-level settings that change what a convex job computes (cache fingerprint)."""
    return {**C.split_settings(), "batch": BATCH, "budget": BUDGET, "avg_burn_in": AVG_BURN_IN, "tune_passes": TUNE_PASSES,
            "solvers": SOLVERS, "coverage": [COVERAGE_TEACHER, COVERAGE_RESAMPLES, COVERAGE_CHUNK, COVERAGE_BUDGETS], **extra}


def _cached(fn, keyed_args, folder, jobs_n, extra=None):
    """Per-key cache; a cached file is reused only if its fingerprint (function, arguments, settings) matches."""
    folder.mkdir(parents=True, exist_ok=True)
    results, pending = {}, {}
    with _pool(jobs_n) as pool:
        for key, args in keyed_args:
            path = folder / f"{key}.json"
            config = {"fn": fn.__name__, "args": args, "settings": settings(**(extra or {}))}
            if path.is_file() and C.cache_fresh(path, config):
                results[key] = json.loads(path.read_text(encoding="utf-8"))
            else:
                pending[pool.submit(fn, *args)] = (key, path, config)
        for future in as_completed(pending):
            key, path, config = pending[future]
            results[key] = future.result()
            C.save_json(path, results[key])
            C.mark_cache(path, config)
            print(f"{fn.__name__} {key} done ({len(results)}/{len(keyed_args)})", flush=True)
    return [results[k] for k, _ in keyed_args]


def run_all(jobs_n=8):
    out = C.RESULTS_DIR / "convex"
    out.mkdir(parents=True, exist_ok=True)
    cache = C.CACHE_DIR / "convex"
    dev = [(s, m) for s in C.SCENARIOS for m in C.DEV_MASKS]
    study = [(s, m) for s in C.SCENARIOS for m in C.STUDY_MASKS]

    mu_rows = [r for chunk in _cached(mu_job, [(f"mu_{s}_{m}", (s, m)) for s, m in dev], cache, jobs_n) for r in chunk]
    mu_table = pd.DataFrame(mu_rows).groupby("mu").validation_accuracy_pct.mean()
    mu = float(mu_table.idxmax())

    lrs = {}
    tune_rows = []
    for lam in LAMBDAS:
        rows = [r for chunk in _cached(tune_job, [(f"tune_l{lam:g}_{s}_{m}", (s, m, mu, lam)) for s, m in dev]
                                       + [(f"tune_avg_l{lam:g}_{s}_{m}", (s, m, mu, lam, ("sgd_avg",))) for s, m in dev],
                                       cache, jobs_n)
                for r in chunk]
        tune_rows += rows
        t = pd.DataFrame(rows)
        t["log_sub"] = np.log10(t.suboptimality.clip(lower=1e-16))
        lrs[f"{lam:g}"] = {s: {solver: float(t[(t.scenario == s) & (t.solver == solver)].groupby("lr").log_sub.mean().idxmin())
                              for solver in SOLVERS} for s in C.SCENARIOS}
    C.save_json(out / "settings.json", {"mu": mu, "mu_validation_accuracy": {f"{k:g}": float(v) for k, v in mu_table.items()},
                                        "learning_rates": lrs, "batch": BATCH, "budget_passes": BUDGET, "target_se": TARGET_SE})
    pd.DataFrame(tune_rows).to_csv(out / "tuning.csv", index=False)

    conv_rows, conv_info = [], []
    for lam in LAMBDAS:
        cases = _cached(convergence_job, [(f"conv_l{lam:g}_{s}_{m}", (s, m, mu, lam, lrs[f"{lam:g}"][s])) for s, m in study]
                        + [(f"conv_avg_l{lam:g}_{s}_{m}", (s, m, mu, lam, lrs[f"{lam:g}"][s], ("sgd_avg",))) for s, m in study],
                        cache, jobs_n)
        conv_rows += [r for c in cases[len(study):] for r in c["rows"]]
        for (s, m), c in zip(study, cases[:len(study)]):
            conv_rows += c["rows"]
            conv_info.append({"scenario": s, "seed": m, "lam": lam, "ess": c["ess"], "se_mean": c["se_mean"],
                              **{f"exact_{k}": v for k, v in c["exact_test"].items()}})
    pd.DataFrame(conv_rows).to_csv(out / "convergence.csv", index=False)
    pd.DataFrame(conv_info).to_csv(out / "convergence_masks.csv", index=False)

    methods = _cached(methods_job, [(f"methods_{s}_{m}", (s, m, mu)) for s, m in study], cache, jobs_n)
    pd.DataFrame(methods).to_csv(out / "methods.csv", index=False)

    starts = range(0, COVERAGE_RESAMPLES, COVERAGE_CHUNK)
    cov = _cached(coverage_job, [(f"coverage_{s}_{st}", (s, st, mu, lrs["1"][s])) for s in C.SCENARIOS for st in starts]
                  + [(f"coverage_avg_{s}_{st}", (s, st, mu, lrs["1"][s], ("sgd_avg",))) for s in C.SCENARIOS for st in starts],
                  cache, jobs_n)
    pd.DataFrame([r for chunk in cov for r in chunk]).to_csv(out / "coverage.csv", index=False)
    print(f"Saved convex results under {out}", flush=True)
