"""Does an SVRG snapshot help PPI when the model is convex? (Experiment 1 of reports/PPI SVRG 正面结果方案.md)

Model: multinomial logistic regression on raw pixels scaled to unit L2 norm per image (784 + bias -> 10), L2
strength MU (unit-norm rows keep the condition number near 1e4, the regime of Johnson & Zhang 2013).
PPI objective (lambda = LAM, teacher soft labels q = softmax(OOF cross-fit logits)):
    L(theta) = (1/W) sum_lab w_i [CE(theta; x_i, y_i) - LAM * CE(theta; x_i, q_i)]
               + LAM * (1/N) sum_pool CE(theta; x_j, q_j) + MU/2 |theta|^2
with w = 1 (MCAR) or the design-known class weights (MNAR; oracle propensities normalised to mean 1).
For LAM <= 1 the objective is convex (CE = logsumexp - target . logits), and strongly convex with MU > 0.

It is written as a finite sum over M = n + N items (labelled items scaled by M w_i / W, pool items by M / N), so
SGD, Adam and SVRG all sample items uniformly. Cost unit: one item gradient; an "effective pass" is M of them.
SVRG (Johnson & Zhang 2013): inner minibatch steps g_S(theta) - g_S(snap) + g(snap); a full pass at every refresh,
refresh after REFRESH_SAMPLES = 2M inner samples, so cost per refresh cycle = 2 x 2M + M = 2.5 passes per 2M samples.

Reference solution theta_hat: L-BFGS to high precision. Statistical scale: for the 10 linear functionals
c_k(theta) = mean centred pool logit of class k, SE_k from the PPI sandwich (Hessian solves by CG). Metrics on a fixed pass
grid: suboptimality L(theta) - L(theta_hat), max_k |c_k(theta - theta_hat)| / SE_k, distance, test accuracy.
c_k uses CENTRED logits (class-k logit minus the mean logit), which softmax identifies; raw logits are only
pinned down by the L2 term.
Primary: effective passes until max_k error / SE_k <= 0.1 (runs that never reach it are right-censored at BUDGET).
Learning rates are tuned per solver on development masks 200-203 by suboptimality at TUNE_PASSES (never test data).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER

MU = 1e-3   # chosen from {1e-4, 1e-3, 1e-2} by IPW validation accuracy of the L-BFGS solution (dev mask 200)
LAM = 1.0
BATCH = 8    # small minibatches as in the SVRG literature; shared by every solver
BUDGET = 50.0
GRID = tuple(np.round(np.arange(0.5, BUDGET + 1e-9, 0.5), 2))
TARGET_SE = 0.1
TUNE_PASSES = 10.0
DEV_SEEDS = (200, 201, 202, 203)
SCENARIOS = ("mcar", "mnar_severe")
SOLVERS = ("sgd_const", "sgd_decay", "adam", "svrg")
LR_GRID = {"sgd_const": (0.003, 0.01, 0.03, 0.1, 0.3), "sgd_decay": (0.1, 0.3, 1.0, 3.0, 10.0),
           "adam": (3e-4, 1e-3, 3e-3, 1e-2), "svrg": (0.1, 0.3, 1.0, 3.0)}
initialize = base.initialize


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def logsumexp(z):
    m = z.max(1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(1, keepdims=True)))[:, 0]


class Problem:
    def __init__(self, x_pool, q_pool, positions, labels, weights, x_test, y_test, lam=LAM):
        self.lam = lam
        self.X = np.hstack([x_pool, np.ones((len(x_pool), 1))])                   # N x 785
        self.Q = q_pool                                                         # N x 10
        self.lab_rows = positions                                               # labelled rows in the pool
        self.Y = np.eye(10)[labels]                                             # n x 10
        self.w = weights / weights.mean()
        self.n, self.N = len(labels), len(x_pool)
        self.M = self.n + self.N
        self.W = self.w.sum()
        self.Xl = self.X[positions]
        self.Ql = self.Q[positions]
        self.scale_lab = self.M * self.w / self.W
        self.scale_pool = self.M / self.N
        self.Xt = np.hstack([x_test, np.ones((len(x_test), 1))])
        self.yt = y_test

    def loss(self, theta):
        zl, zp = self.Xl @ theta.T, self.X @ theta.T
        lse_l = logsumexp(zl)
        ce_y = lse_l - (self.Y * zl).sum(1)
        ce_q = lse_l - (self.Ql * zl).sum(1)
        pool = (logsumexp(zp) - (self.Q * zp).sum(1)).mean()
        return (self.w * (ce_y - self.lam * ce_q)).sum() / self.W + self.lam * pool + 0.5 * MU * (theta ** 2).sum()

    def full_grad(self, theta):
        pl, pp = softmax(self.Xl @ theta.T), softmax(self.X @ theta.T)
        rl = (self.w[:, None] * ((1 - self.lam) * pl - self.Y + self.lam * self.Ql)).T @ self.Xl / self.W
        rp = self.lam * (pp - self.Q).T @ self.X / self.N
        return rl + rp + MU * theta

    def batch_grad(self, theta, items):
        lab = items[items < self.n]
        pool = items[items >= self.n] - self.n
        g = np.zeros_like(theta)
        if len(lab):
            pl = softmax(self.Xl[lab] @ theta.T)
            g += ((self.scale_lab[lab, None] * ((1 - self.lam) * pl - self.Y[lab] + self.lam * self.Ql[lab])).T @ self.Xl[lab])
        if len(pool):
            pp = softmax(self.X[pool] @ theta.T)
            g += self.scale_pool * self.lam * (pp - self.Q[pool]).T @ self.X[pool]
        return g / len(items) + MU * theta

    def hvp(self, theta, v):
        """Hessian-vector product; the labelled part has curvature (1 - LAM) w_i/W, the pool part LAM/N."""
        out = MU * v
        for X, coef in ((self.Xl, (1 - self.lam) * self.w / self.W), (self.X, np.full(self.N, self.lam / self.N))):
            if not coef.any():
                continue
            p = softmax(X @ theta.T)
            a = X @ v.T                                                         # rows x 10
            d = p * (a - (p * a).sum(1, keepdims=True))
            out = out + (coef[:, None] * d).T @ X
        return out

    def test_accuracy(self, theta):
        return float(100 * ((self.Xt @ theta.T).argmax(1) == self.yt).mean())


def reference(problem):
    shape = (10, problem.X.shape[1])
    fun = lambda t: problem.loss(t.reshape(shape))
    jac = lambda t: problem.full_grad(t.reshape(shape)).ravel()
    res = minimize(fun, np.zeros(np.prod(shape)), jac=jac, method="L-BFGS-B",
                   options={"maxiter": 20000, "gtol": 1e-12, "ftol": 1e-16, "maxcor": 30})
    theta = res.x.reshape(shape)
    return theta, float(problem.loss(theta)), float(np.abs(problem.full_grad(theta)).max())


def standard_errors(problem, theta_hat):
    """SE of c_k(theta_hat) for c_k = mean centred pool logit of class k, by the PPI sandwich."""
    shape = theta_hat.shape
    op = LinearOperator((theta_hat.size, theta_hat.size), dtype=float,
                        matvec=lambda v: problem.hvp(theta_hat, v.reshape(shape)).ravel())
    xbar = problem.X.mean(0)
    pl, pp = softmax(problem.Xl @ theta_hat.T), softmax(problem.X @ theta_hat.T)
    res_l = (1 - problem.lam) * pl - problem.Y + problem.lam * problem.Ql                       # n x 10
    res_p = problem.lam * (pp - problem.Q)                                              # N x 10
    funcs, ses = [], []
    for k in range(10):
        c = np.tile(-xbar / 10, (10, 1))
        c[k] += xbar
        v, info = cg(op, c.ravel(), rtol=1e-10, maxiter=5000)
        if info != 0:
            raise RuntimeError(f"CG did not converge for functional {k} (info={info}).")
        v = v.reshape(shape)
        a = ((res_l @ v) * problem.Xl).sum(1)                                   # v . grad for each labelled item
        b = ((res_p @ v) * problem.X).sum(1)
        abar = (problem.w * a).sum() / problem.W
        var_lab = (problem.w ** 2 * (a - abar) ** 2).sum() / problem.W ** 2
        var_pool = b.var() / problem.N
        funcs.append(c)
        ses.append(float(np.sqrt(var_lab + var_pool)))
    return np.stack(funcs), np.array(ses)


def solve(problem, solver, lr, seed, theta_hat, f_hat, funcs, ses, grid=GRID, keep_theta=False):
    rng = np.random.default_rng([seed, 4040, SOLVERS.index(solver)])
    theta = np.zeros_like(theta_hat)
    M, b = problem.M, BATCH
    work, rows, gi = 0.0, [], 0
    m1 = v1 = None
    snap = mu_snap = None
    inner = 0
    step = 0
    targets = [g * M for g in grid]

    def record():
        nonlocal gi
        while gi < len(targets) and work >= targets[gi]:
            diff = theta - theta_hat
            err = np.abs((funcs * diff).sum((1, 2))) / ses
            rows.append({"passes": grid[gi], "suboptimality": max(float(problem.loss(theta) - f_hat), 0.0),
                         "max_err_over_se": float(err.max()), "distance": float(np.linalg.norm(diff)),
                         "test_accuracy_pct": problem.test_accuracy(theta)})
            if keep_theta:
                rows[-1]["theta"] = theta.copy()
            gi += 1

    while gi < len(targets):
        if solver == "svrg" and (snap is None or inner >= 2 * M):
            snap, mu_snap, inner = theta.copy(), problem.full_grad(theta), 0
            work += M
            record()
            if gi >= len(targets):
                break
        items = rng.integers(0, M, b)
        step += 1
        if solver == "svrg":
            g = problem.batch_grad(theta, items) - problem.batch_grad(snap, items) + mu_snap
            work += 2 * b
            inner += b
            theta = theta - lr * g
        else:
            g = problem.batch_grad(theta, items)
            work += b
            if solver == "sgd_const":
                theta = theta - lr * g
            elif solver == "sgd_decay":
                theta = theta - lr / (1 + step * b / M) * g                     # 1/t decay, one unit per pass
            else:
                if m1 is None:
                    m1, v1 = np.zeros_like(theta), np.zeros_like(theta)
                m1 = 0.9 * m1 + 0.1 * g
                v1 = 0.999 * v1 + 0.001 * g * g
                mh, vh = m1 / (1 - 0.9 ** step), v1 / (1 - 0.999 ** step)
                theta = theta - lr * mh / (np.sqrt(vh) + 1e-8)
        if not np.isfinite(theta).all():
            for g_ in grid[gi:]:
                rows.append({"passes": g_, "suboptimality": float("inf"), "max_err_over_se": float("inf"),
                             "distance": float("inf"), "test_accuracy_pct": float("nan")})
            break
        record()
    return rows


def unit_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def build(root, scenario, seed, lam=LAM):
    inputs = base.inputs
    images, y, reference_cfg = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, reference_cfg["label_n"], scenario, seed)
    visible = revealed[0]
    train_visible = visible[train_map[visible] >= 0]
    logits, _ = cf.cached_crossfit(root, scenario, seed, images, y, train_ids, train_visible, TEACHER["steps"], test)
    data, ipw, _, _ = fair.make_case(scenario, seed, images, logits, y, None, train_ids, train_map,
                                     reference_cfg["label_n"], "oracle", None, revealed_labels=revealed)
    pool_images, teacher, positions, labels = data
    x_pool = unit_rows(pool_images.reshape(len(pool_images), -1).double().numpy())
    q_pool = softmax(teacher.double().numpy())
    x_test = unit_rows(test[0].reshape(len(test[0]), -1).double().numpy())
    weights = np.ones(len(labels)) if scenario == "mcar" else ipw.double().numpy()
    return Problem(x_pool, q_pool, positions.numpy(), labels.numpy(), weights, x_test, test[1].numpy(), lam)


def prepare(root, scenario, seed, lam=LAM):
    problem = build(root, scenario, seed, lam)
    theta_hat, f_hat, grad_max = reference(problem)
    funcs, ses = standard_errors(problem, theta_hat)
    return problem, theta_hat, f_hat, grad_max, funcs, ses


def tune_mask(root, scenario, seed, lam=LAM):
    problem, theta_hat, f_hat, _, funcs, ses = prepare(root, scenario, seed, lam)
    grid = (TUNE_PASSES,)
    out = []
    for solver in SOLVERS:
        for lr in LR_GRID[solver]:
            row = solve(problem, solver, lr, seed, theta_hat, f_hat, funcs, ses, grid)[-1]
            out.append({"scenario": scenario, "mask_seed": seed, "solver": solver, "lr": lr, **row})
    return out


def run_mask(root, scenario, seed, lrs, lam=LAM):
    problem, theta_hat, f_hat, grad_max, funcs, ses = prepare(root, scenario, seed, lam)
    rows = []
    for solver in SOLVERS:
        for r in solve(problem, solver, lrs[scenario][solver], seed, theta_hat, f_hat, funcs, ses):
            rows.append({"scenario": scenario, "mask_seed": seed, "solver": solver, "lr": lrs[scenario][solver], **r})
    info = {"scenario": scenario, "mask_seed": seed, "labels": problem.n, "pool": problem.N,
            "ess": float(problem.w.sum() ** 2 / (problem.w ** 2).sum()), "reference_loss": f_hat,
            "reference_grad_max": grad_max, "reference_test_accuracy_pct": problem.test_accuracy(theta_hat),
            **{f"se_class_{k}": float(s) for k, s in enumerate(ses)}}
    return {"rows": rows, "info": info}


def passes_to_target(rows):
    for r in sorted(rows, key=lambda r: r["passes"]):
        if r["max_err_over_se"] <= TARGET_SE:
            return r["passes"], False
    return BUDGET, True


def write_results(out, cases, seeds):
    rows = [r for c in cases for r in c["rows"]]
    fair.write_csv(out / "curves.csv", rows)
    fair.write_csv(out / "masks.csv", [c["info"] for c in cases])
    rng = np.random.default_rng(20261202)
    summary = []
    for scenario in SCENARIOS:
        hit = {}
        for solver in SOLVERS:
            hit[solver] = [passes_to_target([r for r in rows if r["scenario"] == scenario and r["solver"] == solver
                                             and r["mask_seed"] == s]) for s in seeds]
        for solver in SOLVERS:
            p = np.array([h[0] for h in hit[solver]])
            censored = np.array([h[1] for h in hit[solver]])
            row = {"scenario": scenario, "solver": solver, "median_passes_to_target": float(np.median(p)),
                   "masks_reaching_target": int((~censored).sum())}
            if solver != "svrg":
                s_p = np.array([h[0] for h in hit["svrg"]])
                ratio = np.log(p / s_p)                                         # > 0: SVRG needs fewer passes
                boots = [np.mean(ratio[rng.integers(0, len(ratio), len(ratio))]) for _ in range(10000)]
                row.update({"log_ratio_vs_svrg_mean": float(ratio.mean()), "ratio_vs_svrg": float(np.exp(ratio.mean())),
                            "ratio_ci95_low": float(np.exp(np.quantile(boots, 0.025))),
                            "ratio_ci95_high": float(np.exp(np.quantile(boots, 0.975))),
                            "masks_svrg_faster": int((ratio > 0).sum()),
                            "note": "control censored at budget counts as BUDGET (ratio is a lower bound)"
                            if censored.any() else ""})
            summary.append(row)
    fair.write_csv(out / "passes_to_target.csv", summary)


def run(args):
    quick = getattr(args, "quick", False)
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    lam = float(getattr(args, "ppi_lambda", LAM))
    out = args.out / ("convex_ppi_svrg" if lam == LAM else f"convex_ppi_svrg_lam{lam:g}")
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-convex-ppi-svrg-1", "crossfit": cf.CROSSFIT_VERSION, "quick": quick, "mu": MU,
              "lambda": lam, "batch": BATCH, "budget_passes": BUDGET, "target_se": TARGET_SE,
              "tune_passes": TUNE_PASSES, "dev_seeds": list(DEV_SEEDS), "lr_grid": {k: list(v) for k, v in LR_GRID.items()},
              "scenarios": list(SCENARIOS), "mask_seeds": list(seeds), "python": platform.python_version()}
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"), initializer=initialize,
                                 initargs=(args.data_dir, args.reference_run, 1)) as pool:
            tune_path = out / "tuning.json"
            if tune_path.is_file():
                tuning = json.loads(tune_path.read_text(encoding="utf-8"))
            else:
                tuning = []
                for f in as_completed([pool.submit(tune_mask, args.out, s, d, lam) for s in SCENARIOS for d in DEV_SEEDS]):
                    tuning += f.result()
                fair.save_json(tune_path, tuning)
            fair.write_csv(out / "tuning.csv", tuning)
            lrs = {}
            for scenario in SCENARIOS:
                lrs[scenario] = {}
                for solver in SOLVERS:
                    cand = [r for r in tuning if r["scenario"] == scenario and r["solver"] == solver]
                    by_lr = {}
                    for r in cand:
                        by_lr.setdefault(r["lr"], []).append(np.log10(max(r["suboptimality"], 1e-16)))
                    lrs[scenario][solver] = min(by_lr, key=lambda lr: np.mean(by_lr[lr]))
            fair.save_json(out / "chosen_lrs.json", lrs)
            print(f"convex_ppi_svrg chosen learning rates: {lrs}", flush=True)
            cases, pending = {}, {}
            for scenario in SCENARIOS:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pending[pool.submit(run_mask, args.out, scenario, seed, lrs, lam)] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"convex_ppi_svrg {scenario} mask {seed} complete ({len(cases)}/{2 * len(seeds)})", flush=True)
        write_results(out, [cases[s, m] for s in SCENARIOS for m in seeds], list(seeds))
    print(f"Saved convex PPI SVRG results under {out}", flush=True)
