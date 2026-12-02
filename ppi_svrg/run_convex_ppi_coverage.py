"""Do confidence intervals built from an inexactly optimised PPI estimate still cover? (convex PPI, lambda = 1)

Design (one setting per scenario):
- Teacher fixed: the OOF cross-fit teacher of mask TEACHER_MASK. Its training labels are removed from the
  population, so every resampled labelled set is independent of the teacher (the PPI requirement).
- Population E: the remaining training-pool images. Target theta* = argmin (1/|E|) sum_E CE(theta; x, y_true)
  + MU/2 |theta|^2, fitted on the hidden true labels. Estimands: the 10 mean centred logits c_k(theta*) on E.
- Each resample draws a labelled set from E by Bernoulli sampling with the design's class-level propensities
  (uniform for MCAR; digits 0-4 at 1/20 the rate of 5-9 for severe MNAR) and weights 1/pi (mean one). The PPI
  pool is E with teacher soft labels.
- Estimators: the exact PPI solution (L-BFGS) and SGD / Adam / SVRG iterates after BUDGETS effective passes,
  learning rates as chosen in the convex_ppi_svrg study. CI_k = c_k(theta_B) +- 1.96 SE_k(theta_B), sandwich SE
  with the Hessian ("bread") computed at each resample's own exact solution and the gradient covariance ("meat")
  at theta_B. (Version 1 fixed the bread at one pilot resample; under severe MNAR that underestimated SEs by up to
  ~2x and produced spurious undercoverage, so it was replaced.)
Reported: coverage of each functional, mean CI half-width, and optimisation error |c_k(theta_B - theta_hat)| / SE.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from ppi_svrg import crossfit as cf
from ppi_svrg import run_convex_ppi_svrg as C
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.run_mnist_teacher_quality import TEACHER

TEACHER_MASK = 100
RESAMPLES = 200
CHUNK = 25
BUDGETS = (5.0, 10.0, 20.0)
SOLVERS = ("sgd_const", "adam", "svrg")
Z = 1.959964
initialize = base.initialize


def population(root, scenario):
    """Pool E (teacher labels removed), teacher soft labels, true labels, class propensities, test set."""
    inputs = base.inputs
    images, y, ref = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, ref["label_n"], scenario, TEACHER_MASK)
    visible, pi_visible = revealed[0], np.asarray(revealed[1], dtype=float)
    train_visible = visible[train_map[visible] >= 0]
    logits, _ = cf.cached_crossfit(root, scenario, TEACHER_MASK, images, y, train_ids, train_visible, TEACHER["steps"], test)
    pool_y = y[train_ids].numpy() if hasattr(y, "numpy") else np.asarray(y)[train_ids]
    used = np.zeros(len(train_ids), bool)
    used[train_map[train_visible]] = True
    keep = np.where(~used)[0]
    vis_y = (y[visible].numpy() if hasattr(y, "numpy") else np.asarray(y)[visible])
    pi_class = np.array([pi_visible[vis_y == k].mean() for k in range(10)])
    pool_images = images[train_ids]
    x = C.unit_rows(pool_images.reshape(len(pool_images), -1).double().numpy())[keep]
    q = C.softmax(logits.double().numpy())[keep]
    x_test = C.unit_rows(test[0].reshape(len(test[0]), -1).double().numpy())
    return {"x": x, "q": q, "y": pool_y[keep], "pi_class": pi_class, "x_test": x_test, "y_test": test[1].numpy()}


def problem_for(pop, labelled, weights):
    return C.Problem(pop["x"], pop["q"], labelled, pop["y"][labelled], weights, pop["x_test"], pop["y_test"], lam=1.0)


def target(pop):
    everyone = np.arange(len(pop["y"]))
    full = C.Problem(pop["x"], pop["q"], everyone, pop["y"], np.ones(len(everyone)), pop["x_test"], pop["y_test"], lam=0.0)
    theta_star, _, _ = C.reference(full)
    return theta_star


def functionals(problem):
    xbar = problem.X.mean(0)
    out = []
    for k in range(10):
        c = np.tile(-xbar / 10, (10, 1))
        c[k] += xbar
        out.append(c)
    return np.stack(out)


def bread(problem, theta_hat, funcs):
    shape = theta_hat.shape
    op = LinearOperator((theta_hat.size, theta_hat.size), dtype=float,
                        matvec=lambda v: problem.hvp(theta_hat, v.reshape(shape)).ravel())
    vs = []
    for c in funcs:
        v, info = cg(op, c.ravel(), rtol=1e-8, maxiter=5000)
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info}).")
        vs.append(v.reshape(shape))
    return np.stack(vs)


def standard_errors(problem, theta, vs):
    pl, pp = C.softmax(problem.Xl @ theta.T), C.softmax(problem.X @ theta.T)
    res_l = -problem.Y + problem.Ql                                           # lambda = 1: theta-free rectifier
    res_p = pp - problem.Q
    ses = []
    for v in vs:
        a = ((res_l @ v) * problem.Xl).sum(1)
        b = ((res_p @ v) * problem.X).sum(1)
        abar = (problem.w * a).sum() / problem.W
        ses.append(np.sqrt((problem.w ** 2 * (a - abar) ** 2).sum() / problem.W ** 2 + b.var() / problem.N))
    return np.array(ses)


def draw(pop, scenario, rng):
    pi = pop["pi_class"][pop["y"]] if scenario != "mcar" else np.full(len(pop["y"]), pop["pi_class"].mean())
    labelled = np.where(rng.random(len(pi)) < pi)[0]
    return labelled, 1.0 / pi[labelled]


def run_chunk(root, scenario, start, lrs):
    pop = population(root, scenario)
    theta_star = target(pop)
    funcs = functionals(problem_for(pop, np.arange(2), np.ones(2)))      # depends on the pool only
    truth = (funcs * theta_star).sum((1, 2))
    rows = []
    for r in range(start, min(start + CHUNK, RESAMPLES)):
        rng = np.random.default_rng([TEACHER_MASK, 3141, r, 0 if scenario == "mcar" else 1])
        labelled, weights = draw(pop, scenario, rng)
        problem = problem_for(pop, labelled, weights)
        theta_hat, f_hat, _ = C.reference(problem)
        vs = bread(problem, theta_hat, funcs)
        se_hat = standard_errors(problem, theta_hat, vs)
        est_hat = (funcs * theta_hat).sum((1, 2))
        base_row = {"scenario": scenario, "resample": r, "labels": len(labelled),
                    "ess": float(problem.w.sum() ** 2 / (problem.w ** 2).sum())}
        rows.append({**base_row, "estimator": "exact", "passes": 0.0,                # 0 = exact solution
                     **record(est_hat, se_hat, truth, est_hat, se_hat)})
        for solver in SOLVERS:
            out = C.solve(problem, solver, lrs[solver], 10_000 + r, theta_hat, f_hat, funcs, se_hat,
                          grid=BUDGETS, keep_theta=True)
            for o in out:
                theta_b = o["theta"]
                if not np.isfinite(theta_b).all():
                    continue
                se_b = standard_errors(problem, theta_b, vs)
                est_b = (funcs * theta_b).sum((1, 2))
                rows.append({**base_row, "estimator": solver, "passes": o["passes"],
                             **record(est_b, se_b, truth, est_hat, se_hat)})
    return rows


def record(est, se, truth, est_hat, se_hat):
    cover = np.abs(est - truth) <= Z * se
    return {"coverage_mean": float(cover.mean()), "all_covered": bool(cover.all()),
            "half_width_mean": float((Z * se).mean()),
            "opt_error_over_se_max": float((np.abs(est - est_hat) / se_hat).max()),
            **{f"covered_{k}": bool(c) for k, c in enumerate(cover)}}


def run(args):
    quick = getattr(args, "quick", False)
    out = args.out / "convex_ppi_coverage_v2"
    out.mkdir(parents=True, exist_ok=True)
    lrs = json.loads((args.out / "convex_ppi_svrg" / "chosen_lrs.json").read_text(encoding="utf-8"))
    resamples = CHUNK if quick else RESAMPLES
    design = {"version": "mnist-convex-ppi-coverage-2", "bread": "per-resample at the exact solution", "crossfit": cf.CROSSFIT_VERSION, "quick": quick,
              "teacher_mask": TEACHER_MASK, "resamples": resamples, "budgets": list(BUDGETS), "solvers": list(SOLVERS),
              "mu": C.MU, "batch": C.BATCH, "lambda": 1.0, "learning_rates": lrs, "python": platform.python_version()}
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        rows, pending = [], {}
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"), initializer=initialize,
                                 initargs=(args.data_dir, args.reference_run, 1)) as pool:
            for scenario in C.SCENARIOS:
                for start in range(0, resamples, CHUNK):
                    path = out / f"chunk_{scenario}_{start}.json"
                    if path.is_file():
                        rows += json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pending[pool.submit(run_chunk, args.out, scenario, start, lrs[scenario])] = path
            for future in as_completed(pending):
                path = pending[future]
                chunk = future.result()
                fair.save_json(path, chunk)
                rows += chunk
                print(f"convex_ppi_coverage {path.stem} complete", flush=True)
        fair.write_csv(out / "coverage.csv", rows)
    print(f"Saved convex PPI coverage results under {out}", flush=True)
