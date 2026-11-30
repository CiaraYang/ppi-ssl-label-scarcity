"""Gradient diagnostic for question (a): does the PPI gradient behave as PPI theory says?

PPI theory is a statement about an estimator, not about test accuracy. Here the estimand is the
gradient of the true-label cross-entropy over the whole 24,000-image student training pool,

    g* = grad (1/N) sum_i CE(f(x_i), y_i),

which the simulation can compute because every label is known to us (the student sees ~2,400).
At a fixed parameter state, each minibatch estimator below is drawn K times and we report

    relative bias  = ||E g - g*|| / ||g*||    (bias^2 corrected for the K-draw noise)
    relative noise = sqrt(tr Var g) / ||g*||   (per-step sampling noise)

Estimators (labelled batch b = 256 from the visible labels, pool batch b = 256 from all 24,000):
    supervised     g_lab                                     labels only (classical)
    teacher_only   g_imp(pool)                               imputation with teacher probabilities
    ppi_1          g_lab + (g_imp(pool) - g_imp(lab))        original PPI, lambda = 1
    ppi_beta       g_lab + beta (g_imp(pool) - g_imp(lab))   lambda = 0.42 rho, the training strength
    ipw_supervised, ipw_ppi_beta (MNAR only)                 labelled terms with oracle IPW weights

g_imp is the cross-entropy gradient against the teacher's class probabilities (temperature 1, so
it has the same scale as the true-label gradient; training used T = 1.5). Under MCAR, theory says
supervised and PPI are unbiased for g* (up to the finite labelled set) and teacher_only is biased
by the teacher's errors; PPI has lower noise than supervised only if the teacher is good enough.

The parameter state is the supervised-Adam model after STATES updates on the same mask. It never
reads the teacher, so every teacher is diagnosed at the same parameters.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import run_mnist_teacher_quality as tq
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, make_optimizer
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x

STATES = (100, 400)
DRAWS = 64
BATCH = 256
ESTIMATORS = ("supervised", "teacher_only", "ppi_1", "ppi_beta", "ipw_supervised", "ipw_ppi_beta")


def flat_grad(model, loss):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)]).double()


def imputed_loss(logits, teacher_logits, weights=None):
    q = F.softmax(teacher_logits, -1)
    per = -(q * F.log_softmax(logits, -1)).sum(-1)
    return per.mean() if weights is None else (per * weights).mean()


def supervised_states(images, labels, positions, seed, reference):
    """Supervised Adam with the study's optimizer and batch order; return CPU state dicts."""
    seed_everything(seed)
    model = StudentMLP()
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    batches = fair.shuffled_batches(len(labels), BATCH, seed, 741)
    states = {}
    for step in range(1, max(STATES) + 1):
        batch = next(batches)
        loss = F.cross_entropy(model(to_x(images, positions[batch], torch.device("cpu"))), labels[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in STATES:
            states[step] = {k: v.clone() for k, v in model.state_dict().items()}
    return states


class Moments:
    def __init__(self):
        self.total, self.squared, self.n = None, 0.0, 0

    def add(self, g):
        self.total = g.clone() if self.total is None else self.total.add_(g)
        self.squared += float(g.dot(g))
        self.n += 1

    def summary(self, target):
        mean = self.total / self.n
        variance = max(0.0, (self.squared - self.n * float(mean.dot(mean))) / (self.n - 1))
        bias_sq = max(0.0, float((mean - target).dot(mean - target)) - variance / self.n)
        norm = float(target.norm())
        return {"relative_bias": np.sqrt(bias_sq) / norm, "relative_noise": np.sqrt(variance) / norm,
                "relative_rmse": np.sqrt(bias_sq + variance) / norm}


def run_mask(out, scenario, seed, teacher_names):
    inputs = tq.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map = inputs["train_ids"], inputs["train_map"]
    revealed = simulate_labels(y, inputs["teachers"]["external_30000"], reference["label_n"], scenario, seed,
                               inputs["visible"])
    pool_x = to_x(images, torch.from_numpy(train_ids), torch.device("cpu"))
    pool_y = torch.from_numpy(y[train_ids])
    cases = {}
    for name in teacher_names:
        if name == tq.CROSSFIT:
            path = out.parent / "teacher_followup" / "crossfit" / f"{scenario}_{seed}.pt"
            logits = torch.load(path, map_location="cpu", weights_only=True)
        else:
            logits = inputs["teachers"][name]
        cases[name] = fair.make_case(scenario, seed, images, logits, y, inputs["visible"], train_ids, train_map,
                                     reference["label_n"], "oracle", None, revealed_labels=revealed)
    data, ipw, _, counts = next(iter(cases.values()))
    _, _, positions, labels = data
    lab_x = to_x(images, torch.from_numpy(train_ids)[positions], torch.device("cpu"))
    rho = 1 - len(labels) / len(train_ids)
    settings = PPI_CONFIG["adam"]
    beta = settings["alpha"] * settings["u_max"] * rho
    trivial = bool(torch.all(ipw == 1))
    states = supervised_states(images[train_ids], labels, positions, seed, reference)
    model = StudentMLP()
    rows = []
    for step, state in states.items():
        model.load_state_dict(state)
        model.eval()  # no dropout or batch norm; eval only fixes the mode
        target = torch.zeros(sum(p.numel() for p in model.parameters()), dtype=torch.float64)
        for start in range(0, len(pool_y), 4000):
            chunk = slice(start, start + 4000)
            target += flat_grad(model, F.cross_entropy(model(pool_x[chunk]), pool_y[chunk], reduction="sum"))
        target /= len(pool_y)
        rng = np.random.default_rng(np.random.SeedSequence([seed, step, 3301]))
        draws = [(rng.choice(len(labels), BATCH, replace=False), rng.choice(len(pool_y), BATCH, replace=False))
                 for _ in range(DRAWS)]
        for name, (data_t, ipw_t, _, _) in cases.items():
            teacher_pool = data_t[1]
            moments = {e: Moments() for e in ESTIMATORS if not (trivial and e.startswith("ipw"))}
            for lab, pool in draws:
                lab_t = torch.from_numpy(lab)
                x, yy = lab_x[lab_t], labels[lab_t]
                t_lab = teacher_pool[positions[lab_t]]
                logits = model(x)
                g_lab = flat_grad(model, F.cross_entropy(logits, yy))
                c_lab = flat_grad(model, imputed_loss(logits, t_lab))
                pool_t = torch.from_numpy(pool)
                c_pool = flat_grad(model, imputed_loss(model(pool_x[pool_t]), teacher_pool[pool_t]))
                moments["supervised"].add(g_lab)
                moments["teacher_only"].add(c_pool)
                moments["ppi_1"].add(g_lab + (c_pool - c_lab))
                moments["ppi_beta"].add(g_lab + beta * (c_pool - c_lab))
                if not trivial:
                    w = ipw_t[lab_t].float()
                    g_lab_w = flat_grad(model, (F.cross_entropy(logits, yy, reduction="none") * w).mean())
                    c_lab_w = flat_grad(model, imputed_loss(logits, t_lab, w))
                    moments["ipw_supervised"].add(g_lab_w)
                    moments["ipw_ppi_beta"].add(g_lab_w + beta * (c_pool - c_lab_w))
            for estimator, m in moments.items():
                rows.append({"scenario": scenario, "mask_seed": seed, "teacher": name, "state_update": step,
                             "estimator": estimator, "beta": beta, **m.summary(target)})
    return {"split": counts, "rows": rows}


def run(args):
    quick = getattr(args, "quick", False)
    seeds = tq.MASK_SEEDS[:1] if quick else tq.MASK_SEEDS[:args.teacher_masks]
    names = ("external_30000", "external_300", tq.CROSSFIT) if quick else (*tq.EXTERNAL, tq.CROSSFIT)
    teacher_dir = args.out / "teacher_quality"
    for scenario in tq.SCENARIOS:
        for seed in seeds:
            if not (args.out / "teacher_followup" / "crossfit" / f"{scenario}_{seed}.pt").is_file():
                raise FileNotFoundError("Run --study teacher_followup first; cross-fit logits are reused from it.")
    out = args.out / "gradient_diagnostic"
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-gradient-diagnostic-1", "quick": quick, "scenarios": list(tq.SCENARIOS),
              "mask_seeds": list(seeds), "teachers": list(names), "states": list(STATES), "draws": DRAWS,
              "batch": BATCH, "estimators": list(ESTIMATORS), "imputation_temperature": 1.0,
              "python": platform.python_version(), "torch": str(torch.__version__)}
    torch.set_num_threads(args.threads)
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        worker = (args.data_dir, args.reference_run, teacher_dir, args.threads, names)
        cases, pending = {}, {}
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"),
                                 initializer=tq.initialize, initargs=worker) as pool:
            for scenario in tq.SCENARIOS:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pending[pool.submit(run_mask, out, scenario, seed, names)] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"gradient_diagnostic {scenario} mask {seed} complete "
                      f"({len(cases)}/{len(tq.SCENARIOS) * len(seeds)})", flush=True)
        rows = [r for s in tq.SCENARIOS for m in seeds for r in cases[s, m]["rows"]]
        fair.write_csv(out / "gradient_rows.csv", rows)
    print(f"Saved gradient diagnostic under {out}", flush=True)
