"""Diagnostics before new PPI variance-reduction arms (equal-label-budget cross-fit teacher).

Three measurements, same masks and OOF teacher logits as the other cross-fit studies:

1. Per-term gradient variance along the PPI-only trajectory. At theta_t (t in PROBE_STEPS, after t
   updates) draw K independent labelled and pool minibatches (256 each) and record, for the batch
   mean of each term, tr Cov (sum of coordinate variances) and the squared norm of the mean:
       sup          grad CE on the labelled batch
       beta_kd_lab  beta * grad KD on the labelled batch
       rect         sup - beta_kd_lab              (the PPI rectifier)
       rect_0_4 / rect_5_9   the rectifier's contribution from digits 0-4 / 5-9 in the batch
       beta_kd_pool beta * grad KD on the pool batch
       total        rect + beta_kd_pool            (the PPI-only gradient)
   Probes use their own RNG and torch.autograd.grad only, so training is unchanged (checked against
   the earlier PPI-only scores).
2. Full-labelled rectifier upper bound (C0): every update uses the rectifier averaged over ALL
   visible labels instead of a 256-image batch; pool term, beta schedule, init and pool batches are
   PPI-only's. This removes labelled sampling variance entirely. Compared with PPI-only at equal
   updates only (C0 costs ~5x PPI per update).
3. Overfitting signature (forward only, every SIGNAL_EVERY updates, both trajectories): KD to the
   teacher on labelled images minus KD on unlabelled pool images with the same teacher-predicted
   class, plus CE on the visible labels. If the rectifier makes the student "anti-fit" the teacher
   on labelled points, the gap grows late in training.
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

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_fair_ipw import shuffled_batches
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER

CHECKPOINTS = (200, 350, 500, 884)  # 884 = PPI-only's equal-budget point for the alpha-SVRG arms
PROBE_STEPS = (0, 25, 50, 100, 200, 350, 500)
PROBE_DRAWS = 20
SIGNAL_EVERY = 25
SIGNAL_UNLABELED = 4800
CHUNK = 800
TERMS = ("sup", "beta_kd_lab", "rect", "rect_0_4", "rect_5_9", "beta_kd_pool", "total")
TRAJECTORIES = ("ppi_only", "full_rectifier")
initialize = base.initialize


def flat(grads):
    return torch.cat([g.reshape(-1) for g in grads]).double()


def per_example_kd(logits, teacher, temperature):
    q = F.softmax(teacher / temperature, -1)
    return -(q * F.log_softmax(logits / temperature, -1)).sum(-1) * temperature**2


def probe(model, data, beta, temperature, rng, device):
    images, teacher, positions, labels = data
    params = tuple(model.parameters())
    draws = {term: [] for term in TERMS}
    batch = fair.FAIR_PROTOCOL.batch_size
    for _ in range(PROBE_DRAWS):
        lab = torch.from_numpy(rng.choice(len(labels), batch, replace=False))
        pool = torch.from_numpy(rng.choice(len(images), batch, replace=False))
        keys = positions[lab]
        logits = model(to_x(images, keys, device))
        y = labels[lab].to(device)
        ce = F.cross_entropy(logits, y, reduction="none")
        kd = per_example_kd(logits, teacher[keys].to(device), temperature)
        low = (y < 5).double()
        parts = {}
        for name, mask in (("0_4", low), ("5_9", 1 - low)):
            parts[f"ce_{name}"] = flat(torch.autograd.grad((ce * mask.float()).sum() / batch, params, retain_graph=True))
            parts[f"kd_{name}"] = flat(torch.autograd.grad((kd * mask.float()).sum() / batch, params, retain_graph=True))
        pool_kd = flat(torch.autograd.grad(
            auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature), params))
        sup = parts["ce_0_4"] + parts["ce_5_9"]
        kd_lab = parts["kd_0_4"] + parts["kd_5_9"]
        values = {"sup": sup, "beta_kd_lab": beta * kd_lab, "rect": sup - beta * kd_lab,
                  "rect_0_4": parts["ce_0_4"] - beta * parts["kd_0_4"],
                  "rect_5_9": parts["ce_5_9"] - beta * parts["kd_5_9"], "beta_kd_pool": beta * pool_kd}
        values["total"] = values["rect"] + values["beta_kd_pool"]
        for term in TERMS:
            draws[term].append(values[term])
    rows = {}
    for term, vectors in draws.items():
        stack = torch.stack(vectors)
        mean = stack.mean(0)
        rows[term] = {"tr_cov": float((stack - mean).square().sum(1).sum() / (len(vectors) - 1)),
                      "mean_sq_norm": float(mean.square().sum())}
    return rows


@torch.no_grad()
def signal(model, data, signal_ids, temperature, device):
    images, teacher, positions, labels = data
    out = {}
    for name, ids in (("labelled", positions), ("unlabelled", signal_ids)):
        kd, pred = [], []
        for start in range(0, len(ids), CHUNK):
            idx = ids[start:start + CHUNK]
            t = teacher[idx].to(device)
            kd.append(per_example_kd(model(to_x(images, idx, device)), t, temperature).cpu())
            pred.append(t.argmax(-1).cpu())
        out[name] = (torch.cat(kd).double(), torch.cat(pred))
    lab_kd, lab_pred = out["labelled"]
    un_kd, un_pred = out["unlabelled"]
    gaps, counts = np.zeros(10), np.zeros(10)
    for k in range(10):
        a, b = lab_pred == k, un_pred == k
        if a.any() and b.any():
            gaps[k] = float(lab_kd[a].mean() - un_kd[b].mean())
            counts[k] = int(a.sum())
    ce = []
    for start in range(0, len(positions), CHUNK):
        idx = positions[start:start + CHUNK]
        ce.append(F.cross_entropy(model(to_x(images, idx, device)), labels[start:start + CHUNK].to(device),
                                  reduction="sum").item())
    low = counts[:5].sum()
    return {"kd_labelled": float(lab_kd.mean()), "kd_unlabelled": float(un_kd.mean()),
            "kd_gap_same_teacher_class": float((gaps * counts).sum() / counts.sum()),
            "kd_gap_teacher_class_0_4": float((gaps[:5] * counts[:5]).sum() / low) if low else float("nan"),
            "kd_gap_teacher_class_5_9": float((gaps[5:] * counts[5:]).sum() / counts[5:].sum()),
            "ce_visible_labels": float(sum(ce) / len(positions))}


def train(kind, data, test, reference, seed, device, signal_ids):
    images, teacher, positions, labels = data
    protocol = fair.FAIR_PROTOCOL
    last = max(CHECKPOINTS)
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    unlabeled_fraction = 1 - len(labels) / len(images)
    labeled_batches = shuffled_batches(len(labels), protocol.batch_size, seed, 741)
    pool_batches = shuffled_batches(len(images), protocol.batch_size, seed, 5921)
    probe_rng = np.random.default_rng([seed, 90210])
    probes, signals, scores = [], [], []
    weights = torch.ones(len(labels))

    def record_probe(step):
        if kind == "ppi_only" and step in PROBE_STEPS:
            beta = ramp_strength(step, protocol.ramp_updates, settings, unlabeled_fraction)
            for term, row in probe(model, data, beta, temperature, probe_rng, device).items():
                probes.append({"updates": step, "beta": beta, "term": term, **row})
        if step % SIGNAL_EVERY == 0 or step in CHECKPOINTS:
            signals.append({"trajectory": kind, "updates": step, **signal(model, data, signal_ids, temperature, device)})

    record_probe(0)
    model.train()
    for step in range(1, last + 1):
        batch = next(labeled_batches)
        beta = ramp_strength(step - 1, protocol.ramp_updates, settings, unlabeled_fraction)
        optimizer.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        if kind == "ppi_only":  # identical to fair.fit("ipw_ppi", ...) with unit weights
            keys = positions[batch]
            logits = model(to_x(images, keys, device))
            y_batch, w_batch = labels[batch].to(device), weights[batch].to(device)
            loss = fair.weighted_supervised_loss(logits, y_batch, w_batch)
            labeled_aux = fair.weighted_auxiliary_loss(logits, teacher[keys].to(device), temperature, w_batch)
            pool_aux = auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature)
            loss = loss + beta * (pool_aux - labeled_aux)
            loss.backward()
        else:  # rectifier over all visible labels, accumulated in chunks
            n = len(positions)
            for start in range(0, n, CHUNK):
                keys = positions[start:start + CHUNK]
                logits = model(to_x(images, keys, device))
                part = (F.cross_entropy(logits, labels[start:start + CHUNK].to(device), reduction="sum")
                        - beta * per_example_kd(logits, teacher[keys].to(device), temperature).sum()) / n
                part.backward()
            pool_aux = auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature)
            (beta * pool_aux).backward()
            loss = pool_aux
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(f"Non-finite loss in {kind}, seed {seed}, update {step}.")
        optimizer.step()
        record_probe(step)
        if step in CHECKPOINTS:
            metrics, _, _ = evaluate(model, *test, device, reference["eval_batch_size"])
            scores.append({"method": kind, "checkpoint": f"step_{step}", "updates": step,
                           **{k: metrics[k] for k in METRICS}})
            model.train()
    return scores, probes, signals


def run_mask(root, scenario, seed):
    inputs = base.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, reference["label_n"], scenario, seed)
    visible = revealed[0]
    train_visible = visible[train_map[visible] >= 0]
    logits, _ = cf.cached_crossfit(root, scenario, seed, images, y, train_ids, train_visible, TEACHER["steps"], test)
    data, ipw, _, _ = fair.make_case(scenario, seed, images, logits, y, None, train_ids, train_map,
                                     reference["label_n"], "oracle", None, revealed_labels=revealed)
    unlabelled = np.setdiff1d(np.arange(len(data[0])), data[2].numpy())
    signal_ids = torch.from_numpy(np.sort(np.random.default_rng([seed, 4242]).choice(
        unlabelled, SIGNAL_UNLABELED, replace=False)))
    tag = {"scenario": scenario, "mask_seed": seed}
    case = {"scores": [], "probes": [], "signals": []}
    for kind in TRAJECTORIES:
        scores, probes, signals = train(kind, data, test, reference, seed, torch.device("cpu"), signal_ids)
        case["scores"] += [{**tag, **r} for r in scores]
        case["probes"] += [{**tag, **r} for r in probes]
        case["signals"] += [{**tag, **r} for r in signals]
    return case


def write_results(out, cases, scenarios, seeds):
    scores = [r for c in cases for r in c["scores"]]
    probes = [r for c in cases for r in c["probes"]]
    signals = [r for c in cases for r in c["signals"]]
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "gradient_probes.csv", probes)
    fair.write_csv(out / "overfit_signal.csv", signals)
    lookup = {(r["scenario"], r["method"], r["updates"], r["mask_seed"]): r for r in scores}
    paired, probe_summary = [], []
    for scenario in scenarios:
        for step in CHECKPOINTS:
            for metric in METRICS:
                diffs = [lookup[scenario, "full_rectifier", step, s][metric] - lookup[scenario, "ppi_only", step, s][metric]
                         for s in seeds]
                paired.append({"scenario": scenario, "contrast": "full_rectifier_vs_ppi_same_updates", "updates": step,
                               **interval_row(diffs, metric)})
        for step in PROBE_STEPS:
            rows = [r for r in probes if r["scenario"] == scenario and r["updates"] == step]
            total = np.mean([r["tr_cov"] for r in rows if r["term"] == "total"])
            for term in TERMS:
                sel = [r for r in rows if r["term"] == term]
                tr = float(np.mean([r["tr_cov"] for r in sel]))
                probe_summary.append({"scenario": scenario, "updates": step, "term": term, "masks": len(sel),
                                      "beta": sel[0]["beta"], "tr_cov": tr, "share_of_total_tr_cov": tr / total,
                                      "mean_sq_norm": float(np.mean([r["mean_sq_norm"] for r in sel]))})
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "gradient_probe_summary.csv", probe_summary)


def run(args):
    quick = getattr(args, "quick", False)
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    scenarios = ("mnar_severe", "mcar")
    out = args.out / "rectifier_diagnostic"
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-rectifier-diagnostic-1", "crossfit": cf.CROSSFIT_VERSION, "quick": quick,
              "scenarios": list(scenarios), "mask_seeds": list(seeds), "checkpoints": list(CHECKPOINTS),
              "probe_steps": list(PROBE_STEPS), "probe_draws": PROBE_DRAWS, "signal_every": SIGNAL_EVERY,
              "signal_unlabelled": SIGNAL_UNLABELED, "terms": list(TERMS), "trajectories": list(TRAJECTORIES),
              "python": platform.python_version(), "torch": str(torch.__version__)}
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        cases, pending = {}, {}
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"), initializer=initialize,
                                 initargs=(args.data_dir, args.reference_run, args.threads)) as pool:
            for scenario in scenarios:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pending[pool.submit(run_mask, args.out, scenario, seed)] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"rectifier_diagnostic {scenario} mask {seed} complete ({len(cases)}/{2 * len(seeds)})", flush=True)
        write_results(out, [cases[s, m] for s in scenarios for m in seeds], scenarios, list(seeds))
    print(f"Saved rectifier diagnostics under {out}", flush=True)
