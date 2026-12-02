"""Recheck the 400-step light snapshot and test a cached last-layer control variate."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg import crossfit, run_mnist_crossfit as base, run_mnist_fair_ipw as fair, snapshots
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.ppi_core import PPI_CONFIG
from ppi_svrg.run_mnist_bounded_ppi import KL_CAP
from ppi_svrg.run_mnist_labelled_svrg import per_image
from ppi_svrg.run_mnist_missingness import interval_row
from ppi_svrg.run_mnist_ppi_svrg import to_x
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER


SCENARIO = "mnar_severe"
LEGACY_STEP = 400
HEAD_STEPS = (200, 350, 400, 500)
METRICS = ("accuracy_pct", "macro_f1", "low_group_recall_pct")


class CachedHeadSnapshot:
    """Apply a labelled-rectifier control variate to the final linear layer only.

    At a refresh, cache each labelled sample's final-layer input and rectifier
    derivative with respect to its logits. The weight gradient is their outer
    product. The minibatch subtraction and full-mean addition share this cache
    and the same frozen beta. Earlier layers receive the usual bounded PPI gradient.
    """

    def __init__(self, data, refresh):
        self.data = data
        self.refresh = refresh
        self.temperature = PPI_CONFIG["adam"]["temperature"]

    @torch.no_grad()
    def rebuild(self, model, beta):
        images, teacher, positions, labels = self.data
        feature_model = torch.nn.Sequential(*list(model.children())[:-1])
        self.features = torch.cat([feature_model(to_x(images, ids, "cpu")) for ids in positions.split(800)])
        with torch.enable_grad():
            logits = model[-1](self.features).detach().requires_grad_()
            ce, kd = per_image(logits, teacher[positions], labels, self.temperature)
            self.residual, = torch.autograd.grad((ce - beta * kd).sum(), logits)
        self.anchor_weight = self.residual.T @ self.features / len(labels)
        self.anchor_bias = self.residual.mean(0)

    @torch.no_grad()
    def __call__(self, model, batch, step, beta):
        if (step - 1) % self.refresh == 0:
            self.rebuild(model, beta)
        residual = self.residual[batch]
        weight = residual.T @ self.features[batch] / len(batch)
        model[-1].weight.grad.add_(self.anchor_weight - weight)
        model[-1].bias.grad.add_(self.anchor_bias - residual.mean(0))


def run_mask(root, seed, quick):
    inputs = base.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, reference["label_n"], SCENARIO, seed)
    visible = revealed[0]
    train_visible = visible[train_map[visible] >= 0]
    logits, _ = crossfit.cached_crossfit(
        root, SCENARIO, seed, images, y, train_ids, train_visible, 60 if quick else TEACHER["steps"], test
    )
    data, ipw, validation, _ = fair.make_case(
        SCENARIO, seed, images, logits, y, None, train_ids, train_map, reference["label_n"], "oracle",
        None, revealed_labels=revealed
    )
    weights = torch.ones_like(ipw)
    protocol = fair.FAIR_PROTOCOL
    digest = crossfit.tensor_digest(data[1])
    standard, _ = snapshots.sweep_plan((LEGACY_STEP,))
    light = standard["subsampled_svrg"]
    checkpoints = (10,) if quick else HEAD_STEPS
    legacy_step = checkpoints[0] if quick else LEGACY_STEP
    head_points = {f"step_{step}": step for step in checkpoints}
    light_point = {f"step_{legacy_step}": legacy_step}
    head = CachedHeadSnapshot(data, protocol.refresh_interval)
    specs = {
        "soft_distill": ("soft_distill", protocol, light_point, None, None, None),
        "ppi": ("ipw_ppi", protocol, light_point, None, None, None),
        "light_snapshot": (light.mode, light.protocol, light_point, light.correction_size, None, None),
        "bounded_ppi": ("ipw_ppi", protocol, head_points, None, KL_CAP, None),
        "bounded_light_snapshot": (
            light.mode, light.protocol, light_point, light.correction_size, KL_CAP, None
        ),
        "cached_head_snapshot": ("ipw_ppi", protocol, head_points, None, KL_CAP, head),
    }
    order = np.random.default_rng(seed).permutation(list(specs))
    scores = []
    for name in order:
        mode, config, points, correction_size, cap, control = specs[name]
        rows, _, _ = fair.fit(
            mode, data, weights, validation, test, config, reference, seed, torch.device("cpu"), (), False,
            fixed_checkpoints=points, snapshot_batch_size=correction_size, labelled_kl_cap=cap,
            gradient_control=control
        )
        for row in rows:
            updates = row["updates"]
            cache_refreshes = (updates - 1) // protocol.refresh_interval + 1 if control is not None else 0
            scores.append({
                "mask_seed": seed, "method": str(name), "updates": updates, "teacher_logits_sha256": digest,
                "full_backprop_examples": row["gradient_examples"],
                "additional_snapshot_forward_examples": cache_refreshes * len(train_visible),
                "training_seconds": row["training_seconds"],
                **{metric: row[metric] for metric in METRICS},
            })
    return scores


def write_results(out, cases, quick):
    scores = [row for seed in sorted(cases) for row in cases[seed]]
    fair.write_csv(out / "scores.csv", scores)
    if quick:
        return
    lookup = {(r["mask_seed"], r["method"], r["updates"]): r for r in scores}
    comparisons = [
        ("light_snapshot", "ppi", LEGACY_STEP),
        ("light_snapshot", "soft_distill", LEGACY_STEP),
        ("bounded_light_snapshot", "bounded_ppi", LEGACY_STEP),
        ("bounded_light_snapshot", "soft_distill", LEGACY_STEP),
        ("cached_head_snapshot", "soft_distill", LEGACY_STEP),
        *(("cached_head_snapshot", "bounded_ppi", step) for step in HEAD_STEPS),
    ]
    summaries = []
    for treated, control, step in comparisons:
        pairs = [(lookup[seed, treated, step], lookup[seed, control, step]) for seed in sorted(cases)]
        if any(a["teacher_logits_sha256"] != b["teacher_logits_sha256"] for a, b in pairs):
            raise ValueError("Each paired comparison must use the same OOF Teacher predictions.")
        for metric in METRICS:
            differences = [a[metric] - b[metric] for a, b in pairs]
            summaries.append({"treated": treated, "control": control, "updates": step,
                              **interval_row(differences, metric)})
    fair.write_csv(out / "paired_comparisons.csv", summaries)


def run(args):
    out = args.out / "snapshot_followup"
    out.mkdir(parents=True, exist_ok=True)
    seeds = MASK_SEEDS[:1 if args.quick else args.teacher_masks]
    design = {
        "version": 1, "scenario": SCENARIO, "quick": args.quick, "mask_seeds": list(seeds),
        "crossfit": crossfit.CROSSFIT_VERSION, "legacy_step": LEGACY_STEP, "head_steps": list(HEAD_STEPS),
        "head_refresh_interval": fair.FAIR_PROTOCOL.refresh_interval, "kl_cap": KL_CAP,
        "threads_per_worker": args.threads, "workers": args.jobs, "torch": str(torch.__version__),
    }
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != design:
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        cases, pending = {}, {}
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=get_context("spawn"), initializer=base.initialize,
            initargs=(args.data_dir, args.reference_run, args.threads),
        ) as executor:
            for seed in seeds:
                path = out / f"case_{seed}.json"
                if path.is_file():
                    cases[seed] = json.loads(path.read_text(encoding="utf-8"))
                else:
                    pending[executor.submit(run_mask, args.out, seed, args.quick)] = (seed, path)
            for future in as_completed(pending):
                seed, path = pending[future]
                cases[seed] = future.result()
                fair.save_json(path, cases[seed])
                print(f"Snapshot follow-up: mask {seed} completed ({len(cases)}/{len(seeds)})", flush=True)
        write_results(out, cases, args.quick)
