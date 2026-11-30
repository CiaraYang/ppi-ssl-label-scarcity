"""Upper bound for question (b): could any snapshot / variance-reduction scheme help here?

PPI-only takes one step along
    g_sup(theta) + beta * (g_aux(pool batch; theta) - g_aux(labelled batch; theta)),
with a 256-image pool batch. PPI-SVRG replaces the pool term by an anchor over k = 1,500 images
evaluated at a snapshot that is up to 10 updates stale. Its only possible benefit is a less noisy
pool term. The oracle arm here removes most of that noise directly: the pool term is averaged
over ORACLE_POOL = 4,096 fresh images at the CURRENT parameters (16x less variance than 256, no
staleness). Everything else (labelled batch, beta, optimizer, schedule, masks, seeds, teachers)
matches ppi_only in teacher_quality.

The oracle is not compute-matched; it costs ~8.5x a PPI update. It is an upper bound: if a nearly
noise-free pool term does not improve accuracy at equal updates, a cheaper and staler snapshot
cannot either.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import torch

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import run_mnist_teacher_quality as tq
from ppi_svrg import snapshots
from ppi_svrg.mnar_core import simulate_labels

ORACLE_POOL = 4096


def run_mask(out, scenario, seed, teacher_names, steps):
    inputs = tq.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, inputs["teachers"]["external_30000"], reference["label_n"], scenario, seed,
                               inputs["visible"])
    protocol = snapshots.sweep_plan(steps)[0]["ppi_only"].protocol
    points = {f"step_{s}": s for s in steps}
    scores = []
    for name in teacher_names:
        if name == tq.CROSSFIT:
            path = out.parent / "teacher_followup" / "crossfit" / f"{scenario}_{seed}.pt"
            logits = torch.load(path, map_location="cpu", weights_only=True)
        else:
            logits = inputs["teachers"][name]
        data, ipw, validation, counts = fair.make_case(
            scenario, seed, images, logits, y, inputs["visible"], train_ids, train_map,
            reference["label_n"], "oracle", None, revealed_labels=revealed,
        )
        rows, _, _ = fair.fit("ipw_ppi", data, torch.ones_like(ipw), validation, test, protocol, reference, seed,
                              torch.device("cpu"), (), False, fixed_checkpoints=points, pool_batch_size=ORACLE_POOL)
        scores.extend({"scenario": scenario, "mask_seed": seed, "teacher": name, "method": "ppi_oracle_pool",
                       **row} for row in rows)
    return {"split": counts, "scores": scores}


def run(args):
    quick = getattr(args, "quick", False)
    steps = (200,) if quick else tq.STEPS
    seeds = tq.MASK_SEEDS[:1] if quick else tq.MASK_SEEDS[:args.teacher_masks]
    names = ("external_30000", "external_300", tq.CROSSFIT) if quick else (*tq.EXTERNAL, tq.CROSSFIT)
    teacher_dir = args.out / "teacher_quality"
    for scenario in tq.SCENARIOS:
        for seed in seeds:
            if not (args.out / "teacher_followup" / "crossfit" / f"{scenario}_{seed}.pt").is_file():
                raise FileNotFoundError("Run --study teacher_followup first; cross-fit logits are reused from it.")
    out = args.out / "svrg_oracle"
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-svrg-oracle-1", "quick": quick, "scenarios": list(tq.SCENARIOS),
              "mask_seeds": list(seeds), "teachers": list(names), "steps": list(steps), "oracle_pool": ORACLE_POOL,
              "protocol": asdict(fair.FAIR_PROTOCOL), "python": platform.python_version(),
              "torch": str(torch.__version__)}
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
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
                        pending[pool.submit(run_mask, out, scenario, seed, names, steps)] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"svrg_oracle {scenario} mask {seed} complete ({len(cases)}/{len(tq.SCENARIOS) * len(seeds)})",
                      flush=True)
        fair.write_csv(out / "scores.csv", [r for s in tq.SCENARIOS for m in seeds for r in cases[s, m]["scores"]])
    print(f"Saved SVRG oracle results under {out}", flush=True)
