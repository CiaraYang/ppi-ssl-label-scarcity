"""Train the MNIST studies or rebuild the report from completed results."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "MNIST"
REFERENCE = ROOT / "reference" / "mnist_paper"


@dataclass(frozen=True)
class Study:
    directory: str
    run: Callable[[SimpleNamespace], None]
    settings: dict


def completed(directory, quick):
    from ppi_svrg.run_mnist_ppi_svrg import save_json

    save_json(directory / "completed.json", {"quick": quick})


def run_paper(args):
    from filelock import FileLock
    from ppi_svrg import run_mnist_ppi_svrg as paper

    out = args.out / "paper"
    out.mkdir(parents=True, exist_ok=True)
    options = paper.parse_args([
        "--data-dir", str(DATA), "--out", str(out), "--device", args.device,
        "--threads", str(args.threads), "--seeds", "0", *(["--smoke"] if args.quick else []),
    ])
    with FileLock(str(out / ".run.lock"), timeout=0):
        if not args.quick and not (out / "teacher_checkpoint.pt").is_file() and not (out / "run_config.json").is_file():
            shutil.copy2(REFERENCE / "teacher_checkpoint.pt", out / "teacher_checkpoint.pt")
        paper.run(options)
        completed(out, args.quick)


def appendix_studies():
    from ppi_svrg import (
        audit_mnar_sensitivity, run_mnist_fair_ipw, run_mnist_missingness, run_mnist_mnar_combination,
        run_mnist_mnar_sensitivity, run_mnist_ppi_budget, run_mnist_step_budget, run_mnist_svrg,
    )

    scenarios = run_mnist_step_budget.SCENARIOS
    seeds = list(range(5))

    def class_prior(args):
        run_mnist_mnar_sensitivity.run(args)
        audit_mnar_sensitivity.audit(args.out, args.data_dir, args.reference_run, args.threads)

    def old_weights(args):
        options = run_mnist_mnar_combination.parse_args([
            "--data-dir", str(args.data_dir), "--reference-run", str(args.reference_run),
            "--out", str(args.out), "--device", args.device, "--threads", str(args.threads),
            "--scenarios", "mnar_mild", "--weight-sources", "oracle", "oracle_shrunk", "reference", "reference_shrunk",
        ])
        run_mnist_mnar_combination.run(options)

    legacy = {"optimizers": ["adam"], "include_ppi_only": True, "include_soft_distill": True,
              "seeds": [0, 1, 2], "scenario": "mcar", "mask_seed": 2}
    return (
        Study("step_budget", run_mnist_step_budget.run,
              {"scenarios": scenarios, "mask_seeds": seeds, "updates": run_mnist_step_budget.UPDATE_LIMITS}),
        Study("fair_ipw", run_mnist_fair_ipw.run,
              {"scenarios": list(scenarios), "mask_seeds": seeds, "weight_source": "oracle", "soft_cap": None}),
        Study("soft_cap", run_mnist_fair_ipw.run,
              {"scenarios": ["mnar_mild", "mnar_severe"], "mask_seeds": seeds,
               "weight_source": "oracle", "soft_cap": 3.0}),
        Study("teacher_ablation", run_mnist_svrg.run, legacy),
        Study("mnar_supervised_single", run_mnist_svrg.run,
              {**legacy, "include_ppi_only": False, "include_soft_distill": False,
               "seeds": [0], "scenario": "mnar_mild"}),
        Study("mcar_budget", run_mnist_ppi_budget.run, {"seeds": seeds}),
        Study("weighted_missingness", run_mnist_missingness.run,
              {"scenarios": list(scenarios), "mask_seeds": seeds}),
        Study("mnar_sensitivity", class_prior, {"seeds": run_mnist_mnar_sensitivity.SEEDS}),
        Study("mnar_weights_single", old_weights, {}),
    )


def run_appendix(args):
    for study in appendix_studies():
        options = SimpleNamespace(**{**vars(args), **study.settings, "out": args.out / study.directory, "smoke": False})
        print(f"Running {study.directory}", flush=True)
        study.run(options)
        completed(options.out, False)


def protect_inputs(path):
    for folder in (ROOT / "archive", ROOT / "reference", ROOT / "data", ROOT / "ppi_svrg", ROOT / "results"):
        if path == folder or folder in path.parents:
            raise ValueError(f"Choose an output folder outside {folder}")


def run(args):
    args.data_dir, args.reference_run = DATA, REFERENCE
    args.out = (args.out or ROOT / ("runs_quick" if args.quick else "runs")).expanduser().resolve()
    protect_inputs(args.out)
    for name, value in (("OMP_WAIT_POLICY", "PASSIVE"), ("KMP_BLOCKTIME", "0"), ("GOMP_SPINCOUNT", "0")):
        os.environ.setdefault(name, value)
    from ppi_svrg import snapshots

    if args.check_only:
        snapshots.run(args)
        print("All runs use the checked dataset and reference. No models trained.")
        return
    if args.study in ("main", "all"):
        snapshots.run(args)
        for name in ("snapshot_confirm", "snapshot_sweep"):
            completed(args.out / name, args.quick)
    if args.study in ("appendix", "all"):
        run_appendix(args)
    if args.study in ("paper", "all"):
        run_paper(args)
    if args.study in ("crossfit", "all"):
        from ppi_svrg import run_mnist_crossfit

        run_mnist_crossfit.run(args)
        completed(args.out / "crossfit_study", args.quick)
    if args.study in ("crossfit_svrg", "all"):
        from ppi_svrg import run_mnist_crossfit_svrg

        run_mnist_crossfit_svrg.run(args)
        completed(args.out / "crossfit_svrg", args.quick)
    if args.study in ("crossfit_svrg_mcar", "all"):
        from ppi_svrg import run_mnist_crossfit_svrg

        run_mnist_crossfit_svrg.run(args, "mcar")
        completed(args.out / "crossfit_svrg_mcar", args.quick)
    for scenario in ("mnar_severe", "mcar"):
        if args.study in (f"crossfit_alpha_{scenario}", "all"):
            from ppi_svrg import run_mnist_crossfit_alpha

            run_mnist_crossfit_alpha.run(args, scenario)
            completed(args.out / f"crossfit_alpha_{scenario}", args.quick)
    if args.study in ("rectifier_diagnostic", "all"):
        from ppi_svrg import run_mnist_rectifier_diagnostic

        run_mnist_rectifier_diagnostic.run(args)
        completed(args.out / "rectifier_diagnostic", args.quick)
    if args.study in ("rectifier_schedule", "all"):
        from ppi_svrg import run_mnist_rectifier_schedule

        run_mnist_rectifier_schedule.run(args)
        completed(args.out / "rectifier_schedule", args.quick)
    if args.study in ("bounded_ppi", "all"):
        from ppi_svrg import run_mnist_bounded_ppi

        run_mnist_bounded_ppi.run(args)
        completed(args.out / "bounded_ppi", args.quick)
    if args.study in ("snapshot_followup", "all"):
        from ppi_svrg import run_mnist_snapshot_followup

        run_mnist_snapshot_followup.run(args)
        completed(args.out / "snapshot_followup", args.quick)
    if args.study in ("missing_split_dev", "missing_split"):
        from ppi_svrg import run_mnist_missing_split

        masks = "dev" if args.study == "missing_split_dev" else "study"
        run_mnist_missing_split.run(args, masks)
        completed(args.out / ("missing_split_dev" if masks == "dev" else "missing_split"), args.quick)
    if args.study in ("convex_ppi_coverage", "all"):
        from ppi_svrg import run_convex_ppi_coverage

        run_convex_ppi_coverage.run(args)
        completed(args.out / "convex_ppi_coverage_v2", args.quick)
    if args.study in ("convex_ppi_svrg", "all"):
        from ppi_svrg import run_convex_ppi_svrg

        run_convex_ppi_svrg.run(args)
        completed(args.out / ("convex_ppi_svrg" if args.ppi_lambda == 1 else f"convex_ppi_svrg_lam{args.ppi_lambda:g}"), args.quick)
    if args.study in ("snapshot_variance", "all"):
        from ppi_svrg import run_mnist_snapshot_variance

        run_mnist_snapshot_variance.run(args)
        completed(args.out / "snapshot_variance", args.quick)
    if args.study in ("labelled_svrg", "all"):
        from ppi_svrg import run_mnist_labelled_svrg

        run_mnist_labelled_svrg.run(args)
        completed(args.out / ("labelled_svrg_v2" if args.lr_mult == 1 else f"labelled_svrg_lr{args.lr_mult:g}"), args.quick)
    for scenario in ("mnar_severe", "mcar"):
        if args.study in (f"bounded_svrg_{scenario}", "bounded_svrg", "all"):
            from ppi_svrg import run_mnist_bounded_svrg

            run_mnist_bounded_svrg.run(args, scenario)
            completed(args.out / (f"bounded_svrg_{scenario}" if args.lr_mult == 1 else f"bounded_svrg_lr{args.lr_mult:g}_{scenario}"), args.quick)
    if args.study in ("teacher", "all"):
        from ppi_svrg import run_mnist_teacher_quality

        run_mnist_teacher_quality.run(args)
        completed(args.out / "teacher_quality", args.quick)
    if args.study in ("teacher_followup", "all"):
        from ppi_svrg import run_mnist_teacher_followup

        run_mnist_teacher_followup.run(args)
        completed(args.out / "teacher_followup", args.quick)
    if args.study in ("gradient", "all"):
        from ppi_svrg import run_mnist_gradient_diagnostic

        run_mnist_gradient_diagnostic.run(args)
        completed(args.out / "gradient_diagnostic", args.quick)
    if args.study in ("svrg_oracle", "all"):
        from ppi_svrg import run_mnist_svrg_oracle

        run_mnist_svrg_oracle.run(args)
        completed(args.out / "svrg_oracle", args.quick)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", metavar="{report,run}")
    report = actions.add_parser("report", help="Build the HTML index, figures and tables without training.")
    report.add_argument("--runs", type=Path, help="Use completed full reruns where available instead of archived results.")
    report.add_argument("--out", type=Path, help="Default: the bundled report directory.")
    train = actions.add_parser("run", help="Reproduce a study with the bundled MNIST and frozen teacher.")
    train.add_argument("--study", choices=("main", "appendix", "paper", "crossfit", "crossfit_svrg", "crossfit_svrg_mcar", "crossfit_alpha_mnar_severe", "crossfit_alpha_mcar", "rectifier_diagnostic", "rectifier_schedule", "bounded_ppi", "bounded_svrg", "bounded_svrg_mnar_severe", "bounded_svrg_mcar", "labelled_svrg", "snapshot_variance", "snapshot_followup", "convex_ppi_svrg", "convex_ppi_coverage", "missing_split_dev", "missing_split", "teacher", "teacher_followup", "gradient", "svrg_oracle", "all"), default="main")
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Main snapshot studies use CPU.")
    train.add_argument("--ppi-lambda", type=float, default=1.0,
                       help="PPI lambda for the convex_ppi_svrg study (0 < lambda <= 1).")
    train.add_argument("--lr-mult", type=float, default=1.0,
                       help="Adam learning-rate multiplier for the bounded_svrg and labelled_svrg studies.")
    train.add_argument("--jobs", type=int, default=2, help="Parallel masks for the snapshot and sensitivity studies.")
    train.add_argument("--threads", type=int, default=1, help="PyTorch threads per worker.")
    train.add_argument("--out", type=Path, help="Default: runs/ (runs_quick/ for a smoke run).")
    train.add_argument("--teacher-masks", type=int, default=20,
                       help="Evaluation masks per scenario for the crossfit and teacher studies (1-20).")
    mode = train.add_mutually_exclusive_group()
    mode.add_argument("--check", dest="check_only", action="store_true", help="Check the data, split and budget only.")
    mode.add_argument("--quick", action="store_true", help="Smoke run for the main or paper study.")
    args = parser.parse_args()

    try:
        if args.action == "run":
            if min(args.jobs, args.threads) < 1:
                parser.error("--jobs and --threads must be positive.")
            if args.quick and args.study in ("appendix", "all"):
                parser.error("--quick is available for the main, paper and teacher studies.")
            if not 1 <= args.teacher_masks <= 20:
                parser.error("--teacher-masks must be between 1 and 20.")
            if args.device == "cuda" and args.study in ("main", "crossfit", "crossfit_svrg", "crossfit_svrg_mcar", "crossfit_alpha_mnar_severe", "crossfit_alpha_mcar", "rectifier_diagnostic", "rectifier_schedule", "bounded_ppi", "bounded_svrg", "bounded_svrg_mnar_severe", "bounded_svrg_mcar", "labelled_svrg", "snapshot_variance", "snapshot_followup", "convex_ppi_svrg", "convex_ppi_coverage", "missing_split_dev", "missing_split", "teacher", "teacher_followup", "gradient", "svrg_oracle", "all"):
                parser.error("The archived snapshot protocol uses --device cpu.")
            run(args)
        else:
            from ppi_svrg.reporting import build_report

            out = (getattr(args, "out", None) or ROOT / "report").expanduser().resolve()
            protect_inputs(out)
            runs = getattr(args, "runs", None)
            build_report(ROOT / "archive", out, runs.expanduser().resolve() if runs else None)
    except ModuleNotFoundError as error:
        parser.error(f"Missing dependency {error.name!r}. Install with python -m pip install -r requirements.txt")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
