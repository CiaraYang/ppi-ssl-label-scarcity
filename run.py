"""MNIST PPI report and experiment entry point.

Default (no training):
    python run.py report          # check results, rebuild the report figures and tables, verify outputs
    python run.py paper_figures   # rebuild the four report figures only (figures/)
    python run.py tables          # rebuild the numerical summary only (results/summary.md)
    python run.py check           # read-only checks of results and generated figures

Experiment stages are explicit. See README.md for data dependencies and tuning rules.
'all' reproduces every study and can take substantial time.
"""
from __future__ import annotations

import argparse
import importlib
import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")

# Module, callable, worker cap. Import only the selected stage.
EXPERIMENTS = {
    "mlp_tune": ("mlp", "tune", None), "mlp_study": ("mlp", "study", None),
    "convex_precision": ("convex", "run_all", 6),
    "convex_acc_tune": ("convex_accuracy", "convex_tune", 6),
    "convex_acc_confirm": ("convex_accuracy", "convex_confirm", 6),
    "convex_acc_reference": ("convex_accuracy", "reference", 6),
    "convex_acc_edge": ("convex_accuracy", "edge_check", 6),
    "convex_pc_tune": ("convex_baselines", "pc_tune", 6),
    "convex_pc_confirm": ("convex_baselines", "pc_confirm", 6),
    "adam_noise": ("convex_noise", "noise_study", 6),
    "precision_tune": ("precision_budget", "tune", 6),
    "precision_confirm": ("precision_budget", "confirm", 6),
    "label_fraction": ("label_fraction", "run", 4),
    "label_fraction_plot": ("label_fraction_plot", "run", None),
    "cost_accounting": ("cost_accounting", "run", 6),
    "noise": ("diagnostics", "run", None),
    "delayed_tune": ("mlp_delayed", "delayed_tune", None),
    "delayed_study": ("mlp_delayed", "delayed_study", None),
}


def report():
    from ppi_mnar import paper_figures, report_checks, runs, tables
    report_checks.check_results()
    runs.build()  # refresh results/all_runs.csv
    paper_figures.run()
    tables.run()
    report_checks.check_artifacts()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", nargs="?", default="report", choices=("report", "paper_figures", "tables", "check", *EXPERIMENTS, "all"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.stage == "report":
        report()
    elif args.stage == "paper_figures":
        importlib.import_module("ppi_mnar.paper_figures").run()
    elif args.stage == "check":
        importlib.import_module("ppi_mnar.report_checks").run()
    elif args.stage == "tables":
        importlib.import_module("ppi_mnar.tables").run()
    else:
        for stage in (EXPERIMENTS if args.stage == "all" else (args.stage,)):
            module, function, cap = EXPERIMENTS[stage]
            getattr(importlib.import_module(f"ppi_mnar.{module}"), function)(min(args.jobs, cap) if cap else args.jobs)
        if args.stage == "all":
            report()


if __name__ == "__main__":
    main()
