"""Entry point. Each stage reuses the per-mask caches in cache/ (not tracked); a cache is reused only if its
settings fingerprint matches.

Main experiments
    python run.py mlp_tune            # MLP learning rate per arm, development masks 200-203 (validation labels only)
    python run.py mlp_study           # MLP: bounded PPI, soft distillation, original PPI, snapshots; study masks 100-119
    python run.py convex_acc_tune     # logistic PPI: solver learning rates tuned for validation ACCURACY (dev masks)
    python run.py convex_acc_confirm  # logistic PPI: those learning rates on confirmation masks 120-139
    python run.py convex_acc_reference  # exact soft-distillation reference on the confirmation masks
Supplementary experiments
    python run.py convex_acc_edge     # dev masks: learning rates below the lower grid edge (check only, no reselection)
    python run.py convex_precision    # logistic PPI: mu, solvers tuned for PRECISION, convergence, exact methods, coverage
    python run.py noise               # MLP gradient-noise probes for the snapshot estimators
    python run.py delayed_tune        # MLP delayed snapshot start: lr_after per branch (dev masks)
    python run.py delayed_study       # MLP delayed snapshot start: study masks
Outputs
    python run.py figures             # figures/ and results/summary.md from the saved CSVs (no training)
    python run.py all                 # everything above, in order
"""

from __future__ import annotations

import argparse
import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")   # one BLAS thread per worker process; parallelism comes from --jobs


STAGES = ("mlp_tune", "mlp_study", "convex_acc_tune", "convex_acc_confirm", "convex_acc_reference", "convex_acc_edge", "convex_precision", "noise",
          "delayed_tune", "delayed_study", "figures", "all")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--jobs", type=int, default=8, help="parallel worker processes")
    args = parser.parse_args()
    from ppi_mnar import convex, convex_accuracy, diagnostics, figures, mlp, mlp_delayed

    convex_jobs = max(1, min(args.jobs, 6))     # each convex worker holds the 60,000 x 785 design matrix
    steps = {"mlp_tune": lambda: mlp.tune(args.jobs),
             "mlp_study": lambda: mlp.study(args.jobs),
             "convex_precision": lambda: convex.run_all(convex_jobs),     # mu from here is reused by the accuracy study
             "convex_acc_tune": lambda: convex_accuracy.convex_tune(convex_jobs),
             "convex_acc_confirm": lambda: convex_accuracy.convex_confirm(convex_jobs),
             "convex_acc_reference": lambda: convex_accuracy.reference(convex_jobs),
             "convex_acc_edge": lambda: convex_accuracy.edge_check(convex_jobs),
             "noise": lambda: diagnostics.run(args.jobs),
             "delayed_tune": lambda: mlp_delayed.delayed_tune(args.jobs),
             "delayed_study": lambda: mlp_delayed.delayed_study(args.jobs),
             "figures": figures.run}
    order = ("mlp_tune", "mlp_study", "convex_precision", "convex_acc_tune", "convex_acc_confirm", "convex_acc_reference",
             "convex_acc_edge", "noise",
             "delayed_tune", "delayed_study", "figures")
    for stage in (order if args.stage == "all" else (args.stage,)):
        steps[stage]()


if __name__ == "__main__":
    main()
