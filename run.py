"""Entry point.

    python run.py tune        # MLP learning rates on development masks (validation labels only)
    python run.py mlp         # MLP study on 20 masks x {severe MNAR, MCAR}
    python run.py noise       # gradient-noise probes for the snapshot estimators
    python run.py convex      # convex PPI: mu, solver tuning, convergence, method comparison, coverage
    python run.py figures     # figures and tables from results/
    python run.py all

Per-mask results are cached under cache/ (not tracked); rerunning a stage reuses them.
"""

from __future__ import annotations

import argparse
import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")   # one BLAS thread per worker process; parallelism comes from --jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "mlp", "noise", "convex", "figures", "all"))
    parser.add_argument("--jobs", type=int, default=8, help="parallel worker processes")
    args = parser.parse_args()
    from ppi_mnar import convex, diagnostics, figures, mlp

    if args.stage in ("tune", "all"):
        mlp.tune(args.jobs)
    if args.stage in ("mlp", "all"):
        mlp.study(args.jobs)
    if args.stage in ("noise", "all"):
        diagnostics.run(args.jobs)
    if args.stage in ("convex", "all"):
        convex.run_all(max(1, min(args.jobs, 6)))     # each convex worker holds the 60,000 x 785 design matrix
    if args.stage in ("figures", "all"):
        figures.run()


if __name__ == "__main__":
    main()
