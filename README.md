# When does variance reduction pay off for prediction-powered inference?

Code and results for our CS 680 project report (Yixuan Gu, Yinuo Yang, University of Waterloo).

Prediction-powered inference (PPI) trains on teacher predictions for every image and corrects them with a term estimated on the labelled images. We ask whether adding SVRG to PPI helps on MNIST when digits 0–4 are labelled at one twentieth the rate of digits 5–9:

> Under severe class-dependent label missingness, does adding SVRG to PPI improve test accuracy at a fixed gradient budget, and for which optimization tolerances and levels of label availability does SVRG reach the target with fewer gradient evaluations than the baselines?

All solvers optimise the same weighted logistic PPI objective, and every comparison is made at a matched number of gradient evaluations, including the cost of SVRG snapshots and of precomputing the labelled correction.

## Main results

The four report figures are in [figures/](figures/README.md), each with the exact numbers it plots.

| Figure | Question | Result |
|---|---|---|
| [1. Accuracy](figures/r41_accuracy.pdf) | Does a snapshot improve test accuracy at matched cost? | On the MLP, both snapshot variants trailed PPI (by 3.57 and 2.83 pp after 200 snapshot updates, by 0.05 and 0.55 pp after 500). For logistic PPI, SVRG's mean lead over SGD with a decaying step was 0.23 to 1.86 pp, but its lead over averaged SGD with a precomputed correction (ASGD+PC) was between −0.39 and +0.11 pp. |
| [2. Precision](figures/r42_precision.pdf) | At 5% labels, how many passes does each solver need to reach a target error? | ASGD+PC was cheaper at loose targets (median 3 versus 7 passes at 0.3 SE, 7 versus 10 at 0.1 SE), but its median error levelled off near 0.05 to 0.07 estimated SE. SVRG kept improving and sustained 0.03 SE on 20/20 masks, with a median of 15 passes. |
| [3. Label fraction](figures/r43_label_fraction.pdf) | How does the cost of precision change with the label fraction? | At 0.1 SE, ASGD+PC was cheaper at 1% and 5% labels and SVRG at 10% and 20%. SVRG was the only solver that sustained 0.03 SE on 20/20 masks at every label fraction (1%, 5%, 10%, 20%). ASGD+PC managed this on 16, 2, 4 and 0 masks. |
| [4. Recall](figures/r44_recall.pdf) | Does the extra precision give better predictions? | Not in accuracy. Adam ended far from the PPI solution yet had higher test accuracy than SVRG at 1% to 10% labels (5.50 pp at 1%), while SVRG had higher mean recall on the under-labelled digits 0–4 at every fraction (8.67 pp at 1%, 1.06 pp at 20%). |

Differences are paired over 20 label masks, with 95% t intervals and no multiplicity correction. The full tables, including secondary settings and ablations that are not in the report, are in [results/summary.md](results/summary.md).

## Setting

- **Data and labels.** The pool is all 60,000 MNIST training images and results are reported on the official test set. About 5% of the labels are visible in the main experiments (1% to 20% in the label-fraction study), split 80/20 into training and validation labels. Under severe MNAR, digits 0–4 are labelled at 1/20 the rate of digits 5–9. MCAR runs are kept as a control for the MLP.
- **Teacher.** A five-fold cross-fitted CNN trained on the visible training labels only. Every pool image is predicted by the fold model that did not see it.
- **Weights.** BBSE estimates the class prior from the teacher's out-of-fold predictions; the resulting class weights enter the logistic PPI objective and MNAR validation scoring.
- **Logistic PPI.** Unit-norm pixels plus bias, ridge μ = 0.001, batch size 8. One effective pass is one gradient evaluation per item of the finite sum. SVRG pays two gradients per sampled item plus a full pass for each snapshot. The precomputed correction (PC) is charged one pass up front. In the code the correction weight is `lam`; the report uses `lam = 1`, and the `lam = 0.5` rows in the tables are a secondary setting.
- **MLP.** 784–1000–500–100–10 trained with Adam; standard and light snapshots evaluate auxiliary gradients at stale parameters and their extra gradients are counted. The control is evaluated at the same gradient budget.
- **Tuning.** Learning rates are chosen on development masks 200–203 only: by validation accuracy for Figure 1, and by functional error (Methods of the report) for Figures 2 and 3. Every method is tuned by the same rule.
- **Precision.** Functional error is the largest error over ten centred pool-logit functionals, in units of their estimated standard errors, relative to an L-BFGS reference solution whose accuracy is certified by the strong-convexity bound. A target counts as reached only if the error stays below it through pass 50.

| Masks | Used for |
|---|---|
| 200–203 | Development (all tuning) |
| 100–119 | MLP accuracy (Figure 1a) |
| 140–159 | Logistic accuracy and the Adam noise experiment (Figure 1b) |
| 160–179 | Precision at 5% labels (Figure 2a) |
| 180–199 | Label-fraction study at 1/5/10/20% (Figures 2b, 2c and 3) |
| 120–139 | Earlier logistic accuracy confirmation (tables only) |

All cohorts share the same MNIST images, so they are different label masks, not independent datasets.

## Rebuild the figures and tables (no training)

```bash
pip install -r requirements.txt
python run.py report
```

`report` checks the saved results, redraws the four figures into `figures/`, rebuilds `results/summary.md`, and then confirms that each figure's plotted data matches what `results/` gives. It takes a few seconds. Other read-only stages:

| Command | Does |
|---|---|
| `python run.py paper_figures` | Redraw the four report figures only |
| `python run.py tables` | Rebuild `results/summary.md` only |
| `python run.py check` | Run the checks without writing anything |
| `python -m pytest tests` | Unit tests for the label-fraction pipeline |

## Reproduce the experiments

`python run.py <stage> --jobs 6`. Cached runs are reused only when their configuration fingerprint matches.

| Result | Stages, in order |
|---|---|
| Figure 1a (MLP) | `mlp_tune`, `mlp_study` |
| Figure 1b (logistic accuracy) | `convex_acc_tune`, `convex_acc_confirm`, `convex_acc_reference`, `convex_pc_tune`, `convex_pc_confirm` |
| Figure 2a (precision at 5%) | `precision_tune`, `precision_confirm` |
| Figures 2b, 2c and 3 (label fraction) | `label_fraction` (protocol frozen in `results/label_fraction/protocol.json`) |
| Adam noise experiment (Section 4.3 text) | `adam_noise` |
| Secondary results (tables and diagnostic plots) | `convex_precision`, `convex_acc_edge`, `noise`, `delayed_tune`, `delayed_study`, `label_fraction_plot` |

The logistic studies read μ from `results/convex/settings.json`, and `precision_tune` reads the saved development runs of the accuracy tuning. `python run.py all` runs every stage in dependency order and takes a long time; it is not needed to rebuild the report.

## Code map

| Module (`ppi_mnar/`) | Contents |
|---|---|
| `core.py`, `mnist_data.py`, `models.py` | Splits, masks, cross-fitted teacher, models, losses, shared statistics |
| `mlp.py` | MLP PPI and snapshot variants, tuning, budget accounting |
| `convex.py` | Logistic PPI objective, shared solvers, reference solutions |
| `convex_accuracy.py`, `convex_baselines.py` | Accuracy tuning and the precomputed-correction baselines |
| `precision_budget.py` | Precision tuning and the 5% precision study |
| `label_fraction.py`, `label_fraction_plot.py` | Label-fraction study and its diagnostic plots in `results/label_fraction/` |
| `convex_noise.py` | Adam noise experiment |
| `mlp_delayed.py`, `diagnostics.py` | Secondary MLP checks (tables only) |
| `runs.py` | Unified result table (`results/all_runs.csv`) and paired comparisons |
| `paper_figures.py` | The four report figures |
| `tables.py`, `report_style.py` | Numerical summary and shared method names |
| `report_checks.py` | Read-only checks of results and figure data |

Older exploratory MLP results are under [results/archive](results/archive/retired_mlp_arms/README.md). 
