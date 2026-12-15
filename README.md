# When Does Variance Reduction Pay Off in Prediction-Powered Training?

Code and results for our CS 680 project report (Yixuan Gu, Yinuo Yang, University of Waterloo).

**[Read the project report (PDF)](paper/report.pdf)** · [Figures and plotted data](figures/README.md) · [Full results](results/summary.md)

Prediction-powered inference (PPI) combines teacher predictions for every image with a correction estimated on the labelled images. We study stochastic variance-reduced gradient (SVRG) on MNIST when labels for digits 0–4 are revealed at one twentieth the rate for digits 5–9.

> Under severe class-dependent label missingness, does adding SVRG to PPI improve test accuracy at a fixed gradient budget, and how do optimization tolerance and label availability affect its computational efficiency and reliability in reaching a target precision?

Within each mask, the logistic solvers optimize the same weighted PPI objective. The MLP experiment compares two subsampled teacher-based snapshot variants with an MLP PPI baseline. Accuracy comparisons match student gradient budgets, including the costs of snapshots and precomputing the labelled correction. The precision comparisons measure how much gradient work each solver needs to sustain a target.

## Main results

The four report figures are in [figures/](figures/README.md), along with the exact data used to plot them.

| Figure | Question | Result |
|---|---|---|
| [1. Accuracy](figures/r41_accuracy.pdf) | Does a snapshot improve test accuracy at matched cost? | On the MLP, both snapshot variants trailed PPI in mean accuracy (by 3.57 and 2.83 pp at 200 snapshot updates and by 0.05 and 0.55 pp at 500). For logistic PPI, SVRG's mean lead over decaying-step SGD ranged from 0.23 to 1.86 pp. Its difference from averaged SGD with a precomputed correction (ASGD+PC) ranged from −0.39 to +0.11 pp. |
| [2. Precision](figures/r42_precision.pdf) | At 5% visibility, how many passes does each solver need to sustain a target? | ASGD+PC had lower median cost at the looser targets (3 versus 7 passes at 0.30 SE and 7 versus 10 at 0.10 SE). SVRG sustained 0.03 SE on 20/20 masks, with a median of 15 passes. It also sustained an objective gap of at most 10⁻⁵ on 20/20 masks, compared with 0/20 for ASGD+PC. |
| [3. Label fraction](figures/r43_label_fraction.pdf) | How do the cost and reliability of reaching a target vary with label visibility? | At 0.10 SE, ASGD+PC had lower median cost at 1% and 5%, while SVRG had lower median cost at 10% and 20%. At 0.03 SE, SVRG sustained the target on 20/20 masks at each fraction within 15 passes. ASGD+PC sustained it on 16, 2, 4, and 0 masks, respectively, and had lower median cost at 1% (5 versus 10 passes). |
| [4. Recall](figures/r44_recall.pdf) | Does the extra precision improve predictions? | Precision-tuned SVRG and ASGD+PC had similar mean accuracy and recall at 20 passes despite their different functional errors. Adam had higher overall accuracy than SVRG at 1%, 5%, and 10% visibility, while SVRG had higher mean recall on digits 0–4 at every tested fraction. At 1%, SVRG minus Adam was −5.50 pp for accuracy and +8.67 pp for recall. |

Accuracy and recall differences are in percentage points (pp), with paired 95% t intervals over 20 masks and no multiplicity correction. SE denotes an estimated standard error used to scale functional error. The [full results](results/summary.md) include secondary settings and ablations.

## Setting

- **Data and labels.** The pool is all 60,000 MNIST training images. Results are reported on the official test set. About 5% of labels are visible in the main experiments, with 1%, 5%, 10%, and 20% visibility in the label-fraction study. Visible labels are split 80/20 into training and validation labels. MLP development runs include missing-completely-at-random (MCAR) and severe missing-not-at-random (MNAR) masks.
- **Teacher.** A five-fold cross-fitted CNN is trained only on visible training labels. Each pool image is predicted by the fold model that held it out.
- **Weights.** BBSE estimates class proportions from the teacher's predictions. The weights enter the logistic PPI objective and MNAR validation scoring. The MLP training loss is unweighted.
- **Logistic PPI.** Unit-norm pixels plus bias, ridge coefficient μ = 0.001, batch size 8. One effective pass counts one gradient evaluation per term of the finite sum. SVRG pays two gradients per sampled term plus a full pass per snapshot. The primary accounting charges PC one pass up front for precomputation. The report focuses on `lam = 1`, and `lam = 0.5` is a secondary setting in the saved results.
- **MLP.** The 784–1000–500–100–10 network is trained with Adam. The standard and light variants estimate auxiliary snapshot gradients using 1,500 and 1,050 pool images, respectively. Each is compared with the PPI baseline at the same gradient budget.
- **Tuning.** Learning rates are selected on development masks 200–203. Figure 1 uses validation accuracy. Figures 2–4 use solvers tuned on functional error, with retuning at each label fraction.
- **Precision.** Functional error is the largest standardized discrepancy across ten centred pool-logit functionals relative to a numerical L-BFGS-B reference. A strong-convexity bound checks the accuracy of the reference objective value. A target counts as sustained if it holds at every subsequent recorded checkpoint through pass 50.

| Masks | Used for |
|---|---|
| 200–203 | Development and tuning |
| 100–119 | MLP accuracy (Figure 1a) |
| 140–159 | Logistic accuracy (Figure 1b) and exploratory Adam noise experiment (Section 4.4) |
| 160–179 | Precision at 5% visibility (Figure 2) |
| 180–199 | Label-fraction study (Figure 3) and accuracy–recall comparison (Figure 4) |
| 120–139 | Earlier logistic accuracy confirmation (tables only) |

All cohorts share the same MNIST images and use different label masks.

## Rebuild the figures and tables from saved results

```bash
python -m pip install -r requirements.txt
python run.py report
```

`report` checks the saved results and rebuilds the figures and `results/summary.md`.

| Command | Use |
|---|---|
| `python run.py tables` | Rebuild the summary table |
| `python run.py check` | Check saved results and generated outputs |
| `python -m pytest tests` | Run the label-fraction pipeline tests |

## Reproduce the experiments

Run `python run.py <stage> --jobs 6`. Cached runs are reused when their configuration fingerprint matches.

| Result | Stages, in order |
|---|---|
| Figure 1a (MLP) | `mlp_tune`, `mlp_study` |
| Figure 1b (logistic accuracy) | `convex_acc_tune`, `convex_acc_confirm`, `convex_acc_reference`, `convex_pc_tune`, `convex_pc_confirm` |
| Figure 2 (precision at 5%) | `precision_tune`, `precision_confirm` |
| Figures 3 and 4 (label fraction) | `label_fraction` (protocol in `results/label_fraction/protocol.json`) |
| Adam noise experiment (Section 4.4) | `adam_noise` |
| Secondary results and diagnostics | `convex_precision`, `convex_acc_edge`, `noise`, `delayed_tune`, `delayed_study`, `label_fraction_plot` |

The logistic studies read μ from `results/convex/settings.json`, and `precision_tune` uses the saved development runs from accuracy tuning. `python run.py all` runs the full pipeline.

## Code map

| Module (`ppi_mnar/`) | Contents |
|---|---|
| `core.py`, `mnist_data.py`, `models.py` | Splits, masks, cross-fitted teacher, models, losses, shared statistics |
| `mlp.py` | MLP PPI and snapshot variants, tuning, budget accounting |
| `convex.py` | Logistic PPI objective, shared solvers, reference solutions |
| `convex_accuracy.py`, `convex_baselines.py` | Accuracy tuning and the precomputed-correction baselines |
| `precision_budget.py` | Precision tuning and the 5% precision study |
| `label_fraction.py`, `label_fraction_plot.py` | Label-fraction study and diagnostic plots in `results/label_fraction/` |
| `convex_noise.py` | Adam noise experiment |
| `mlp_delayed.py`, `diagnostics.py` | Secondary MLP checks |
| `runs.py` | Unified result table (`results/all_runs.csv`) and paired comparisons |
| `paper_figures.py` | The four report figures |
| `tables.py`, `report_style.py` | Numerical summary and shared method names |
| `report_checks.py` | Checks of results and figure data |

Older exploratory MLP results are in [results/archive/](results/archive/retired_mlp_arms/README.md).
