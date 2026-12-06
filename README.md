# PPI with SVRG snapshots under label missingness (MNIST)

CS 680 research question: **under severe MNAR, does adding an SVRG snapshot to PPI give higher test accuracy at the same number of updates or the same per-image gradient budget?**

Three lines of evidence:

1. **MLP (main):** bounded PPI, soft distillation, and the standard and light snapshots, each with its own tuned learning rate.
2. **Logistic PPI accuracy (main):** five solvers of the same convex PPI objective, tuned for validation accuracy and confirmed on fresh masks.
3. **Mechanism and supplement:** why the original PPI needs a cap, whether a more precise optimum predicts better, learning-rate selection, and a delayed-start snapshot on the MLP.

## Data and evaluation

- Pool: all 60,000 MNIST training images. About 3,000 revealed labels, split 80/20 into training (about 2,400) and validation (about 600). Only revealed labels train or select anything; hidden labels are used only by the mask simulator and for evaluation.
- MCAR: uniform label sampling. Severe MNAR: digits 0–4 are labelled at 1/20 the rate of digits 5–9, leaving about 115 training labels in digits 0–4 combined.
- Teacher: 5-fold cross-fitted CNN trained only on revealed training labels; every pool image gets one out-of-fold prediction. Validation labels never train the teacher.
- BBSE estimates class proportions from out-of-fold predictions; the estimated weights are used for MNAR validation scoring and for the convex PPI objective. No oracle priors.
- Three disjoint mask sets:

  | Masks | Used for |
  |---|---|
  | Development 200–203 | All tuning (validation labels only) |
  | Study 100–119 | MLP study, convex precision study, delayed-snapshot study |
  | Confirmation 120–139 | Logistic accuracy study only; never used for any choice |

- **Equal updates** compares the same number of optimiser steps. **Equal gradient budget** counts per-image gradients, including snapshot refreshes. On the MLP, the bounded-PPI control is evaluated at `floor(snapshot gradients / 512)` updates. On the convex problem, one effective pass is M = n + N per-image gradients; SVRG pays 2 gradients per sampled item plus one full gradient (M) per snapshot. Neither comparison measures wall-clock time.
- All intervals are paired 95% t intervals over the 20 masks of the relevant set, computed per comparison with no multiplicity correction.

## Methods

MLP: 784-1000-500-100-10, Adam, batches of 256 labelled and 256 pool images, temperature 1.5. PPI gradient `g_sup + beta * (KD_pool - KD_labelled)` with `beta = 0.42 * ramp * (1 - n/N)`.

| MLP arm | Role |
|---|---|
| Soft distillation | Prediction baseline |
| Original (unbounded) PPI | Shows the instability that motivates the cap |
| Bounded PPI | Stable baseline; labelled KL capped at 1 nat. The cap changes the objective, so unbiased PPI guarantees no longer apply |
| Snapshot, standard / light | Teacher correction evaluated at a stale snapshot (anchor 1,500 / 1,050 pool images, refresh every 11 updates) |
| Pool-side / labelled-side SVRG | Other control-variate placements (tables only) |

Learning rates are multiples of 3e-4 from {1, 2, 4, 8, 16, 32, 64}, chosen per arm on development masks: bounded PPI and soft distillation 16×, original PPI 1×, snapshots 2×, other control variates 8×.

Logistic PPI: multinomial logistic regression on unit-norm pixels, L2 penalty 1e-3 (validation-selected), batch 8, lambda 0.5 and 1, BBSE class weights under MNAR. Solvers: SGD with constant step, SGD with 1/t decay, Adam, Polyak-averaged SGD and SVRG; the exact solution comes from L-BFGS. There are two separate tuning rules:

- **Accuracy study** (`ppi_mnar/convex_accuracy.py`): a five-value learning-rate grid per solver, scored by mean validation accuracy at 5, 10 and 20 passes. The chosen rates are then run on the confirmation masks.
- **Precision study** (`ppi_mnar/convex.py`): rates chosen by distance to the exact solution, on the study masks.

## Results

SVRG optimises the training objective more precisely. Whether that improves test accuracy depends on whether the objective agrees with prediction; it does in some settings and not in others.

1. **MLP: no reliable accuracy gain from the snapshot** (snapshot vs bounded PPI tests the snapshot design itself).
   - Severe MNAR, at the budget the standard snapshot spends in 200 / 350 / 500 updates: −3.57, −1.13 and −0.05 [−0.66, +0.56] pp.
   - The light snapshot is −0.55 [−1.08, −0.02] at its 500-update budget.
   - Recall on digits 0–4 for the standard snapshot at 500 is +1.26 [−0.04, +2.57], higher on 17/20 masks: suggestive, not significant.
   - Under MCAR both snapshots lose at every horizon (−1.5 to −2.3 pp). Soft distillation and bounded PPI track each other in both scenarios.
   - Starting the snapshot only after 100 shared bounded-PPI updates does not change this (standard branch at 500: −0.88 [−1.57, −0.19]).
2. **Logistic PPI, lambda 0.5: with at least about 20 passes, SVRG has the highest accuracy at equal gradients** (20 confirmation masks).
   - At 20 passes: +0.71 [+0.39, +1.02] over Adam, +0.49 [+0.14, +0.84] over averaged SGD, +0.92 [+0.57, +1.27] over SGD decay. At 50 passes: +1.34, +0.56, +0.38, every interval above 0.
   - At 5 passes SVRG is the worst solver (−2.5 pp vs Adam); its first full-gradient snapshot alone uses one pass. At 10 passes it ties.
   - The comparisons mean different things. Against averaged SGD and SGD decay it is closest to a test of variance reduction, though learning rates and update rules still differ. Against Adam the update rule changes too, so the gap cannot be attributed to the snapshot alone.
   - On development masks, every solver's validation accuracy is higher at lambda 0.5 than at lambda 1.
3. **Logistic PPI, lambda 1: SVRG optimises more precisely, but Adam has higher accuracy.**
   - Adam beats SVRG at every budget: by 1.5–2.6 pp from 5 to 50 passes, and by more at smaller budgets.
   - Figure 3 shows what is observed (an association, not a causal test). SVRG, averaged SGD and SGD decay lie close to one path on which accuracy rises as objective suboptimality falls, at both lambda values, ending at the exact solution (83.80% at lambda 1). Adam follows a different path: at lambda 1 it reaches about 85.5% while its suboptimality is still around 0.1, where the SGD-type solvers are at about 78–82%. Its advantage is tied to its own trajectory, not to stopping early in general.
   - SVRG still beats averaged SGD and both SGD variants from 10 passes on.
4. **Reference: exact soft distillation is more accurate than exact PPI here.** On the confirmation masks it reaches 86.58% vs 85.31% (PPI, lambda 0.5) and 83.80% (lambda 1). It is the fully optimised solution of a different objective, with the same masks, teacher, preprocessing and L2 strength, BBSE-weighted labelled CE plus pool KL with weight 1. It is neither an equal-budget baseline nor an accuracy ceiling. PPI raises recall on digits 0–4 (about 87% vs 84.1%).
5. **Original PPI is unstable; the cap fixes it.** The original rectifier is unbounded below for each labelled image. It is tuned to a 16× smaller learning rate than bounded PPI, ends lower and inflates labelled logits. Bounded PPI tracks soft distillation. The cap changes the objective.
6. **Convex precision (precision-tuned solvers, study masks; tables).** SVRG gets within 0.1 SE of the exact solution on 20/20 masks in a median of 8–22 effective passes; SGD, SGD decay and Adam on 0/20 within 50 passes; averaged SGD within 0.3 SE on 13–14/20 MCAR masks and 0.1 SE on none.
7. **Coverage is not guaranteed under MNAR.** Even the exact estimator covers about 87% under MNAR (96% under MCAR), because the standard errors treat the estimated BBSE weights as known. Converged SVRG matches the exact estimator's coverage, not the nominal 95%.

**What these results do not show:** that PPI beats soft distillation (bounded PPI ties it on the MLP, and exact logistic PPI is below it on accuracy); that SVRG helps every model (the MLP shows no gain); or that the logistic gain holds at lambda 1 or at small budgets.

## Figures

Main:

- [Figure 1](figures/fig1_equal_budget.pdf): equal-gradient-budget forest plot in two groups. MLP (study masks): standard / light snapshot minus bounded PPI, severe MNAR and MCAR, at the budget the snapshot spends in 500 updates. Logistic (confirmation masks, severe MNAR): SVRG minus Adam and minus averaged SGD (fixed opponents, not a best-of picked on test), lambda 0.5 / 1, 20 / 50 passes.
- [Figure 2](figures/fig2_budget_curves.pdf): accuracy against gradient budget. MLP severe MNAR, MLP MCAR (soft distillation, bounded PPI, both snapshots), and logistic severe MNAR at lambda 0.5 (four solvers, the exact PPI solution, and the exact soft-distillation reference). Constant-step SGD is far below the other solvers and appears only in the [tables](results/summary.md).
- [Figure 3](figures/fig3_precision_vs_acc.pdf): logistic objective suboptimality against test accuracy along each solver's trajectory, lambda 0.5 and 1.

Supplementary:

- [S1](figures/supplement/s1_ppi_stability.pdf): stability of original PPI vs bounded PPI vs soft distillation.
- [S2](figures/supplement/s2_learning_rates.pdf): validation accuracy over every learning-rate grid, chosen values marked. Under severe MNAR the logistic grid's lowest value was chosen for SVRG (0.03) and SGD decay (0.1); a post-hoc check on development masks only (0.003, 0.01 for SVRG; 0.01, 0.03 for SGD decay) scored lower in every case (SGD decay at lambda 1: 78.40 vs 78.42), so no learning rate was reselected and the confirmation run stands. Under MCAR averaged SGD chose the top of its grid (0.3); MCAR is not part of the confirmation study.
- [S3](figures/supplement/s3_delayed_snapshot.pdf): delayed snapshot at equal gradients.

Gradient noise, coverage, convex precision, the other control variates and per-budget tables are in [results/summary.md](results/summary.md). Every figure and table is generated from [results/all_runs.csv](results/all_runs.csv), one row per evaluated run. Its `experiment_id`, `tuning_objective`, `split_role` and `objective_variant` columns keep the accuracy study, the precision study, the reference and the MLP variants apart. Retired exploratory MLP arms (class-weight^0.5, stratified batches, Brier, alpha-SVRG) keep their result rows in [results/archive/retired_mlp_arms/](results/archive/retired_mlp_arms/README.md).

## Limitations

- Intervals describe variation across masks on one fixed dataset and are not corrected for multiple comparisons.
- The logistic accuracy gain is conditional on lambda 0.5 and a budget of at least about 20 passes; it is a gain among solvers of the same PPI objective, not over other estimators.
- Lower gradient variance does not by itself raise test accuracy (MLP snapshots cut gradient tr Cov by 30–40% under MNAR without an accuracy gain).
- The precision target covers ten mean-centred pool-logit functionals, not the whole parameter vector; Figure 3 uses the full objective suboptimality instead.
- Confirmation masks 120–139 have now been inspected. Any learning rate reselected after this point would make them no longer unseen.

## Run

```bash
pip install -r requirements.txt
python run.py all --jobs 8
```

Stages: `mlp_tune`, `mlp_study`, `convex_acc_tune`, `convex_acc_confirm`, `convex_acc_reference` (main), `convex_acc_edge`, `convex_precision`, `noise`, `delayed_tune`, `delayed_study` (supplementary), and `figures`, which rebuilds every figure and `results/summary.md` from the saved CSVs without training. Per-mask caches in `cache/` (not tracked) are reused only when their settings fingerprint matches.

Code in `ppi_mnar/`:

| Module | Contents |
|---|---|
| `mnist_data.py`, `models.py`, `core.py` | Data, missing-label split, teacher, losses, statistics |
| `mlp.py` | MLP arms, tuning and study |
| `mlp_delayed.py` | Delayed snapshot |
| `diagnostics.py` | Gradient-noise probes |
| `convex.py` | Logistic PPI objective, solvers and precision study |
| `convex_accuracy.py` | Logistic accuracy study, soft-distillation reference, grid-edge check |
| `runs.py` | Unified run table and the shared paired comparison |
| `figures.py`, `tables.py` | Figures and tables |
