# Precision-budget study: protocol (fixed before any run on masks 160–179)

Question: with every solver tuned for optimisation precision by one rule, how many effective passes does each need to
reach fixed precision thresholds? At loose thresholds, is precomputed SGD cheaper? At strict thresholds, does SVRG
become worth its extra cost? Accuracy and digit 0–4 recall of these precision-tuned configurations are reported
alongside. They do not replace the accuracy-tuned comparisons (`convex_accuracy`, `convex_pc`), which answer a
different question.

Code: `ppi_mnar/precision_budget.py`. Outputs: `results/precision_budget/`.

## Fixed setting

- Logistic PPI objective, severe MNAR, lambda 0.5 and 1, mu 0.001, batch 8: the same as `convex_pc`.
- Development masks 200–203 for every choice. Evaluation on new masks 160–179, which no earlier study has used.
- Evaluation checkpoints at 1, 2, 3, 5, 7, 10, 15, 20, 30, 50 effective passes. Snapshot cost and the one-pass
  precomputation charge are included.

## Methods (10)

SVRG; SGD decay, averaged SGD, Adam; and the `_pc` and `_pcall` versions of each of those three. There is no SVRG
`_pc`: SVRG's gradient difference already cancels the parameter-free terms.

## Learning-rate rule (one rate per method and lambda)

- Score = mean, over development masks 200–203 and checkpoints {5, 10, 20} passes, of
  log10(max(max_err_over_se, 1e-6)). Lowest score wins.
- A rate that diverges on any development mask at any checkpoint is ineligible.
- Ties (score difference < 1e-9): the smaller rate.
- Starting grids: the grids already searched on the development masks (`ACC_LR_GRID` for SVRG and the base solvers,
  `PC_LR_GRID` for the `_pc` / `_pcall` variants). Their development runs are read from the cache.
- If the chosen rate is at either end of its grid, add the next value beyond that end (steps alternate ×3 / ×3.33,
  i.e. 1, 3, 10, …), run it on the development masks only, and rescore. Repeat at most three times per end. If the
  choice is still at an end, it is used and flagged.
- The rates are chosen for convergence over the first 20 passes. The 50-pass results check how these fixed
  configurations continue; they are not the best configuration for a 50-pass high-precision task.

## Reference solution

- L-BFGS-B as before (gtol 1e-10, ftol 1e-16). Per mask and lambda, record success, the termination message,
  iterations, ‖∇f(θ_ref)‖, and the strong-convexity bound f(θ_ref) − f* ≤ ‖∇f(θ_ref)‖² / (2 mu).
- Required: bound ≤ 1e-7 (two orders below the smallest gap threshold). A mask that fails is reported and excluded
  from the objective-gap analysis only. On development mask 200 the bound is about 2e-15 at both lambdas.
- The objective gap f(θ) − f(θ_ref) is stored signed (not clipped at zero).

## Precision thresholds (fixed)

- Primary: max over the 10 mean-centred pool-logit functionals of |error| / estimated PPI SE ≤ 0.3, 0.1, 0.03.
  This is the quantity the PPI confidence intervals target. Under severe MNAR the SE treats the BBSE weights as known,
  so it is a scale, not a calibrated error.
- Secondary: objective gap ≤ 1e-3, 1e-4, 1e-5.

## Reported per method, lambda and threshold

- First checkpoint meeting the threshold, and the first checkpoint from which every later recorded checkpoint meets it.
  Checkpoints are discrete, so behaviour between them is not observed.
- Masks that never meet it within 50 passes are right-censored. Medians include them (shown as ">50" when the median
  is censored), and the fraction of masks reaching the threshold is reported. Censored masks are never dropped.
- Test accuracy and digit 0–4 recall at every checkpoint. Paired differences SVRG minus each method at 10, 20 and 50
  passes, with paired 95% t intervals (per comparison, no multiplicity correction).

## What is not claimed

- Time per pass is not measured. Passes count gradients, not wall-clock.
- The thresholds and masks are fixed here, so they cannot be re-picked after the results come in. Any further analysis
  of masks 160–179 is labelled exploratory.
