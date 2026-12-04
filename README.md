# PPI with SVRG snapshots under label missingness (MNIST)

CS 680 research question: **under severe MNAR, does adding an SVRG snapshot to PPI training reach better accuracy with fewer updates or per-image gradient evaluations?**

The MLP experiment answers this prediction question. Logistic regression provides a complementary experiment on optimization precision and inference; it does not establish an MLP accuracy improvement.

## Data and evaluation

- Pool: all 60,000 MNIST training images. About 3,000 revealed labels, split 80/20 into training (about 2,400) and validation (about 600).
- MCAR: uniform label sampling. Severe MNAR: digits 0–4 are labelled at 1/20 the rate of digits 5–9, leaving about 115 training labels in digits 0–4 combined.
- Teacher: 5-fold cross-fitted CNN trained only on revealed training labels. All students use the same out-of-fold predictions. Validation labels never train the teacher.
- Development masks 200–203 select hyperparameters using validation accuracy. Final masks 100–119 provide 20 paired runs; the official 10,000-image test set is for reporting.
- BBSE estimates class proportions using training-label OOF predictions and pool predictions. Estimated weights are also used for MNAR validation scoring and convex PPI. No oracle class priors are used.
- Compare both equal updates and equal per-image gradient budgets, including snapshot refreshes. Controls use `floor(snapshot gradient count / 512)` updates, so the remaining budget is less than one baseline update. This is not a wall-clock comparison.

## Active methods

| Method | Purpose |
|---|---|
| Soft distillation | Essential prediction baseline |
| Original, unbounded PPI | Show the instability motivating a cap |
| Bounded PPI | Stable MLP baseline; labelled KL capped at 1 nat |
| Snapshot, standard and light | Direct evaluation of the original snapshot designs |
| Pool-side and labelled-side SVRG | Check whether a control-variate implementation helps |
| Convex PPI: SGD constant, SGD decay, Adam, SVRG | Compare solvers of the same objective against an L-BFGS reference |

MLP: 784-1000-500-100-10, Adam, batches of 256 labelled and 256 pool images, temperature 1.5. PPI gradient is `g_sup + beta * (KD_pool - KD_labelled)` with `beta = 0.42 * ramp * (1 - n/N)`. The standard/light designs evaluate teacher correction at stale parameters; they are distinct from the pool/labelled control-variate implementations.

Convex PPI: multinomial logistic regression, unit-norm pixels, validation-selected L2 penalty 1e-3, batch 8, lambda 1 and 0.5. MNAR uses BBSE class weights. The inference experiment uses a fixed independent teacher and repeated label resampling, rather than the training experiment's cross-fit design.

## Results and interpretation

1. **Capping the labelled KL stabilizes the tested MLP training.** Original PPI degrades and inflates logits. Bounded PPI supports larger learning rates and performs close to soft distillation. This asymmetric cap changes the objective; it does not retain an unbiased PPI guarantee.
2. **The tested snapshots do not establish an MLP accuracy gain at equal gradients.** Standard/light designs perform worse; pool/labelled control variates do not give a convincing improvement. Gradient-noise probes can show reductions without an accuracy gain, but do not identify every possible accuracy bottleneck.
3. **SVRG reaches the convex PPI precision target within the tested budget.** Across both lambda values and mechanisms, all 20 masks reach 0.1 SE functional error in median 8–22 effective passes. The tested SGD/Adam configurations reach it on 0/20 masks within 50 passes. This is an optimization result, not higher classification accuracy or a claim about every possible solver.
4. **Logistic PPI improves underlabelled-digit recall at an accuracy cost.** Under MNAR, lambda 0.5 gives about +3.3 pp recall on digits 0–4 and −1.2 pp overall accuracy versus soft distillation. Lambda 1 gives about +3.9 and −2.5 pp respectively.
5. **SVRG recovers the exact estimator's coverage, not necessarily nominal coverage.** At 10–20 passes coverage is about 96% under MCAR and 87% under MNAR, matching exact PPI. MNAR undercoverage remains unresolved; treating estimated BBSE weights as fixed is one possible contributor.

## Four main figures

| File (PNG and PDF) | Question |
|---|---|
| `figures/fig1_ppi_stability` | Why use bounded PPI? |
| `figures/fig2_snapshot_comparison` | Does the snapshot improve accuracy at equal updates or gradients? |
| `figures/fig3_convex_convergence` | Does SVRG reach the convex solution more efficiently? |
| `figures/fig4_accuracy_recall` | What does PPI gain and lose relative to distillation? |

Supporting figures are in `figures/supplement/`: learning-rate sensitivity, full snapshot trajectories, gradient-noise probes, and confidence-interval coverage. Full active-method tables are in [results/summary.md](results/summary.md).

The class-weight^0.5, stratified-batch, Brier and alpha-SVRG branches have been retired from training and plotting. Their outcomes remain in [results/exploratory/](results/exploratory/README.md), so simplifying the presentation does not erase unfavourable evidence. Removal reflects project scope, not proof of universal ineffectiveness.

## Limitations

- The learning-rate grid is 1, 2, 4, 8, 16 times 3e-4. Bounded PPI and soft distillation select its upper edge. Snapshot arms inherit the bounded-PPI rate rather than being tuned individually.
- Learning-rate sensitivity plots show test metrics on four development masks for diagnosis; selection uses validation labels only. Main comparisons use 20 study masks.
- The 95% paired t intervals quantify variation across masks on the fixed dataset; they are not simultaneous multiple-comparison guarantees.
- Lower gradient variance alone does not guarantee better test accuracy. The logistic precision target concerns ten mean-centred pool-logit functionals, not the entire parameter vector.
- MNAR coverage falls below 95% even for the exact solution. It must not be presented as valid nominal coverage.

## Run

```bash
pip install -r requirements.txt
python run.py all --jobs 8
```

Individual stages: `tune`, `mlp`, `noise`, `convex`, `figures`. `python run.py figures` rebuilds presentation from saved CSVs without retraining. Per-mask caches in `cache/` are reused; historical retired rows are filtered out of active study outputs.

`ppi_mnar/` contains shared data/teacher/loss utilities, MLP training, noise diagnostics, convex experiments and plotting. `results/` holds outputs; `figures/` holds four main figures plus supplements. Local `legacy/` is an inactive historical directory and is not imported by the current project. Previous implementations remain in Git history.
