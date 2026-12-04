# PPI with SVRG snapshots under label missingness (MNIST)

CS 680 project. The question: **when labels are missing not at random (MNAR), does adding an SVRG
snapshot to prediction-powered inference (PPI) training reach higher accuracy with fewer updates or
fewer gradient evaluations?** Two settings are studied:

- an MLP student trained with a PPI-corrected distillation loss;
- convex PPI (multinomial logistic regression), where the PPI estimator is the solution of a finite sum.

## Data split (missing-label setting)

Only labels that a mask reveals are ever used for training, validation or the teacher.

| Part | Size | Use |
|---|---|---|
| MNIST training images (pool) | 60,000 | all images are available unlabelled |
| Revealed labels | about 3,000 (5%) | split 80/20 into train labels and validation labels |
| Official MNIST test set | 10,000 | reporting only |

- **MCAR**: 3,000 labels drawn uniformly.
- **Severe MNAR**: Bernoulli reveal with digits 0–4 labelled at 1/20 the rate of digits 5–9. This gives
  about 115 train labels on digits 0–4, against about 1,225 under MCAR.
- **Teacher**: a small CNN cross-fitted with 5 folds on the train labels only, giving out-of-fold logits
  on every pool image. Mean test accuracy is 96.6% under MCAR and 89.7% under severe MNAR, with
  81.6% recall on digits 0–4 under severe MNAR.
- **Masks**: development masks 200–203 are used for tuning. Study masks 100–119 (20 per scenario) are
  used for every reported number.
- **Label shift**: estimated with BBSE from the validation labels. No oracle class priors are used.

## Methods

PPI gradient for the student: `g_sup + beta * (KD_pool - KD_labelled)`, with temperature 1.5 and
`beta = 0.42 * ramp * (1 - n/N)`.

| Arm | Description |
|---|---|
| Soft distillation | `g_sup + beta * KD_pool` (no rectifier) |
| Original PPI (unbounded) | the rectifier as written; per labelled image the loss is unbounded below |
| Bounded PPI | labelled KL term capped at 1 nat; the main PPI baseline |
| PPI, class weights^0.5 / stratified batch / Brier loss | label-shift fixes on top of bounded PPI |
| PPI-SVRG (archived, standard / light) | `g_sup(theta) + beta * (A(snap) - L_b(snap))`, anchor 1,500 (light: 1,050 + 160-image correction), refresh every 11 updates |
| SVRG on pool term, alpha-SVRG | snapshot control variate on the pool distillation term (alpha decays linearly to 0) |
| SVRG on labelled term | snapshot control variate on the labelled rectifier, with a full labelled anchor |

Compute is counted in per-image gradients, snapshot anchors included. "Same compute" compares a
snapshot arm with its control evaluated at the same number of per-image gradients.

Convex PPI uses unit-norm pixels, L2 penalty mu = 1e-3 (chosen on validation), batch 8, and BBSE
class weights under MNAR. The exact solution is computed by L-BFGS. Standard errors are sandwich
estimates, with a fresh bread (Hessian) computed for every resample.

## Findings

All intervals are paired 95% t intervals over 20 masks. Full tables are in
[results/summary.md](results/summary.md).

1. **The original PPI loss is unbounded and breaks at normal learning rates.** It needs a learning
   rate 16 times smaller than soft distillation. Even then it is 3.0 pp (MCAR) and 1.3 pp (severe MNAR)
   below bounded PPI at 500 updates. On labelled images it inflates logits and pushes the student
   away from the teacher (Fig. 1, Fig. 2). Capping the labelled KL term at 1 nat fixes this.
2. **Bounded PPI matches soft distillation but does not beat it.** The difference is within ±0.16 pp
   at 200/350/500 updates in both scenarios; every CI covers 0. Class weights, stratified
   batches and a Brier loss do not change this.
3. **On the MLP, no snapshot variant helps (Fig. 3, Fig. 4).**
   - The archived PPI-SVRG (standard and light) is clearly worse: −1.4 to −1.8 pp at 500 updates
     and −6 to −8 pp at 200 updates under severe MNAR, at equal updates and at equal compute.
   - SVRG on the pool term, alpha-SVRG and SVRG on the labelled term are at best equal to bounded
     PPI at equal updates. At equal compute they are equal or worse (up to −1.0 pp under MCAR).
   - The snapshot does reduce gradient noise where most noise lives. Under severe MNAR a pool-term
     snapshot cuts tr Cov by about 30–40% (Fig. 5), but accuracy does not improve. On this problem
     gradient noise is not what limits accuracy.
4. **For convex PPI, SVRG is the only solver that reaches the PPI estimator (Fig. 6).**
   - SVRG gets within 0.1 standard errors of the exact solution on 20/20 masks, with a median of
     8–22 passes (snapshot cost included).
   - SGD (constant or 1/t learning rate) and Adam get there on 0/20 masks within 50 passes. Their
     error stays at 2–6 standard errors.
5. **Only SVRG keeps the PPI confidence interval valid (Fig. 7).**
   - From 10 passes on, SVRG's coverage equals the exact solution's: 95.7–96.2% under MCAR, and
     87.0% under severe MNAR against 87.1% for the exact solution.
   - SGD (50–69%) and Adam (68–75%) under-cover.
   - Under severe MNAR the exact estimator itself under-covers. Its standard error treats the BBSE
     class weights as known, and the estimated weights add bias and variance (effective sample size
     about 480 of 2,780 labels).
6. **Exact logistic PPI trades overall accuracy for minority-class recall under severe MNAR (Fig. 8).**
   Compared with soft distillation:
   - With lambda = 1, overall accuracy is 2.5 pp lower, but recall on digits 0–4 is 3.9 pp higher
     (20/20 masks).
   - Under MCAR PPI is about 1 pp lower than soft distillation, with no recall gain.

In short, a snapshot is worth its extra gradients where the target is the solution of a finite sum
(convex PPI with confidence intervals). It is not worth them for a non-convex MLP student, where the
accuracy limit comes from the teacher and the selection bias, not from gradient noise.

### Notes and limitations

- The MLP learning-rate grid is 1, 2, 4, 8 and 16 times 3e-4. Soft distillation and bounded PPI both
  chose 16, the edge of the grid. Both arms use the same grid and rule.
- Snapshot arms use the bounded-PPI learning rate; they are not tuned separately.
- Results before this reorganisation, which used a teacher trained on 30,000 extra labels, are kept
  in the git history (up to commit `dd3fbaa`). They are not valid for a missing-label study and are
  not reported here.

## Figures

| File | Content |
|---|---|
| `figures/fig1_learning_rate_and_unbounded_ppi` | accuracy after 1,000 updates against learning rate |
| `figures/fig2_unbounded_ppi_mechanism` | accuracy, labelled logit norm and teacher agreement over training |
| `figures/fig3_snapshot_arms_accuracy` | accuracy against updates and against per-image gradients |
| `figures/fig4_paired_vs_bounded_ppi` | paired differences from bounded PPI at 500 updates |
| `figures/fig5_snapshot_noise_reduction` | gradient tr Cov of snapshot estimators relative to bounded PPI |
| `figures/fig6_convex_convergence` | convex PPI: distance to the exact solution in SE units against passes |
| `figures/fig7_convex_ci_coverage` | convex PPI: CI coverage against passes |
| `figures/fig8_convex_methods` | logistic regression exact solutions: accuracy and 0–4 recall |

## How to run

```bash
pip install -r requirements.txt
python run.py all --jobs 8
```

Stages can be run one at a time: `tune`, `mlp`, `noise`, `convex`, `figures`. Per-mask results are
cached in `cache/` (not tracked), so a rerun reuses finished masks. A full run takes about 6 hours on
an 8-core laptop, most of it in the convex coverage study.

## Layout

```
run.py                 entry point
ppi_mnar/
  core.py              masks, split, BBSE, cross-fitted teacher, losses, evaluation, paired intervals
  mnist_data.py        MNIST loading
  models.py            teacher CNN and student MLP
  mlp.py               MLP arms, learning-rate tuning and the 20-mask study
  diagnostics.py       gradient-noise probes
  convex.py            convex PPI: solvers, exact solution, standard errors, convergence, coverage
  figures.py           figures and results/summary.md
results/               CSV/JSON outputs of each stage, summary.md
figures/               PNG and PDF figures
data/MNIST/            raw MNIST files
```
