# When does an SVRG snapshot pay off in PPI training?

CS 680 project on MNIST with scarce, class-dependent missing labels.

**Original question:** under severe MNAR, does adding a snapshot to PPI improve test accuracy at equal updates or equal gradient cost?

**Follow-up, specified after the accuracy experiments:** at which optimisation precision does SVRG's extra work pay off, and does that precision improve prediction? The follow-up has its own [fixed protocol](results/precision_budget/protocol.md), tuning rule and new evaluation masks. It does not replace the accuracy comparison.

## Read the results

- [Report figures and copy-ready captions](figures/README.md): seven main figures, five appendix figures, vector PDFs, 300-dpi PNGs, and the exact plotted-data CSVs.
- [Complete numerical tables](results/summary.md): all methods, both tuning objectives, paired intervals, secondary MLP ablations and earlier inference diagnostics.
- [Unified results](results/all_runs.csv): experiment and tuning labels keep the cohorts and objectives separate.

### Findings supported by the current experiments

1. **MLP:** standard/light stale snapshots do not give a consistent accuracy gain at equal gradient cost. PPI and soft distillation are competitive under both MCAR and severe MNAR. The labelled-only cap changes the PPI objective; it is a stability intervention, not an unbiasedness guarantee.
2. **Accuracy-tuned logistic PPI:** precomputing the parameter-free labelled correction closes much of SVRG's accuracy lead over ordinary SGD. On masks 140–159 at lambda 0.5, SVRG minus averaged SGD + PC is −0.09 pp at 20 passes and +0.05 pp at 50. This does not establish that the two algorithms are universally equivalent.
3. **Precision-tuned logistic PPI:** on new masks 160–179, only SVRG reaches both strictest thresholds (0.03 estimated SE and objective gap 1e-5) within 50 passes, on 20/20 masks at each lambda. At lambda 1, averaged SGD + PC is cheaper at looser thresholds. At lambda 0.5, SVRG reaches every prespecified threshold sooner in median budget. These statements are restricted to the tested methods, grids and budget.
4. **Prediction and optimisation differ:** at lambda 1, precision-tuned SVRG and averaged SGD + PC both have about 84.05% accuracy even though their optimisation errors differ greatly. A controlled Adam experiment shows that adding labelled-rectifier noise can improve overall accuracy while lowering recall on digits 0–4. It does not isolate Adam preconditioning from generic noise effects.

For the precision study, the table below reports the median budget from which every later **recorded** checkpoint also meets the objective-gap threshold. Counts are masks satisfying that rule within 50 passes; non-attainment remains in the median.

| Lambda | Method | Gap ≤ 1e-3 | Gap ≤ 1e-4 | Gap ≤ 1e-5 |
|---|---|---|---|---|
| 1 | SVRG | 10 (20/20) | 15 (20/20) | 15 (20/20) |
| 1 | Averaged SGD + PC | 3 (20/20) | 10 (20/20) | >50 (0/20) |
| 0.5 | SVRG | 20 (20/20) | 30 (20/20) | 50 (20/20) |
| 0.5 | Averaged SGD + PC | 50 (20/20) | >50 (0/20) | >50 (0/20) |

PC means the labelled parameter-free correction is precomputed. PC-all precomputes all constant gradient terms. See the full tables for every method and functional-error threshold. A reference solution is not an accuracy ceiling.

## Final-report figure order

| Figure | What it answers |
|---|---|
| [1 — Setting](figures/fig1_setting.pdf) | How severe is the missingness, and how much does it weaken the teacher on digits 0–4? |
| [2 — MLP accuracy](figures/fig2_mlp_accuracy.pdf) | Do standard/light snapshots improve prediction at equal cost? MCAR and soft distillation remain visible. |
| [3 — Logistic accuracy](figures/fig3_logistic_accuracy.pdf) | Does the gain survive the stronger PC baseline? All plotted comparisons use masks 140–159. |
| [4 — Precision curves](figures/fig4_precision_budget.pdf) | Do functional error and objective gap continue falling? Learning rates target precision. |
| [5 — Precision cost](figures/fig5_precision_thresholds.pdf) | How much computation is needed at loose versus strict thresholds, and how many masks reach them? |
| [6 — Precision vs prediction](figures/fig6_precision_vs_prediction.pdf) | Does a more precise solution predict better? Accuracy and 0–4 recall against functional error. |
| [7 — Noise intervention](figures/fig7_noise_intervention.pdf) | Why can less precise optimisation classify better overall? Accuracy and 0–4 recall are shown together. |
| [S1 — Stability](figures/supplement/s1_ppi_stability.pdf) | Why does PPI on the MLP clip the labelled KL? |
| [S2 — Gradient noise](figures/supplement/s2_gradient_variance.pdf) | Do MLP snapshots actually reduce gradient variance, and on which side of the PPI gradient? |
| [S3 — Interval coverage](figures/supplement/s3_ci_coverage.pdf) | Do PPI intervals at a finite budget keep their coverage? From the earlier precision study. |
| [S4 — Precision tuning](figures/supplement/s4_precision_tuning.pdf) | Were all ten methods tuned by the same rule, including grid extensions? |
| [S5 — Objective reference](figures/supplement/s5_objective_reference.pdf) | How do high-precision PPI and soft-distillation solutions differ? This is not a budget comparison. |

Use Figures 1–5 for a short report. Figures 6–7 explain why precision and prediction differ; include them when space permits. Detailed tuning grids for accuracy, delayed snapshots, other control-variate placements and earlier precision experiments remain in tables rather than redundant plots. No negative-result rows have been removed.

## Setting and evaluation

- **Pool:** all 60,000 MNIST training images. About 3,000 visible labels are split 80/20 into train (~2,400) and validation (~600). Validation images can be pool inputs; their labels never train the teacher or student. The official test set is used for reporting.
- **Missingness:** MCAR, or severe MNAR with digits 0–4 labelled at 1/20 the rate of 5–9. MCAR samples exactly 3,000 labels; MNAR uses Bernoulli sampling with expected count 3,000.
- **Teacher:** five-fold OOF CNN using only train labels. Every pool image is predicted by its held-out-fold teacher; labelled and unlabelled images follow the same rule. No external 30k labelled teacher.
- **Weights:** BBSE estimates the class prior from OOF predictions. Its class weights enter MNAR validation scoring and logistic PPI. The MLP training objective itself is unweighted. These estimated weights do not make finite-sample unbiasedness automatic.
- **Intervals:** paired 95% t intervals over 20 masks for differences; no multiplicity correction. They describe mask/seed variation on one fixed dataset and test set. Non-significance is not proof of equivalence.

| Masks | Role |
|---|---|
| 200–203 | Development: validation accuracy for prediction tuning; training-objective/functionals for precision tuning |
| 100–119 | MLP, earlier convex precision study and secondary ablations |
| 120–139 | Initial logistic accuracy confirmation and soft-distillation reference |
| 140–159 | Accuracy-tuned PC confirmation; subsequently reused for exploratory noise/target analyses |
| 160–179 | Precision-budget confirmation after freezing the follow-up protocol |

The label masks differ, but all cohorts share MNIST; they are not independent datasets. The four development masks have been reused across the project. No new confirmation cohort is presented as untouched after it has been inspected.

### Objectives and compute accounting

**MLP:** 784–1000–500–100–10 with Adam, batches of 256 labelled and 256 pool images, T=1.5. Gradient is supervised CE plus beta times (pool KD minus labelled KD), with beta ramping to `0.42 * (1 - n/N)` in 55 updates. Throughout, MLP PPI clips the labelled **KL to 1 nat before adding teacher entropy and multiplying by T²**. Standard/light snapshots evaluate auxiliary gradients at stale parameters; they are distinct from canonical convex SVRG. Their anchor/refresh costs are counted. At a snapshot's budget B, the control is evaluated at `floor(B/512)` updates.

**Logistic PPI:** unit-norm pixels plus bias, L2 mu=0.001, lambda=0.5 or 1, batch 8. The finite sum has M=n+N items, sampled uniformly. One effective pass is M per-item gradient evaluations. SVRG pays two gradients per sampled item and M for a full snapshot after every 2M inner samples. PC is conservatively charged one pass up front, although labelled-only PC reads only n examples. Counts exclude shared teacher training and evaluation; they are not wall-clock measurements.

**Accuracy tuning:** mean weighted validation accuracy at 5/10/20 passes, development masks only. MLP uses 200/350/500 updates. **Precision-budget tuning:** mean log functional error / estimated SE at 5/10/20 passes, with one selected rate per method and lambda; edge choices are extended on development masks. The fixed configurations are also followed to 50 passes, but are not separately optimised for that horizon.

The logistic reference is obtained by L-BFGS and checked using the strong-convexity bound `||grad f||² / (2 mu) <= 1e-7`. All 40 new reference solutions pass (maximum bound ~4.8e-14); one reports a line-search stop despite a sufficiently small gradient. Signed objective gaps are retained. Functional error covers ten mean-centred pool-logit quantities, not the whole parameter vector. Their SEs ignore estimated-weight uncertainty; use them as a scale, not a calibrated MNAR inference guarantee. Earlier exact-estimator coverage is about 87% under MNAR, so convergence alone does not establish valid 95% coverage.

## Rebuild without training

```bash
pip install -r requirements.txt
python run.py report
python run.py check
```

`python run.py` defaults to the report build. `figures` is a backward-compatible alias. The build validates the saved comparisons, generates PDF/PNG figures and plotted-data CSVs, refreshes the numerical appendix, and checks source hashes. It does not overwrite experiment CSVs, train models or select new hyperparameters. `python run.py tables` refreshes only the numerical appendix.

### Reproduce experiments explicitly

`python run.py <stage> --jobs 6`. Saved settings and caches are reused only when their fingerprints match. A cache without a configuration sidecar is rejected. Algorithm changes still require a cache-version change or explicit cache invalidation; the fingerprint is not a source-code hash.

| Study | Stages, in order |
|---|---|
| MLP accuracy | `mlp_tune`, `mlp_study` |
| Initial logistic accuracy | `convex_acc_tune`, `convex_acc_confirm`, `convex_acc_reference` |
| Stronger accuracy baselines | `convex_pc_tune`, `convex_pc_confirm` |
| Noise intervention | `adam_noise` |
| Precision confirmation | `precision_tune`, `precision_confirm` |
| Secondary checks | `convex_acc_edge`, `noise`, `delayed_tune`, `delayed_study` |
| Earlier precision/coverage study | `convex_precision` |

The saved `results/convex/settings.json` supplies mu to the logistic studies. `precision_tune` also reads the saved accuracy-tuning development runs; it does not read confirmation masks. `python run.py all` reproduces the full dependency order, including the older precision/coverage study, and can be expensive. There is no need to run it to rebuild the report.

## Code map and retained evidence

| Module | Responsibility |
|---|---|
| `core.py`, `mnist_data.py`, `models.py` | Split, OOF teacher, models, losses and common statistics |
| `mlp.py` | MLP methods, accuracy tuning and budget accounting |
| `convex.py` | Logistic objective, shared solvers, references and earlier inference study |
| `convex_accuracy.py`, `convex_baselines.py` | Accuracy tuning, references and PC baselines |
| `precision_budget.py` | Frozen precision-tuning protocol and new-mask confirmation |
| `convex_noise.py` | Controlled noise intervention at equal updates |
| `mlp_delayed.py`, `diagnostics.py` | Secondary MLP checks, retained as tables |
| `runs.py` | Unified result schema and paired comparisons; compute and update budgets remain distinct |
| `report_style.py`, `figures.py`, `tables.py` | Shared labels, report figures/captions and numerical appendix |
| `report_checks.py` | Read-only numerical, pairing, censoring and provenance checks |

Superseded figure files/generators are removed. Older exploratory MLP results remain under [results/archive](results/archive/retired_mlp_arms/README.md). The pre-reorganisation `legacy/` tree is local-only; its retired source is compressed separately, while its original experiment outputs and notes remain available. Neither the active training implementations nor the raw result rows are pruned according to whether a method won.

## Label-budget sensitivity extension (new; separate outputs)

`python run.py label_fraction --jobs 4` runs severe MNAR at expected revealed fractions
**1%, 5%, 10%, 20%**. Each fraction has separately nested train and validation sets,
its own train-label-only OOF teacher, a common previously dev-selected mu=0.001, and precision-tuned learning
rates for all ten solvers. The teacher uses fixed steps, not fixed epochs. Existing
MLP/MCAR/soft-distillation evidence is retained; this extension is logistic-only.

The configuration and source hashes are frozen before evaluation in
`results/label_fraction/protocol.json`. Development masks remain 200–203; new
sensitivity-evaluation masks are 180–199. This is a follow-up study motivated by
previous results. The 5% split here is newly nested and must not be silently mixed
with the archived 5% split. The pipeline resumes matching caches; a changed source
or protocol is rejected. Results, masks, tuning candidates, chosen rates, threshold
counts, paired intervals and a sensitivity figure go under `results/label_fraction/`.

At 1%, validation may omit classes: the validation score then describes represented
classes and is noisy. Training-class absence is recorded as an ineligible BBSE case,
without label-based redraws. Report planned and eligible denominators. Between-fraction
paired comparisons must use the common eligible seeds. Estimated SE is a diagnostic
scale, not a calibrated MNAR coverage guarantee. Effective passes are within-objective
compute units; use the saved `items_per_pass`/`nominal_gradient_budget` to compare
absolute item counts between fractions.

The run is complete (20 masks per fraction). `python run.py label_fraction_plot` redraws,
from the saved results only, `passes_vs_fraction` (median passes until the error stays
below 0.1 / 0.03 SE), `accuracy_vs_fraction` (test accuracy and 0-4 recall at 50 passes),
`label_fraction_precision` (full convergence curves) and `teacher_quality.csv/.md`.
