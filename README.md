# Prediction-Powered Variance Reduction on MNIST

This CS 680 project studies how the PPI correction affects prediction and whether an SVRG snapshot improves PPI training once the cost of computing and refreshing the snapshot is included.

## Experimental setups

| Study | Setting | What it measures |
| --- | --- | --- |
| Cross-fit MLP and bounded PPI | 24,000 training images and roughly 2,400 visible training labels | Test accuracy and digit 0–4 recall under MCAR and severe MNAR. Snapshot variants are compared at equal updates or equal sample-gradient budgets where reported. |
| Convex PPI | Multinomial logistic regression on MNIST | How quickly different optimizers approach a high-accuracy L-BFGS reference solution for the same PPI objective. The MNAR study here uses design-known class weights. |
| Full-pool label split | 60,000 training images and about 3,000 visible labels split 80/20 into training and validation labels | Development screening on masks 200–203. |

Under severe MNAR, digits 0–4 are labelled at 1/20 the rate of digits 5–9. The cross-fit CNN teacher uses only the training labels. Each fold's teacher is trained on visible training labels in the other folds and supplies predictions for the held-out fold. In the 60,000-image setup, the student can use validation images as pool inputs. Their true labels are reserved for validation. The official 10,000-image test set is held out from training.

## Results

- **MLP.** The original PPI correction was unstable at longer training horizons in the tested setting. [Bounded PPI](report/bounded_ppi/tables.md) caps the labelled KL term. The [MLP snapshot studies](report/bounded_svrg_lr8_mnar_severe/tables.md) and [labelled-side SVRG study](report/labelled_svrg_lr8/tables.md) show no consistent accuracy advantage once the extra sample gradients are included.
- **Logistic regression.** In the [convex PPI study](report/convex_ppi_svrg/tables.md), standard SVRG reached the prespecified precision for the mean centred logits sooner than the tested SGD and Adam variants, counting snapshot gradients. Final test accuracy was similar across solvers. See also the [λ = 0.5 study](report/convex_ppi_svrg_lam0.5/tables.md) and the separate [confidence interval coverage study](report/convex_ppi_coverage_v2/tables.md).
- **60,000-image pilot.** See the [study design](results/missing_split_dev/study_design.json), [mask diagnostics](results/missing_split_dev/masks.csv), and [scores](results/missing_split_dev/scores.csv) for the four development masks per missingness setting. The scores include exploratory test metrics. This split has no completed 20-mask evaluation in the repository.

[Earlier teacher-quality studies](report/teacher_study/tables.md) and the [archived project report](report/index.html) are also available. The archived reference includes a teacher trained with 30,000 extra labels for the paper reproduction.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_project.py run --check
```

```bash
python run_project.py run --study crossfit
python run_project.py run --study bounded_ppi
python run_project.py run --study bounded_svrg_mnar_severe --lr-mult 8
python run_project.py run --study convex_ppi_svrg
python run_project.py run --study convex_ppi_coverage
python run_project.py run --study missing_split_dev
```

Use `python run_project.py run --help` to see all studies and options. The training and reporting code is in `ppi_svrg/`. Checked-in result tables are in `report/` and selected per-mask results are in `results/`. New training output is written to `runs/` by default.
