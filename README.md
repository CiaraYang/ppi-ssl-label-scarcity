# Prediction-Powered Variance Reduction under Label Missingness

CS 680 project. Can a teacher's predictions make a student network train better when most labels are missing? This repository studies two separate things on MNIST:

- **(a) The PPI correction.** Prediction-powered inference (PPI) uses a few true labels to correct a teacher's errors. In theory this gives an unbiased gradient. Does it help training in practice?
- **(b) The SVRG snapshot.** PPI-SVRG adds a snapshot control variate to make the teacher term less noisy. Does it help once its extra compute is counted?

## Setup

- **Data:** MNIST. The student trains on a 24,000-image pool with about 2,400 visible labels. Results are averaged over 20 label masks (random draws of which images are labelled) and reported on the fixed official test set.
- **Missingness:** MCAR (labels missing at random) and severe MNAR (digits 0–4 are labelled at 1/20 the rate of digits 5–9).
- **Student:** MLP 784-1000-500-100-10, trained with Adam for 500 updates.
- **Methods:**

  | Method | What it does |
  |---|---|
  | Supervised | Uses the visible labels only |
  | Soft distillation | Visible labels, plus imitating the teacher's class probabilities on every image |
  | PPI | Soft distillation plus the PPI correction: subtract the teacher's estimated error, measured on the labelled batch |
  | PPI++ | PPI with the correction strength β tuned from data |
  | IPW PPI++ | PPI++ with inverse-probability weights on the labelled terms (MNAR only) |
  | PPI-SVRG | PPI with a snapshot control variate: original version (m=256, k=1500) and light version (m=160, k=1050) |

- **Teachers:** The archived teacher was trained on 30,000 extra labels. It reaches 99.2%, so it leaves PPI almost nothing to correct, and the student comparison is unfair. We keep the student data fixed and vary only the teacher:
  - CNNs trained on 300, 1k, 3k or 30k external labels (91.5% to 99.2%).
  - An MNAR-biased teacher, trained on few examples of digits 0–4.
  - A cross-fit teacher trained only on the student's own ~2,400 labels (5-fold). This is the equal-label-budget setting.

## Main findings

**1. The gain comes from the teacher, not from the PPI correction.** Soft distillation beats supervised training for every teacher: by +0.7 to +3.1 points under MCAR and by +11 to +17 points under MNAR. This also holds with the cross-fit teacher, which uses no extra labels. PPI is worse than soft distillation for 11 of 12 teacher × setting combinations. The gap grows as the teacher gets weaker.

| MCAR | Severe MNAR |
|---|---|
| ![MCAR accuracy](report/teacher_study/fig1_mcar.png) | ![MNAR accuracy](report/teacher_study/fig2_mnar.png) |

**2. Fixes do not rescue PPI.**
- **PPI++ (tuned β)** shrinks β for weak teachers. It recovers 0.5–0.9 points, so PPI is no longer worse than supervised training, but it still loses to soft distillation everywhere.
- **IPW** makes MNAR worse, by 1–7 points. The weights concentrate on about 119 labelled 0–4 images, which cuts the effective sample size from about 2,400 to about 440.

**3. Why: PPI removes gradient bias but adds much more noise (question a).** We compare each gradient estimator with the full-label gradient g\*. g\* is computable in simulation because every label is known.
- The PPI correction does remove bias. With a strong teacher, relative bias falls from 0.85 (labels only) to 0.15.
- But per-step noise grows 8–11×. PPI's variance advantage needs a very large unlabelled sample, while minibatch SGD sees only 256 pool images per step.

![Gradient diagnostic, MCAR](report/teacher_study/fig3_gradient_mcar.png)

**4. The SVRG snapshot gives no useful gain at equal compute (question b).**
- The original snapshot costs 1.27× PPI per update. The light snapshot costs the same in sample gradients but takes about 19% more wall-clock time.
- At equal compute, one-sided non-superiority tests rule out a gain of 0.5 points or more for most teachers under MCAR.
- **Upper bound.** An oracle averages the pool term over 4,096 fresh images at the current parameters. That gives 16× less pool-term variance and no staleness, which no snapshot scheme can beat. The oracle still does not help. With realistic teachers it is 0.14–0.65 points *worse* than PPI. Only with the near-perfect 30k-label teacher does it gain, and then by +0.28 (MCAR) and +0.42 (MNAR), below the 0.5-point threshold. The pool-term noise is not the bottleneck, so no variance-reduction scheme on that term can give a useful gain here.
- The one large snapshot "win" (MNAR, 300-label teacher, +1.23 at equal compute) is therefore not variance reduction: the oracle loses 0.41 there. It comes from the equal-compute PPI checkpoint training longer while PPI degrades with more updates in that cell.

![Snapshot vs PPI](report/teacher_study/fig5_snapshot.png)

All tables, including Holm-adjusted paired comparisons, cost per update and gradient bias/noise, are in [`report/teacher_study/tables.md`](report/teacher_study/tables.md).

## Repository layout

| Path | Contents |
|---|---|
| `run_project.py` | Single entry point: rebuild reports or rerun studies |
| `ppi_svrg/` | All training, diagnostic and reporting code |
| `ppi_svrg/run_mnist_teacher_quality.py` | Graded and cross-fit teachers; supervised, distillation, PPI and PPI-SVRG |
| `ppi_svrg/run_mnist_teacher_followup.py` | PPI++ (tuned β) and IPW variants |
| `ppi_svrg/run_mnist_gradient_diagnostic.py` | Gradient bias and noise against the full-label gradient |
| `ppi_svrg/run_mnist_svrg_oracle.py` | Large-pool oracle, the upper bound for any snapshot scheme |
| `ppi_svrg/report_teacher_study.py` | Builds `report/teacher_study/` from `results/` |
| `results/` | Per-mask scores and summaries of the four studies above |
| `report/teacher_study/` | Figures and tables for the teacher-quality studies |
| `report/index.html`, `report/figures/`, `report/tables/` | Report for the earlier archived studies, built from `archive/` |
| `archive/` | Per-mask results of the earlier studies (paper reproduction, step sweep, IPW, ablations) |
| `data/MNIST/` | Official MNIST IDX files |
| `reference/mnist_paper/` | Fixed A/B split, archived 30k-label teacher checkpoint and its logits |
| `docs/` | Notes on the earlier studies (theory, sources, discussion) |

## Reproduce

Python 3.11–3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_project.py run --check        # verify data, split and budgets; trains nothing
```

Rebuild the figures and tables from the committed results (no training):

```bash
python -m ppi_svrg.report_teacher_study  # report/teacher_study/
python run_project.py report             # report/index.html for the archived studies
```

Rerun the teacher studies. Output goes to `runs/`; the committed `results/` are never overwritten. Run them in this order, because later studies reuse teachers from earlier ones. The times below are for 4 parallel jobs with 2 threads each on a laptop CPU.

```bash
python run_project.py run --study teacher          --jobs 4 --threads 2   # ~3 h
python run_project.py run --study teacher_followup --jobs 4 --threads 2   # ~2 h
python run_project.py run --study gradient         --jobs 4 --threads 2   # ~25 min
python run_project.py run --study svrg_oracle      --jobs 4 --threads 2   # ~1 h
python -m ppi_svrg.report_teacher_study --runs runs
```

Add `--quick` to any study for a one-mask smoke test (output goes to `runs_quick/`). An interrupted study resumes from its finished masks.

## Limitations

- IPW uses the true (oracle) labelling probabilities, which is a best case for IPW.
- PPI++ estimates β from output-layer gradients only, a cheap approximation.
- The gradient diagnostic uses temperature 1 for the teacher term; training uses 1.5.
- One dataset and one student architecture.
