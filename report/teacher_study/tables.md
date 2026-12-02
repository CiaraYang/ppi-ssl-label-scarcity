# Teacher-quality study: results

MNIST, student MLP, ~2,400 visible student labels, 20 label masks, accuracy at update 500.

## Table 1. Student test accuracy (%) by teacher and method (best non-supervised method in bold; every method at 500 updates)

**MCAR (labels missing at random)**

| Teacher                                         |   Teacher acc. |   Supervised | Soft distillation   |   PPI | PPI-SVRG   |   PPI++ (tuned β) |
|:------------------------------------------------|---------------:|-------------:|:--------------------|------:|:-----------|------------------:|
| External, 300 labels                            |           91.5 |        91.52 | **92.18**           | 91.07 | 90.91      |             91.58 |
| External, 1k labels                             |           95   |        91.52 | **93.44**           | 92.26 | 91.94      |             92.48 |
| External, 3k labels                             |           97.6 |        91.52 | **94.46**           | 93.65 | 93.57      |             93.66 |
| External, 30k labels                            |           99.2 |        91.52 | **94.65**           | 94.51 | **94.65**  |             94.47 |
| Cross-fit on student's own labels (legacy rule) |           96.7 |        91.52 | **94.08**           | 92.96 | 92.74      |             92.98 |
| External, 3k MNAR-biased                        |           91.7 |        91.52 | **92.39**           | 91.08 | 90.48      |             91.84 |

**Severe MNAR (digits 0–4 rarely labelled)**

| Teacher                                         |   Teacher acc. |   Supervised | Soft distillation   |   PPI | PPI-SVRG   |   PPI++ (tuned β) |   IPW PPI++ |
|:------------------------------------------------|---------------:|-------------:|:--------------------|------:|:-----------|------------------:|------------:|
| External, 300 labels                            |           91.5 |        77.77 | **92.01**           | 87.78 | 88.25      |             88.69 |       87.35 |
| External, 1k labels                             |           95   |        77.77 | **93.23**           | 91.44 | 91.11      |             91.48 |       88.41 |
| External, 3k labels                             |           97.6 |        77.77 | **94.39**           | 93.25 | 93.24      |             93.2  |       91.02 |
| External, 30k labels                            |           99.2 |        77.77 | 94.57               | 94.32 | **94.87**  |             94.27 |       93.24 |
| Cross-fit on student's own labels (legacy rule) |           89.6 |        77.77 | **88.81**           | 88.41 | 87.61      |             88.36 |       82.65 |
| External, 3k MNAR-biased                        |           91.7 |        77.77 | **90.31**           | 90.14 | 89.89      |             89.94 |       82.51 |

## Table 2. Key paired comparisons over the six teachers

Δ = treatment − control in accuracy points, per teacher; counts are teachers whose paired 95% test is significant after Holm adjustment over all cells of that question.

**Table 2a. Question (a): does the PPI correction help?**

| Question                                                      | MCAR: Δ range (pp)   | MCAR: better / worse / n.s.   | MNAR: Δ range (pp)   | MNAR: better / worse / n.s.   |
|:--------------------------------------------------------------|:---------------------|:------------------------------|:---------------------|:------------------------------|
| Does the teacher help? (soft distillation − supervised)       | +0.66 to +3.12       | 6 / 0 / 0                     | +11.04 to +16.80     | 6 / 0 / 0                     |
| Does the PPI correction help? (PPI − soft distillation)       | -1.31 to -0.13       | 0 / 6 / 0                     | -4.24 to -0.18       | 0 / 5 / 1                     |
| Does tuning β help PPI? (PPI++ − PPI)                         | -0.04 to +0.76       | 3 / 0 / 3                     | -0.20 to +0.91       | 1 / 1 / 4                     |
| Does tuned PPI beat distillation? (PPI++ − soft distillation) | -1.10 to -0.17       | 0 / 6 / 0                     | -3.32 to -0.30       | 0 / 6 / 0                     |
| Does IPW rescue PPI under MNAR? (IPW PPI++ − PPI++)           | —                    | —                             | -7.42 to -1.03       | 0 / 6 / 0                     |

**Table 2b. Question (b): does the SVRG snapshot help once its cost is counted?**

'Gain < 0.5 pp shown' counts teachers where a one-sided non-superiority test (Holm-adjusted) rejects 'the snapshot improves accuracy by ≥ 0.5 pp'; unlike a non-significant test, this is positive evidence of no useful gain. 'Largest upper bound' = largest one-sided 95% upper bound on the gain over the six teachers: no larger gain is supported anywhere. Oracle = PPI with the pool term averaged over 4,096 fresh images at the current parameters (16× less pool-term variance than 256, no staleness; ~8.5× the cost of PPI), an upper bound on any snapshot scheme.

| Question                                                                | MCAR: Δ range (pp)   | MCAR: better / worse / n.s.   | MCAR: gain < 0.5 pp shown   |   MCAR: largest upper bound | MNAR: Δ range (pp)   | MNAR: better / worse / n.s.   | MNAR: gain < 0.5 pp shown   |   MNAR: largest upper bound |
|:------------------------------------------------------------------------|:---------------------|:------------------------------|:----------------------------|----------------------------:|:---------------------|:------------------------------|:----------------------------|----------------------------:|
| Does the snapshot help at equal updates? (PPI-SVRG − PPI)               | -0.61 to +0.14       | 0 / 1 / 5                     | 6 / 6                       |                        0.24 | -0.81 to +0.55       | 1 / 0 / 5                     | 4 / 6                       |                        1.04 |
| Does the snapshot help at equal compute? (PPI-SVRG − PPI)               | -0.16 to +0.25       | 0 / 0 / 6                     | 5 / 6                       |                        0.44 | -0.35 to +1.23       | 1 / 0 / 5                     | 2 / 6                       |                        1.81 |
| Does the light snapshot help at equal compute? (light PPI-SVRG − PPI)   | -0.39 to -0.11       | 0 / 1 / 5                     | 6 / 6                       |                        0.17 | -0.44 to +0.20       | 0 / 0 / 6                     | 5 / 6                       |                        0.88 |
| Would a nearly noise-free pool term help? (oracle − PPI, equal updates) | -0.65 to +0.28       | 1 / 3 / 2                     | 6 / 6                       |                        0.37 | -0.45 to +0.42       | 1 / 1 / 4                     | 5 / 6                       |                        0.54 |

Per-teacher intervals and p-values: `all_paired_contrasts.csv`.

## Table 3. Question (b): cost of one update

Sample gradients = labelled batch + pool batch (+ snapshot anchor and stale gradients, amortised). CPU time: mean over all runs at 500 updates, 4 runs in parallel with 2 threads each, so compare ratios, not absolute times. PPI++ adds <1% (one forward pass over the validation labels every 25 updates).

| Method                                         |   Sample gradients per update | vs PPI   |   CPU ms per update |
|:-----------------------------------------------|------------------------------:|:---------|--------------------:|
| Supervised                                     |                           256 | 0.50×    |                13.3 |
| Soft distillation                              |                           512 | 1.00×    |                22.2 |
| PPI                                            |                           512 | 1.00×    |                22.4 |
| PPI-SVRG (original: m=256, k=1500, refresh 11) |                           650 | 1.27×    |                29   |
| PPI-SVRG (light: m=160, k=1050, refresh 11)    |                           513 | 1.00×    |                26.6 |

## Table 4. Question (a): gradient bias / per-step noise, relative to ‖g*‖

g* = true-label cross-entropy gradient over all 24,000 pool images (all labels are known in the simulation). Each cell: relative bias / relative noise, mean of 20 masks; lower is better. Bias persists across steps, noise averages out over steps. State = supervised model after that many updates (same parameters for every teacher).

| Setting   |   State | Teacher                                         | Labels only (supervised)   | Teacher only   | PPI, λ = 1 (original)   | PPI, λ = 0.38 (as trained)   | IPW PPI, λ = 0.38   |
|:----------|--------:|:------------------------------------------------|:---------------------------|:---------------|:------------------------|:-----------------------------|:--------------------|
| MCAR      |     100 | External, 300 labels                            | 0.40 / 0.99                | 0.67 / 1.04    | 0.35 / 1.51             | 0.35 / 1.01                  | —                   |
| MCAR      |     100 | External, 1k labels                             | 0.40 / 0.99                | 0.32 / 1.06    | 0.28 / 1.37             | 0.31 / 0.94                  | —                   |
| MCAR      |     100 | External, 3k labels                             | 0.40 / 0.99                | 0.16 / 1.13    | 0.16 / 1.27             | 0.27 / 0.85                  | —                   |
| MCAR      |     100 | External, 30k labels                            | 0.40 / 0.99                | 0.14 / 1.21    | 0.10 / 1.26             | 0.26 / 0.81                  | —                   |
| MCAR      |     100 | Cross-fit on student's own labels (legacy rule) | 0.40 / 0.99                | 0.16 / 1.08    | 0.22 / 1.28             | 0.28 / 0.89                  | —                   |
| MCAR      |     100 | External, 3k MNAR-biased                        | 0.40 / 0.99                | 2.33 / 1.29    | 0.43 / 1.72             | 0.34 / 1.02                  | —                   |
| MCAR      |     400 | External, 300 labels                            | 0.85 / 0.27                | 1.34 / 2.13    | 0.69 / 3.07             | 0.70 / 1.22                  | —                   |
| MCAR      |     400 | External, 1k labels                             | 0.85 / 0.27                | 0.65 / 1.93    | 0.58 / 2.59             | 0.66 / 1.04                  | —                   |
| MCAR      |     400 | External, 3k labels                             | 0.85 / 0.27                | 0.26 / 1.96    | 0.33 / 2.28             | 0.59 / 0.91                  | —                   |
| MCAR      |     400 | External, 30k labels                            | 0.85 / 0.27                | 0.20 / 2.11    | 0.15 / 2.23             | 0.56 / 0.87                  | —                   |
| MCAR      |     400 | Cross-fit on student's own labels (legacy rule) | 0.85 / 0.27                | 0.32 / 1.78    | 0.48 / 2.24             | 0.62 / 0.91                  | —                   |
| MCAR      |     400 | External, 3k MNAR-biased                        | 0.85 / 0.27                | 4.57 / 2.50    | 0.82 / 3.33             | 0.69 / 1.31                  | —                   |
| MNAR      |     100 | External, 300 labels                            | 0.99 / 0.10                | 0.07 / 0.21    | 0.16 / 0.24             | 0.67 / 0.12                  | 0.16 / 0.42         |
| MNAR      |     100 | External, 1k labels                             | 0.99 / 0.10                | 0.04 / 0.21    | 0.09 / 0.23             | 0.65 / 0.11                  | 0.15 / 0.41         |
| MNAR      |     100 | External, 3k labels                             | 0.99 / 0.10                | 0.01 / 0.21    | 0.04 / 0.22             | 0.63 / 0.11                  | 0.15 / 0.40         |
| MNAR      |     100 | External, 30k labels                            | 0.99 / 0.10                | 0.01 / 0.22    | 0.02 / 0.22             | 0.62 / 0.11                  | 0.14 / 0.39         |
| MNAR      |     100 | Cross-fit on student's own labels (legacy rule) | 0.99 / 0.10                | 0.26 / 0.19    | 0.25 / 0.20             | 0.70 / 0.11                  | 0.17 / 0.47         |
| MNAR      |     100 | External, 3k MNAR-biased                        | 0.99 / 0.10                | 0.23 / 0.20    | 0.22 / 0.21             | 0.69 / 0.11                  | 0.17 / 0.45         |
| MNAR      |     400 | External, 300 labels                            | 1.00 / 0.02                | 0.14 / 0.32    | 0.30 / 0.39             | 0.72 / 0.15                  | 0.57 / 0.23         |
| MNAR      |     400 | External, 1k labels                             | 1.00 / 0.02                | 0.07 / 0.30    | 0.18 / 0.35             | 0.68 / 0.13                  | 0.57 / 0.20         |
| MNAR      |     400 | External, 3k labels                             | 1.00 / 0.02                | 0.03 / 0.31    | 0.09 / 0.33             | 0.65 / 0.13                  | 0.56 / 0.17         |
| MNAR      |     400 | External, 30k labels                            | 1.00 / 0.02                | 0.02 / 0.32    | 0.04 / 0.33             | 0.63 / 0.12                  | 0.56 / 0.16         |
| MNAR      |     400 | Cross-fit on student's own labels (legacy rule) | 1.00 / 0.02                | 0.48 / 0.25    | 0.46 / 0.28             | 0.79 / 0.11                  | 0.59 / 0.30         |
| MNAR      |     400 | External, 3k MNAR-biased                        | 1.00 / 0.02                | 0.42 / 0.28    | 0.40 / 0.30             | 0.76 / 0.11                  | 0.59 / 0.27         |
