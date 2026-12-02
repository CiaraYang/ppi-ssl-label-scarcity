# SVRG snapshot on a convex PPI objective

Multinomial logistic regression on unit-norm pixels, L2 = 0.001, PPI λ = 0.5, minibatch 8, teacher = OOF cross-fit soft labels. 20 masks per setting. x-axis: effective passes = cumulative item gradients / (n + N); SVRG's snapshot passes are counted. Error is measured against the exact PPI solution θ̂ (L-BFGS) in units of the PPI standard error of the 10 mean centred pool logits. Learning rates tuned per solver on development masks 200–203 by suboptimality at 10 passes: {'mcar': {'sgd_const': 0.03, 'sgd_decay': 0.3, 'adam': 0.001, 'svrg': 0.3}, 'mnar_severe': {'sgd_const': 0.03, 'sgd_decay': 0.3, 'adam': 0.001, 'svrg': 0.1}}.

## MCAR

Labelled ESS 2401; θ̂ test accuracy 87.64%.

### Median suboptimality L(θ) − L(θ̂)

|                  |   1.0 |   2.0 |    5.0 |    10.0 |    20.0 |    50.0 |
|:-----------------|------:|------:|-------:|--------:|--------:|--------:|
| SGD, constant lr | 0.5   | 0.23  | 0.042  | 0.0072  | 0.0024  | 0.0026  |
| SGD, 1/t decay   | 0.028 | 0.012 | 0.0042 | 0.0026  | 0.0014  | 0.00051 |
| Adam             | 0.1   | 0.032 | 0.01   | 0.0074  | 0.0061  | 0.0057  |
| SVRG (snapshot)  | 1.3   | 0.05  | 0.016  | 0.00025 | 5.5e-08 | 0       |

### Median optimisation error / PPI standard error (max over the 10 functionals)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr | 11.96 |  8.97 |  4.21 |   3.8  |   4.26 |   3.99 |
| SGD, 1/t decay   |  8.74 |  7.53 |  4.64 |   4.29 |   2.67 |   1.74 |
| Adam             |  5.45 |  5.43 |  4.96 |   4.87 |   4.67 |   4.45 |
| SVRG (snapshot)  | 15.61 | 10.76 | 11.52 |   1.57 |   0.02 |   0    |

### Masks with error ≤ 0.1 SE (%)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr |     0 |     0 |     0 |      0 |      0 |      0 |
| SGD, 1/t decay   |     0 |     0 |     0 |      0 |      0 |      0 |
| Adam             |     0 |     0 |     0 |      0 |      0 |      0 |
| SVRG (snapshot)  |     0 |     0 |     0 |      0 |    100 |    100 |

### Mean test accuracy (%)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr | 76.85 | 81.14 | 84.71 |  86.46 |  87.28 |  87.51 |
| SGD, 1/t decay   | 84.84 | 86.19 | 87.08 |  87.36 |  87.54 |  87.55 |
| Adam             | 83.95 | 85.9  | 86.97 |  87.16 |  87.36 |  87.33 |
| SVRG (snapshot)  |  9.8  | 84.25 | 86.63 |  87.61 |  87.64 |  87.64 |

### Passes to reach ≤0.1 SE (censored at 50)

| Solver           |   Median passes to ≤0.1 SE | Masks reaching it   | Passes ratio vs SVRG (geo. mean, 95% CI)   | Masks SVRG faster   | Note                                                                 |
|:-----------------|---------------------------:|:--------------------|:-------------------------------------------|:--------------------|:---------------------------------------------------------------------|
| SGD, constant lr |                      50    | 0/20                | 3.68 [3.45, 3.92]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SGD, 1/t decay   |                      50    | 0/20                | 3.68 [3.45, 3.92]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| Adam             |                      50    | 0/20                | 3.68 [3.45, 3.92]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SVRG (snapshot)  |                      12.75 | 20/20               |                                            |                     |                                                                      |

## Severe MNAR (design-known class weights)

Labelled ESS 438; θ̂ test accuracy 85.63%.

### Median suboptimality L(θ) − L(θ̂)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |    20.0 |    50.0 |
|:-----------------|------:|------:|------:|-------:|--------:|--------:|
| SGD, constant lr |  0.57 | 0.27  | 0.073 | 0.025  | 0.017   | 0.023   |
| SGD, 1/t decay   |  0.13 | 0.071 | 0.031 | 0.016  | 0.0084  | 0.0034  |
| Adam             |  0.31 | 0.16  | 0.066 | 0.039  | 0.03    | 0.028   |
| SVRG (snapshot)  |  1.4  | 0.34  | 0.05  | 0.0043 | 0.00011 | 1.4e-08 |

### Median optimisation error / PPI standard error (max over the 10 functionals)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr |  9.11 |  6.74 |  5.52 |   5.52 |   5.25 |   5.52 |
| SGD, 1/t decay   | 11.69 | 10.7  |  6.44 |   5.04 |   3.09 |   2.19 |
| Adam             |  5.42 |  4.45 |  3.61 |   3.16 |   2.88 |   3.1  |
| SVRG (snapshot)  | 11.01 |  7.51 |  9.64 |   1.86 |   0.11 |   0    |

### Masks with error ≤ 0.1 SE (%)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr |     0 |     0 |     0 |      0 |      0 |      0 |
| SGD, 1/t decay   |     0 |     0 |     0 |      0 |      0 |      0 |
| Adam             |     0 |     0 |     0 |      0 |      0 |      0 |
| SVRG (snapshot)  |     0 |     0 |     0 |      0 |     50 |    100 |

### Mean test accuracy (%)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr | 70.65 | 77.32 | 82.03 |  83.71 |  84.28 |  83.74 |
| SGD, 1/t decay   | 77.32 | 80.76 | 83.91 |  84.66 |  85.14 |  85.42 |
| Adam             | 78.82 | 82.43 | 84    |  84.72 |  84.89 |  84.92 |
| SVRG (snapshot)  |  9.8  | 78.19 | 82.67 |  85.11 |  85.58 |  85.63 |

### Passes to reach ≤0.1 SE (censored at 50)

| Solver           |   Median passes to ≤0.1 SE | Masks reaching it   | Passes ratio vs SVRG (geo. mean, 95% CI)   | Masks SVRG faster   | Note                                                                 |
|:-----------------|---------------------------:|:--------------------|:-------------------------------------------|:--------------------|:---------------------------------------------------------------------|
| SGD, constant lr |                         50 | 0/20                | 2.78 [2.67, 2.88]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SGD, 1/t decay   |                         50 | 0/20                | 2.78 [2.66, 2.88]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| Adam             |                         50 | 0/20                | 2.78 [2.67, 2.88]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SVRG (snapshot)  |                         18 | 20/20               |                                            |                     |                                                                      |
