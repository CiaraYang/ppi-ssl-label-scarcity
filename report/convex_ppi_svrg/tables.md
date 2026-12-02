# SVRG snapshot on a convex PPI objective

Multinomial logistic regression on unit-norm pixels, L2 = 0.001, PPI λ = 1.0, minibatch 8, teacher = OOF cross-fit soft labels. 20 masks per setting. x-axis: effective passes = cumulative item gradients / (n + N); SVRG's snapshot passes are counted. Error is measured against the exact PPI solution θ̂ (L-BFGS) in units of the PPI standard error of the 10 mean centred pool logits. Learning rates tuned per solver on development masks 200–203 by suboptimality at 10 passes: {'mcar': {'sgd_const': 0.1, 'sgd_decay': 0.3, 'adam': 0.001, 'svrg': 0.3}, 'mnar_severe': {'sgd_const': 0.03, 'sgd_decay': 0.3, 'adam': 0.001, 'svrg': 0.3}}.

## MCAR

Labelled ESS 2401; θ̂ test accuracy 87.77%.

### Median suboptimality L(θ) − L(θ̂)

|                  |   1.0 |    2.0 |    5.0 |    10.0 |    20.0 |    50.0 |
|:-----------------|------:|-------:|-------:|--------:|--------:|--------:|
| SGD, constant lr | 0.1   | 0.024  | 0.0067 | 0.0051  | 0.005   | 0.0058  |
| SGD, 1/t decay   | 0.023 | 0.0088 | 0.0029 | 0.0019  | 0.00092 | 0.00037 |
| Adam             | 0.062 | 0.019  | 0.0078 | 0.0057  | 0.0046  | 0.0047  |
| SVRG (snapshot)  | 1.3   | 0.043  | 0.0077 | 3.7e-05 | 3e-09   | 0       |

### Median optimisation error / PPI standard error (max over the 10 functionals)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr |  7.63 |  7.37 |  7.49 |   6.53 |   6.65 |   6.93 |
| SGD, 1/t decay   |  6.61 |  6.3  |  3.79 |   3.57 |   2.62 |   1.79 |
| Adam             |  5.22 |  4.67 |  5.01 |   4.51 |   4.04 |   3.86 |
| SVRG (snapshot)  | 16.26 |  5.93 |  9.43 |   0.55 |   0    |   0    |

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
| SGD, constant lr | 83.11 | 85.27 | 86.97 |  87.42 |  87.36 |  87.41 |
| SGD, 1/t decay   | 85.53 | 86.53 | 87.22 |  87.57 |  87.68 |  87.69 |
| Adam             | 85.03 | 86.55 | 87.22 |  87.51 |  87.59 |  87.7  |
| SVRG (snapshot)  |  9.8  | 84.79 | 87.21 |  87.75 |  87.77 |  87.77 |

### Passes to reach ≤0.1 SE (censored at 50)

| Solver           |   Median passes to ≤0.1 SE | Masks reaching it   | Passes ratio vs SVRG (geo. mean, 95% CI)   | Masks SVRG faster   | Note                                                                 |
|:-----------------|---------------------------:|:--------------------|:-------------------------------------------|:--------------------|:---------------------------------------------------------------------|
| SGD, constant lr |                       50   | 0/20                | 4.34 [4.32, 4.35]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SGD, 1/t decay   |                       50   | 0/20                | 4.34 [4.32, 4.35]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| Adam             |                       50   | 0/20                | 4.34 [4.32, 4.35]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SVRG (snapshot)  |                       11.5 | 20/20               |                                            |                     |                                                                      |

## Severe MNAR (design-known class weights)

Labelled ESS 438; θ̂ test accuracy 84.69%.

### Median suboptimality L(θ) − L(θ̂)

|                  |   1.0 |   2.0 |    5.0 |    10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|-------:|--------:|-------:|-------:|
| SGD, constant lr |  0.6  | 0.31  | 0.096  | 0.038   |  0.025 | 0.038  |
| SGD, 1/t decay   |  0.15 | 0.097 | 0.048  | 0.03    |  0.015 | 0.0061 |
| Adam             |  0.23 | 0.14  | 0.078  | 0.051   |  0.041 | 0.043  |
| SVRG (snapshot)  |  1.4  | 0.07  | 0.0074 | 5.1e-05 |  6e-09 | 0      |

### Median optimisation error / PPI standard error (max over the 10 functionals)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr |  6.7  |  4.83 |  4.22 |   4.35 |   3.47 |   5.39 |
| SGD, 1/t decay   |  7.91 |  6.82 |  4.25 |   4.96 |   2.74 |   1.97 |
| Adam             |  3.61 |  2.54 |  2.14 |   2.07 |   1.8  |   2.27 |
| SVRG (snapshot)  |  9.01 |  2.34 |  3.37 |   0.16 |   0    |   0    |

### Masks with error ≤ 0.1 SE (%)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr |     0 |     0 |     0 |      0 |      0 |      0 |
| SGD, 1/t decay   |     0 |     0 |     0 |      0 |      0 |      0 |
| Adam             |     0 |     0 |     0 |      0 |      0 |      0 |
| SVRG (snapshot)  |     0 |     0 |     0 |     15 |    100 |    100 |

### Mean test accuracy (%)

|                  |   1.0 |   2.0 |   5.0 |   10.0 |   20.0 |   50.0 |
|:-----------------|------:|------:|------:|-------:|-------:|-------:|
| SGD, constant lr | 71.3  | 76.6  | 81.01 |  82.49 |  82.56 |  81.88 |
| SGD, 1/t decay   | 76.06 | 79.51 | 82.12 |  82.88 |  84.12 |  84.35 |
| Adam             | 81.61 | 83.58 | 84.4  |  84.77 |  84.72 |  84.93 |
| SVRG (snapshot)  |  9.8  | 82.75 | 84.37 |  84.69 |  84.69 |  84.69 |

### Passes to reach ≤0.1 SE (censored at 50)

| Solver           |   Median passes to ≤0.1 SE | Masks reaching it   | Passes ratio vs SVRG (geo. mean, 95% CI)   | Masks SVRG faster   | Note                                                                 |
|:-----------------|---------------------------:|:--------------------|:-------------------------------------------|:--------------------|:---------------------------------------------------------------------|
| SGD, constant lr |                       50   | 0/20                | 5.28 [4.86, 5.75]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SGD, 1/t decay   |                       50   | 0/20                | 5.28 [4.85, 5.75]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| Adam             |                       50   | 0/20                | 5.28 [4.85, 5.75]                          | 20.0                | control censored at budget counts as BUDGET (ratio is a lower bound) |
| SVRG (snapshot)  |                        9.5 | 20/20               |                                            |                     |                                                                      |
