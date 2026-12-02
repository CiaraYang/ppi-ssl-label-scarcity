# Coverage of PPI confidence intervals when the PPI objective is optimised inexactly

Convex PPI (λ = 1, multinomial logistic, L2 = 0.001), teacher fixed (mask 100, its labels removed from the population), 200 labelled resamples per setting. Nominal 95% CIs for the 10 mean centred logits (sandwich SE, Hessian computed per resample at the exact solution), centred at the solver's estimate after a given number of effective passes (SVRG's snapshot passes counted). Coverage = share of (resample, functional) pairs whose CI contains the true value c_k(θ*), θ* fitted on the hidden true labels; Monte-Carlo SE of a coverage near 95% with 200 resamples ≈ 1.5 pp per functional (pairs within a resample are correlated).

## MCAR

Resamples: 200; mean labels 2163, mean ESS 2163.

| Estimator                   | Passes   |   Coverage (%) |   All 10 covered (%) |   Mean CI half-width |   Median opt. error / SE |
|:----------------------------|:---------|---------------:|---------------------:|---------------------:|-------------------------:|
| Exact PPI solution (L-BFGS) | exact    |           96.3 |                 65.5 |                0.481 |                     0    |
| SGD, constant lr            | 5.0      |           54.4 |                  0   |                0.481 |                     4.74 |
| SGD, constant lr            | 10.0     |           54.1 |                  1   |                0.481 |                     4.67 |
| SGD, constant lr            | 20.0     |           53.7 |                  0   |                0.481 |                     4.6  |
| Adam                        | 5.0      |           94.7 |                 58.5 |                0.481 |                     1.66 |
| Adam                        | 10.0     |           92.6 |                 45.5 |                0.481 |                     1.57 |
| Adam                        | 20.0     |           91.3 |                 40   |                0.481 |                     1.54 |
| SVRG (snapshot)             | 5.0      |           94.2 |                 52.5 |                0.481 |                     0.98 |
| SVRG (snapshot)             | 10.0     |           96.3 |                 66.5 |                0.481 |                     0.06 |
| SVRG (snapshot)             | 20.0     |           96.3 |                 65.5 |                0.481 |                     0    |

Exact-solution coverage by functional (%): class 0 98, class 1 96, class 2 95, class 3 98, class 4 96, class 5 95, class 6 98, class 7 96, class 8 96, class 9 98

## Severe MNAR (design-known class weights)

Resamples: 200; mean labels 1954, mean ESS 360.

| Estimator                   | Passes   |   Coverage (%) |   All 10 covered (%) |   Mean CI half-width |   Median opt. error / SE |
|:----------------------------|:---------|---------------:|---------------------:|---------------------:|-------------------------:|
| Exact PPI solution (L-BFGS) | exact    |           92   |                 42   |                1.745 |                     0    |
| SGD, constant lr            | 5.0      |           90.2 |                 41   |                1.745 |                     2.06 |
| SGD, constant lr            | 10.0     |           84.7 |                 19.5 |                1.745 |                     2.06 |
| SGD, constant lr            | 20.0     |           81   |                 15   |                1.745 |                     2.04 |
| Adam                        | 5.0      |           99.8 |                 98.5 |                1.745 |                     1.66 |
| Adam                        | 10.0     |           99.5 |                 95   |                1.745 |                     1.47 |
| Adam                        | 20.0     |           97.9 |                 79.5 |                1.745 |                     1.19 |
| SVRG (snapshot)             | 5.0      |           93.9 |                 51   |                1.745 |                     0.4  |
| SVRG (snapshot)             | 10.0     |           92.4 |                 43.5 |                1.745 |                     0.03 |
| SVRG (snapshot)             | 20.0     |           92   |                 42   |                1.745 |                     0    |

Exact-solution coverage by functional (%): class 0 92, class 1 88, class 2 92, class 3 93, class 4 94, class 5 94, class 6 93, class 7 90, class 8 92, class 9 94
