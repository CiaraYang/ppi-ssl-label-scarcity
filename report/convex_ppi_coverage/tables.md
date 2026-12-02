# Coverage of PPI confidence intervals when the PPI objective is optimised inexactly

Convex PPI (λ = 1, multinomial logistic, L2 = 0.001), teacher fixed (mask 100, its labels removed from the population), 200 labelled resamples per setting. Nominal 95% CIs for the 10 mean centred logits, centred at the solver's estimate after a given number of effective passes (SVRG's snapshot passes counted). Coverage = share of (resample, functional) pairs whose CI contains the true value c_k(θ*), θ* fitted on the hidden true labels; Monte-Carlo SE of a coverage near 95% with 200 resamples ≈ 1.5 pp per functional (pairs within a resample are correlated).

## MCAR

Resamples: 200; mean labels 2163, mean ESS 2163.

| Estimator                   | Passes   |   Coverage (%) |   All 10 covered (%) |   Mean CI half-width |   Median opt. error / SE |
|:----------------------------|:---------|---------------:|---------------------:|---------------------:|-------------------------:|
| Exact PPI solution (L-BFGS) | exact    |           94.6 |                 59.5 |                0.45  |                     0    |
| SGD, constant lr            | 5.0      |           52.3 |                  0.5 |                0.45  |                     4.91 |
| SGD, constant lr            | 10.0     |           51.5 |                  0.5 |                0.45  |                     5.11 |
| SGD, constant lr            | 20.0     |           52   |                  1.5 |                0.45  |                     4.82 |
| Adam                        | 5.0      |           94.4 |                 57.5 |                0.449 |                     1.78 |
| Adam                        | 10.0     |           91.2 |                 42.5 |                0.449 |                     1.66 |
| Adam                        | 20.0     |           88.8 |                 36.5 |                0.449 |                     1.55 |
| SVRG (snapshot)             | 5.0      |           91.9 |                 44   |                0.449 |                     1.02 |
| SVRG (snapshot)             | 10.0     |           94.4 |                 58.5 |                0.45  |                     0.07 |
| SVRG (snapshot)             | 20.0     |           94.6 |                 59.5 |                0.45  |                     0    |

Exact-solution coverage by functional (%): class 0 98, class 1 94, class 2 96, class 3 100, class 4 80, class 5 93, class 6 92, class 7 98, class 8 99, class 9 96

## Severe MNAR (design-known class weights)

Resamples: 200; mean labels 1954, mean ESS 360.

| Estimator                   | Passes   |   Coverage (%) |   All 10 covered (%) |   Mean CI half-width |   Median opt. error / SE |
|:----------------------------|:---------|---------------:|---------------------:|---------------------:|-------------------------:|
| Exact PPI solution (L-BFGS) | exact    |           83.2 |                 23.5 |                1.157 |                     0    |
| SGD, constant lr            | 5.0      |           79.1 |                 12.5 |                1.156 |                     2.69 |
| SGD, constant lr            | 10.0     |           73   |                  5   |                1.156 |                     2.8  |
| SGD, constant lr            | 20.0     |           67.2 |                  1.5 |                1.157 |                     2.82 |
| Adam                        | 5.0      |           99.2 |                 92.5 |                1.156 |                     2.21 |
| Adam                        | 10.0     |           98.2 |                 84   |                1.156 |                     1.98 |
| Adam                        | 20.0     |           95.4 |                 65.5 |                1.156 |                     1.58 |
| SVRG (snapshot)             | 5.0      |           86   |                 29.5 |                1.156 |                     0.52 |
| SVRG (snapshot)             | 10.0     |           83.7 |                 25   |                1.157 |                     0.05 |
| SVRG (snapshot)             | 20.0     |           83.3 |                 24   |                1.157 |                     0    |

Exact-solution coverage by functional (%): class 0 92, class 1 75, class 2 90, class 3 97, class 4 82, class 5 79, class 6 84, class 7 77, class 8 62, class 9 94
