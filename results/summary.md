# Summary tables
Paired 95% t intervals over 20 masks; (k/20) = masks where the first method is higher.

## MLP: mean test accuracy (%) by updates

| arm           |   ('mcar', 200) |   ('mcar', 350) |   ('mcar', 500) |   ('mcar', 1000) |   ('mnar_severe', 200) |   ('mnar_severe', 350) |   ('mnar_severe', 500) |   ('mnar_severe', 1000) |
|:--------------|----------------:|----------------:|----------------:|-----------------:|-----------------------:|-----------------------:|-----------------------:|------------------------:|
| alpha_svrg    |           94.95 |           95.42 |           95.9  |            96.35 |                  89.3  |                  89.7  |                  89.83 |                   89.85 |
| brier_ppi     |           94.82 |           95.33 |           95.46 |            96.03 |                  89.19 |                  89.85 |                  89.73 |                   90.14 |
| gyx_light     |           94    |           92.62 |           94.35 |            94.43 |                  81.56 |                  86.15 |                  88.05 |                   88.77 |
| gyx_standard  |           94.15 |           92.95 |           94.66 |            94.99 |                  83.34 |                  87.9  |                  88.16 |                   88.29 |
| labelled_svrg |           95.25 |           95.55 |           95.91 |            96.33 |                  89.46 |                  89.71 |                  89.87 |                   89.99 |
| ppi           |           95.22 |           95.63 |           96.06 |            96.33 |                  89.51 |                  89.75 |                  89.85 |                   90.04 |
| ppi_strat     |           95.1  |           95.49 |           95.83 |            96.24 |                  89.37 |                  89.91 |                  90.04 |                   90.32 |
| ppi_unbounded |           91.57 |           92.7  |           93.05 |            92.39 |                  88.02 |                  88.64 |                  88.52 |                   87.07 |
| ppi_w05       |           95.22 |           95.64 |           95.87 |            96.32 |                  89.48 |                  89.68 |                  89.95 |                   90.1  |
| soft_distill  |           95.38 |           95.74 |           96    |            96.34 |                  89.65 |                  89.61 |                  89.93 |                   90.17 |
| svrg_pool     |           94.62 |           95.06 |           95.22 |            95.64 |                  89.13 |                  89.2  |                  89.62 |                   89.71 |

## MLP: accuracy difference vs Bounded PPI (pp)

| setting     | method                        | comparison   | 200 updates                  | 350 updates                  | 500 updates                  |
|:------------|:------------------------------|:-------------|:-----------------------------|:-----------------------------|:-----------------------------|
| MCAR        | alpha-SVRG                    | same budget  | -0.69 [-0.89, -0.50] (1/20)  | -0.55 [-0.71, -0.38] (1/20)  | -0.25 [-0.36, -0.13] (3/20)  |
| MCAR        | alpha-SVRG                    | same updates | -0.27 [-0.47, -0.08] (4/20)  | -0.21 [-0.38, -0.05] (4/20)  | -0.16 [-0.33, +0.00] (7/20)  |
| MCAR        | PPI, Brier loss               | same updates | -0.40 [-0.55, -0.25] (1/20)  | -0.30 [-0.50, -0.11] (6/20)  | -0.59 [-0.80, -0.39] (2/20)  |
| MCAR        | PPI-SVRG (archived, light)    | same budget  | -1.21 [-1.42, -1.01] (0/20)  | -3.01 [-3.54, -2.48] (0/20)  | -1.71 [-1.98, -1.43] (0/20)  |
| MCAR        | PPI-SVRG (archived, light)    | same updates | -1.21 [-1.44, -0.98] (0/20)  | -3.01 [-3.54, -2.48] (0/20)  | -1.71 [-1.98, -1.43] (0/20)  |
| MCAR        | PPI-SVRG (archived, standard) | same budget  | -1.18 [-1.48, -0.88] (1/20)  | -2.81 [-3.38, -2.24] (0/20)  | -1.43 [-1.70, -1.16] (0/20)  |
| MCAR        | PPI-SVRG (archived, standard) | same updates | -1.07 [-1.30, -0.83] (0/20)  | -2.69 [-3.24, -2.13] (0/20)  | -1.40 [-1.67, -1.12] (0/20)  |
| MCAR        | SVRG on labelled term         | same budget  | -0.45 [-0.65, -0.25] (4/20)  | -0.52 [-0.70, -0.33] (1/20)  | -0.48 [-0.61, -0.35] (1/20)  |
| MCAR        | SVRG on labelled term         | same updates | +0.04 [-0.13, +0.20] (11/20) | -0.08 [-0.25, +0.08] (9/20)  | -0.14 [-0.30, +0.01] (7/20)  |
| MCAR        | PPI, stratified batch         | same updates | -0.12 [-0.31, +0.07] (7/20)  | -0.14 [-0.29, +0.02] (5/20)  | -0.23 [-0.36, -0.09] (6/20)  |
| MCAR        | Original PPI (unbounded)      | same updates | -3.65 [-3.84, -3.45] (0/20)  | -2.94 [-3.10, -2.77] (0/20)  | -3.01 [-3.17, -2.85] (0/20)  |
| MCAR        | PPI, class weights^0.5        | same updates | +0.00 [-0.15, +0.16] (9/20)  | +0.00 [-0.12, +0.13] (10/20) | -0.19 [-0.32, -0.06] (5/20)  |
| MCAR        | Soft distillation             | same updates | +0.16 [-0.01, +0.32] (14/20) | +0.11 [-0.02, +0.25] (13/20) | -0.05 [-0.20, +0.09] (7/20)  |
| MCAR        | SVRG on pool term             | same budget  | -1.02 [-1.19, -0.85] (0/20)  | -0.91 [-1.07, -0.75] (0/20)  | -0.92 [-1.11, -0.74] (0/20)  |
| MCAR        | SVRG on pool term             | same updates | -0.60 [-0.80, -0.40] (2/20)  | -0.57 [-0.73, -0.42] (2/20)  | -0.84 [-1.06, -0.61] (1/20)  |
| Severe MNAR | alpha-SVRG                    | same budget  | -0.16 [-0.69, +0.36] (6/20)  | -0.14 [-0.56, +0.29] (11/20) | -0.14 [-0.45, +0.16] (8/20)  |
| Severe MNAR | alpha-SVRG                    | same updates | -0.22 [-0.75, +0.32] (8/20)  | -0.04 [-0.42, +0.34] (10/20) | -0.02 [-0.52, +0.48] (9/20)  |
| Severe MNAR | PPI, Brier loss               | same updates | -0.32 [-0.79, +0.15] (9/20)  | +0.10 [-0.44, +0.64] (12/20) | -0.12 [-0.64, +0.40] (8/20)  |
| Severe MNAR | PPI-SVRG (archived, light)    | same budget  | -7.89 [-10.24, -5.54] (1/20) | -3.60 [-5.25, -1.95] (1/20)  | -1.80 [-2.81, -0.79] (4/20)  |
| Severe MNAR | PPI-SVRG (archived, light)    | same updates | -7.95 [-10.27, -5.63] (2/20) | -3.60 [-5.25, -1.95] (1/20)  | -1.80 [-2.81, -0.79] (4/20)  |
| Severe MNAR | PPI-SVRG (archived, standard) | same budget  | -6.39 [-7.94, -4.85] (0/20)  | -1.76 [-2.61, -0.90] (3/20)  | -1.61 [-2.43, -0.78] (6/20)  |
| Severe MNAR | PPI-SVRG (archived, standard) | same updates | -6.17 [-7.66, -4.69] (0/20)  | -1.85 [-2.73, -0.97] (3/20)  | -1.69 [-2.58, -0.81] (4/20)  |
| Severe MNAR | SVRG on labelled term         | same budget  | -0.23 [-0.79, +0.33] (7/20)  | -0.40 [-0.77, -0.04] (4/20)  | -0.05 [-0.51, +0.42] (9/20)  |
| Severe MNAR | SVRG on labelled term         | same updates | -0.05 [-0.38, +0.29] (9/20)  | -0.04 [-0.41, +0.33] (10/20) | +0.03 [-0.34, +0.39] (8/20)  |
| Severe MNAR | PPI, stratified batch         | same updates | -0.14 [-0.59, +0.32] (8/20)  | +0.16 [-0.19, +0.52] (12/20) | +0.19 [-0.14, +0.53] (11/20) |
| Severe MNAR | Original PPI (unbounded)      | same updates | -1.49 [-1.97, -1.01] (2/20)  | -1.10 [-1.52, -0.69] (3/20)  | -1.33 [-1.70, -0.96] (0/20)  |
| Severe MNAR | PPI, class weights^0.5        | same updates | -0.03 [-0.43, +0.37] (9/20)  | -0.07 [-0.49, +0.35] (10/20) | +0.10 [-0.27, +0.48] (9/20)  |
| Severe MNAR | Soft distillation             | same updates | +0.13 [-0.20, +0.47] (13/20) | -0.14 [-0.49, +0.21] (8/20)  | +0.08 [-0.21, +0.36] (11/20) |
| Severe MNAR | SVRG on pool term             | same budget  | -0.33 [-0.92, +0.26] (7/20)  | -0.64 [-1.11, -0.18] (6/20)  | -0.35 [-0.71, +0.00] (6/20)  |
| Severe MNAR | SVRG on pool term             | same updates | -0.38 [-0.93, +0.17] (6/20)  | -0.55 [-0.96, -0.14] (7/20)  | -0.23 [-0.76, +0.30] (8/20)  |

## MLP: accuracy difference vs Soft distillation (pp)

| setting     | method                        | comparison   | 200 updates                  | 350 updates                  | 500 updates                  |
|:------------|:------------------------------|:-------------|:-----------------------------|:-----------------------------|:-----------------------------|
| MCAR        | alpha-SVRG                    | same budget  | -0.87 [-1.06, -0.69] (0/20)  | -0.69 [-0.83, -0.56] (0/20)  | -0.32 [-0.44, -0.19] (3/20)  |
| MCAR        | alpha-SVRG                    | same updates | -0.43 [-0.61, -0.25] (4/20)  | -0.33 [-0.50, -0.16] (5/20)  | -0.11 [-0.27, +0.05] (7/20)  |
| MCAR        | PPI, Brier loss               | same updates | -0.56 [-0.74, -0.38] (0/20)  | -0.42 [-0.60, -0.23] (6/20)  | -0.54 [-0.79, -0.28] (4/20)  |
| MCAR        | PPI-SVRG (archived, light)    | same budget  | -1.38 [-1.60, -1.17] (0/20)  | -3.12 [-3.63, -2.61] (0/20)  | -1.65 [-1.92, -1.39] (0/20)  |
| MCAR        | PPI-SVRG (archived, light)    | same updates | -1.37 [-1.61, -1.14] (0/20)  | -3.12 [-3.63, -2.61] (0/20)  | -1.65 [-1.92, -1.39] (0/20)  |
| MCAR        | PPI-SVRG (archived, standard) | same budget  | -1.36 [-1.61, -1.11] (0/20)  | -2.93 [-3.51, -2.34] (0/20)  | -1.50 [-1.79, -1.22] (0/20)  |
| MCAR        | PPI-SVRG (archived, standard) | same updates | -1.23 [-1.52, -0.93] (1/20)  | -2.80 [-3.34, -2.26] (0/20)  | -1.34 [-1.60, -1.09] (0/20)  |
| MCAR        | SVRG on labelled term         | same budget  | -0.70 [-0.92, -0.47] (2/20)  | -0.61 [-0.80, -0.42] (1/20)  | -0.47 [-0.61, -0.33] (1/20)  |
| MCAR        | SVRG on labelled term         | same updates | -0.12 [-0.33, +0.08] (6/20)  | -0.19 [-0.33, -0.06] (4/20)  | -0.09 [-0.24, +0.07] (8/20)  |
| MCAR        | Bounded PPI                   | same updates | -0.16 [-0.32, +0.01] (6/20)  | -0.11 [-0.25, +0.02] (7/20)  | +0.05 [-0.09, +0.20] (12/20) |
| MCAR        | PPI, stratified batch         | same updates | -0.28 [-0.51, -0.05] (6/20)  | -0.25 [-0.41, -0.09] (4/20)  | -0.17 [-0.33, -0.02] (5/20)  |
| MCAR        | Original PPI (unbounded)      | same updates | -3.81 [-3.99, -3.62] (0/20)  | -3.05 [-3.22, -2.88] (0/20)  | -2.96 [-3.09, -2.82] (0/20)  |
| MCAR        | PPI, class weights^0.5        | same updates | -0.16 [-0.38, +0.06] (7/20)  | -0.11 [-0.24, +0.02] (6/20)  | -0.13 [-0.31, +0.04] (6/20)  |
| MCAR        | SVRG on pool term             | same budget  | -1.20 [-1.35, -1.05] (0/20)  | -1.05 [-1.18, -0.93] (0/20)  | -0.99 [-1.20, -0.79] (0/20)  |
| MCAR        | SVRG on pool term             | same updates | -0.76 [-0.95, -0.56] (1/20)  | -0.68 [-0.83, -0.54] (0/20)  | -0.78 [-0.96, -0.60] (0/20)  |
| Severe MNAR | alpha-SVRG                    | same budget  | -0.55 [-1.08, -0.02] (5/20)  | -0.32 [-0.79, +0.15] (10/20) | -0.48 [-0.92, -0.05] (6/20)  |
| Severe MNAR | alpha-SVRG                    | same updates | -0.35 [-0.91, +0.21] (7/20)  | +0.09 [-0.24, +0.43] (12/20) | -0.10 [-0.44, +0.25] (8/20)  |
| Severe MNAR | PPI, Brier loss               | same updates | -0.46 [-0.96, +0.05] (10/20) | +0.24 [-0.19, +0.66] (13/20) | -0.20 [-0.61, +0.22] (10/20) |
| Severe MNAR | PPI-SVRG (archived, light)    | same budget  | -7.91 [-10.08, -5.74] (1/20) | -3.46 [-5.16, -1.76] (3/20)  | -1.88 [-2.83, -0.92] (4/20)  |
| Severe MNAR | PPI-SVRG (archived, light)    | same updates | -8.08 [-10.36, -5.81] (1/20) | -3.46 [-5.16, -1.76] (3/20)  | -1.88 [-2.83, -0.92] (4/20)  |
| Severe MNAR | PPI-SVRG (archived, standard) | same budget  | -6.60 [-8.17, -5.04] (0/20)  | -2.09 [-2.94, -1.25] (3/20)  | -1.85 [-2.70, -1.00] (3/20)  |
| Severe MNAR | PPI-SVRG (archived, standard) | same updates | -6.31 [-7.77, -4.84] (0/20)  | -1.71 [-2.43, -0.99] (2/20)  | -1.77 [-2.66, -0.88] (4/20)  |
| Severe MNAR | SVRG on labelled term         | same budget  | -0.44 [-1.09, +0.22] (7/20)  | -0.22 [-0.62, +0.18] (7/20)  | -0.32 [-0.77, +0.14] (6/20)  |
| Severe MNAR | SVRG on labelled term         | same updates | -0.18 [-0.57, +0.21] (6/20)  | +0.10 [-0.27, +0.47] (10/20) | -0.05 [-0.29, +0.18] (9/20)  |
| Severe MNAR | Bounded PPI                   | same updates | -0.13 [-0.47, +0.20] (7/20)  | +0.14 [-0.21, +0.49] (12/20) | -0.08 [-0.36, +0.21] (9/20)  |
| Severe MNAR | PPI, stratified batch         | same updates | -0.27 [-0.81, +0.27] (8/20)  | +0.30 [-0.05, +0.66] (13/20) | +0.12 [-0.11, +0.34] (12/20) |
| Severe MNAR | Original PPI (unbounded)      | same updates | -1.62 [-2.20, -1.04] (0/20)  | -0.97 [-1.23, -0.71] (0/20)  | -1.41 [-1.79, -1.03] (1/20)  |
| Severe MNAR | PPI, class weights^0.5        | same updates | -0.17 [-0.58, +0.24] (8/20)  | +0.07 [-0.29, +0.43] (8/20)  | +0.03 [-0.31, +0.36] (10/20) |
| Severe MNAR | SVRG on pool term             | same budget  | -0.72 [-1.26, -0.18] (4/20)  | -0.83 [-1.32, -0.34] (4/20)  | -0.69 [-1.11, -0.27] (4/20)  |
| Severe MNAR | SVRG on pool term             | same updates | -0.52 [-1.08, +0.04] (8/20)  | -0.41 [-0.76, -0.06] (5/20)  | -0.31 [-0.66, +0.04] (7/20)  |

## Gradient noise: tr Cov relative to bounded PPI (mean over masks)

|                                  |   100 |   200 |   350 |   500 |
|:---------------------------------|------:|------:|------:|------:|
| ('mcar', 'both')                 |  1.05 |  1.2  |  1.15 |  1.14 |
| ('mcar', 'labelled_svrg')        |  1.13 |  1.19 |  1.14 |  1.16 |
| ('mcar', 'pool_svrg')            |  0.91 |  1.04 |  0.99 |  0.98 |
| ('mnar_severe', 'both')          |  0.72 |  0.81 |  0.62 |  0.6  |
| ('mnar_severe', 'labelled_svrg') |  1.1  |  1.1  |  1    |  0.99 |
| ('mnar_severe', 'pool_svrg')     |  0.64 |  0.69 |  0.63 |  0.61 |

## Convex PPI: passes until within 0.1 SE of the exact solution (censored at 50)

| setting     |   lambda | solver            |   median passes | masks reaching   |
|:------------|---------:|:------------------|----------------:|:-----------------|
| MCAR        |      0.5 | Adam              |           50    | 0/20             |
| MCAR        |      0.5 | SGD (constant lr) |           50    | 0/20             |
| MCAR        |      0.5 | SGD (1/t decay)   |           50    | 0/20             |
| MCAR        |      0.5 | SVRG              |           11.75 | 20/20            |
| MCAR        |      1   | Adam              |           50    | 0/20             |
| MCAR        |      1   | SGD (constant lr) |           50    | 0/20             |
| MCAR        |      1   | SGD (1/t decay)   |           50    | 0/20             |
| MCAR        |      1   | SVRG              |           11.5  | 20/20            |
| Severe MNAR |      0.5 | Adam              |           50    | 0/20             |
| Severe MNAR |      0.5 | SGD (constant lr) |           50    | 0/20             |
| Severe MNAR |      0.5 | SGD (1/t decay)   |           50    | 0/20             |
| Severe MNAR |      0.5 | SVRG              |           21.5  | 20/20            |
| Severe MNAR |      1   | Adam              |           50    | 0/20             |
| Severe MNAR |      1   | SGD (constant lr) |           50    | 0/20             |
| Severe MNAR |      1   | SGD (1/t decay)   |           50    | 0/20             |
| Severe MNAR |      1   | SVRG              |            8    | 20/20            |

## Convex PPI: CI coverage (%)

|                     |   mcar |   mnar_severe |
|:--------------------|-------:|--------------:|
| ('adam', 5.0)       |   68.2 |          74.9 |
| ('adam', 10.0)      |   67.9 |          73.8 |
| ('adam', 20.0)      |   72.4 |          74.8 |
| ('exact', 0.0)      |   96.2 |          87.1 |
| ('sgd_const', 5.0)  |   51.6 |          69.2 |
| ('sgd_const', 10.0) |   50.2 |          65.6 |
| ('sgd_const', 20.0) |   50.2 |          61.6 |
| ('svrg', 5.0)       |   51.6 |          75.8 |
| ('svrg', 10.0)      |   95.7 |          87   |
| ('svrg', 20.0)      |   96.2 |          87.1 |

## Logistic regression, exact solutions (mean test metrics)

|                                    |   mcar |   mnar_severe |
|:-----------------------------------|-------:|--------------:|
| labelled_only_accuracy_pct         |  87.27 |         84.69 |
| labelled_only_low_group_recall_pct |  90.42 |         83.93 |
| soft_distill_accuracy_pct          |  88.95 |         86.32 |
| soft_distill_low_group_recall_pct  |  91.25 |         83.4  |
| ppi_lam1_accuracy_pct              |  87.88 |         83.78 |
| ppi_lam1_low_group_recall_pct      |  90.67 |         87.34 |
| ppi_lam05_accuracy_pct             |  87.74 |         85.16 |
| ppi_lam05_low_group_recall_pct     |  90.67 |         86.72 |

| setting     | method    | metric               | minus soft distillation      |
|:------------|:----------|:---------------------|:-----------------------------|
| Severe MNAR | ppi_lam1  | accuracy_pct         | -2.54 [-3.35, -1.73] (0/20)  |
| Severe MNAR | ppi_lam1  | low_group_recall_pct | +3.93 [+3.43, +4.44] (20/20) |
| Severe MNAR | ppi_lam05 | accuracy_pct         | -1.16 [-1.51, -0.81] (0/20)  |
| Severe MNAR | ppi_lam05 | low_group_recall_pct | +3.32 [+2.81, +3.83] (20/20) |
| MCAR        | ppi_lam1  | accuracy_pct         | -1.07 [-1.15, -0.99] (0/20)  |
| MCAR        | ppi_lam1  | low_group_recall_pct | -0.57 [-0.67, -0.47] (1/20)  |
| MCAR        | ppi_lam05 | accuracy_pct         | -1.20 [-1.27, -1.14] (0/20)  |
| MCAR        | ppi_lam05 | low_group_recall_pct | -0.57 [-0.66, -0.48] (0/20)  |
