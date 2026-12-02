# Equal-label-budget study: PPI vs soft distillation with a pool-wide OOF cross-fit teacher

Every arm uses only the student's visible training labels; the teacher is trained on those labels with 5 label-independent folds of the 24,000-image pool, so every training image has exactly one out-of-fold prediction. Soft distillation and PPI read identical teacher logits, initialisation, batch order, updates and β schedule. 20 label masks per setting; paired 95% t intervals over masks.

## Table 1. Labels and cross-fit teacher (means over masks)

| Setting     |   Visible train labels |   of which digits 0–4 |   Teacher OOF acc. on visible (%) |   Fold-teacher test acc. (%) |   Fold-teacher 0–4 test recall (%) |   Oracle-IPW ESS (simulation only) |
|:------------|-----------------------:|----------------------:|----------------------------------:|-----------------------------:|-----------------------------------:|-----------------------------------:|
| MCAR        |                   2401 |                  1241 |                              96.4 |                         96.7 |                               97.4 |                               2401 |
| Severe MNAR |                   2409 |                   119 |                              97.1 |                         89.7 |                               81.7 |                                438 |

## Accuracy (%)

| Setting     |   Updates |   Supervised |   Soft distillation |   PPI |
|:------------|----------:|-------------:|--------------------:|------:|
| MCAR        |       200 |        90.54 |               91.66 | 91.65 |
| MCAR        |       350 |        91.31 |               93.06 | 92.69 |
| MCAR        |       500 |        91.52 |               94.05 | 92.97 |
| Severe MNAR |       200 |        63.97 |               86.42 | 87.97 |
| Severe MNAR |       350 |        75.97 |               88.21 | 88.52 |
| Severe MNAR |       500 |        77.77 |               88.69 | 88.39 |

## Macro-F1 (×100)

| Setting     |   Updates |   Supervised |   Soft distillation |   PPI |
|:------------|----------:|-------------:|--------------------:|------:|
| MCAR        |       200 |        90.39 |               91.53 | 91.53 |
| MCAR        |       350 |        91.17 |               92.97 | 92.59 |
| MCAR        |       500 |        91.4  |               93.99 | 92.89 |
| Severe MNAR |       200 |        59.82 |               86.27 | 87.9  |
| Severe MNAR |       350 |        74.75 |               88.09 | 88.43 |
| Severe MNAR |       500 |        76.8  |               88.58 | 88.31 |

## 0–4 recall (%)

| Setting     |   Updates |   Supervised |   Soft distillation |   PPI |
|:------------|----------:|-------------:|--------------------:|------:|
| MCAR        |       200 |        93.02 |               93.73 | 93.72 |
| MCAR        |       350 |        93.36 |               94.71 | 94.4  |
| MCAR        |       500 |        93.36 |               95.29 | 94.39 |
| Severe MNAR |       200 |        34.98 |               79.13 | 83.1  |
| Severe MNAR |       350 |        58.05 |               81.49 | 83.07 |
| Severe MNAR |       500 |        61.5  |               81.88 | 82.59 |

## Paired differences (mean [95% CI], 20 masks)

| Setting     | Comparison                     |   Updates | Accuracy (%)            | Macro-F1 (×100)         | 0–4 recall (%)          |   Masks treated > control (acc.) |
|:------------|:-------------------------------|----------:|:------------------------|:------------------------|:------------------------|---------------------------------:|
| MCAR        | PPI − soft distillation        |       200 | -0.01 [-0.10, +0.09]    | -0.00 [-0.10, +0.10]    | -0.01 [-0.22, +0.19]    |                               10 |
| MCAR        | PPI − soft distillation        |       350 | -0.37 [-0.49, -0.26]    | -0.38 [-0.50, -0.26]    | -0.31 [-0.54, -0.08]    |                                1 |
| MCAR        | PPI − soft distillation        |       500 | -1.08 [-1.23, -0.94]    | -1.10 [-1.24, -0.95]    | -0.90 [-1.19, -0.61]    |                                0 |
| MCAR        | Soft distillation − supervised |       200 | +1.12 [+1.02, +1.21]    | +1.14 [+1.04, +1.24]    | +0.72 [+0.50, +0.93]    |                               20 |
| MCAR        | Soft distillation − supervised |       350 | +1.75 [+1.59, +1.91]    | +1.79 [+1.63, +1.96]    | +1.36 [+1.14, +1.58]    |                               20 |
| MCAR        | Soft distillation − supervised |       500 | +2.53 [+2.41, +2.65]    | +2.59 [+2.47, +2.70]    | +1.93 [+1.69, +2.17]    |                               20 |
| MCAR        | PPI − supervised               |       200 | +1.11 [+0.95, +1.28]    | +1.14 [+0.97, +1.31]    | +0.70 [+0.44, +0.97]    |                               20 |
| MCAR        | PPI − supervised               |       350 | +1.38 [+1.22, +1.53]    | +1.41 [+1.25, +1.58]    | +1.05 [+0.75, +1.34]    |                               20 |
| MCAR        | PPI − supervised               |       500 | +1.45 [+1.29, +1.60]    | +1.49 [+1.33, +1.64]    | +1.03 [+0.70, +1.37]    |                               20 |
| Severe MNAR | PPI − soft distillation        |       200 | +1.55 [+1.34, +1.77]    | +1.63 [+1.41, +1.84]    | +3.97 [+3.48, +4.47]    |                               20 |
| Severe MNAR | PPI − soft distillation        |       350 | +0.31 [+0.05, +0.57]    | +0.34 [+0.07, +0.60]    | +1.58 [+1.01, +2.16]    |                               16 |
| Severe MNAR | PPI − soft distillation        |       500 | -0.30 [-0.54, -0.06]    | -0.27 [-0.52, -0.03]    | +0.71 [+0.21, +1.20]    |                                6 |
| Severe MNAR | Soft distillation − supervised |       200 | +22.45 [+20.89, +24.01] | +26.45 [+24.39, +28.51] | +44.15 [+41.17, +47.13] |                               20 |
| Severe MNAR | Soft distillation − supervised |       350 | +12.24 [+11.30, +13.17] | +13.34 [+12.31, +14.37] | +23.44 [+21.60, +25.28] |                               20 |
| Severe MNAR | Soft distillation − supervised |       500 | +10.92 [+10.13, +11.71] | +11.78 [+10.93, +12.63] | +20.38 [+18.82, +21.94] |                               20 |
| Severe MNAR | PPI − supervised               |       200 | +24.00 [+22.42, +25.58] | +28.08 [+26.01, +30.15] | +48.12 [+45.09, +51.15] |                               20 |
| Severe MNAR | PPI − supervised               |       350 | +12.54 [+11.53, +13.56] | +13.68 [+12.59, +14.77] | +25.02 [+23.03, +27.01] |                               20 |
| Severe MNAR | PPI − supervised               |       500 | +10.62 [+9.93, +11.32]  | +11.51 [+10.75, +12.27] | +21.09 [+19.70, +22.47] |                               20 |
