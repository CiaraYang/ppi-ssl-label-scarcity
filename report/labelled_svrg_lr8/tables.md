# Labelled-side PPI-SVRG on bounded PPI

20 masks per regime; paired 95% t intervals. Update: β·P_b(θ) + r_b(θ) − (r_b(θ̃) − R̄(θ̃)), R̄ = full weighted rectifier over all visible labels at the snapshot, refreshed every 11 updates; each snapshot term is one backward pass, so cost = 3×256 per update + ≈2,400 per refresh in per-image backward passes. Same gradient budget: the control checkpoint at exactly ⌊budget / 512⌋ updates. The full-labelled rectifier removes labelled minibatch sampling noise at fixed θ; it is a mechanism reference, not a hard upper bound on test accuracy. Choices (KL cap, refresh) were selected on development masks by validation labels, never test images.

Mean labelled ESS: Severe MNAR, unit weights 2409, MCAR, unit weights 2401.

## Severe MNAR, unit weights: means

|   Updates | Method                                        | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:----------------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (mechanism reference) | 532,960            |          89.22 |             89.12 |            82.37 |
|       200 | Labelled-side PPI-SVRG                        | 199,367            |          89.16 |             89.05 |            82.36 |
|       200 | Bounded PPI                                   | 102,400            |          89.34 |             89.25 |            82.78 |
|       200 | Soft distillation                             | 102,400            |          89.07 |             88.95 |            82    |
|       350 | Full-labelled rectifier (mechanism reference) | 932,680            |          89.61 |             89.5  |            82.67 |
|       350 | Labelled-side PPI-SVRG                        | 345,882            |          89.51 |             89.39 |            82.55 |
|       350 | Bounded PPI                                   | 179,200            |          89.42 |             89.31 |            82.39 |
|       350 | Soft distillation                             | 179,200            |          89.58 |             89.47 |            82.59 |
|       500 | Full-labelled rectifier (mechanism reference) | 1,332,400          |          89.78 |             89.68 |            82.84 |
|       500 | Labelled-side PPI-SVRG                        | 494,805            |          89.75 |             89.63 |            82.77 |
|       500 | Bounded PPI                                   | 256,000            |          89.77 |             89.66 |            82.77 |
|       500 | Soft distillation                             | 256,000            |          89.91 |             89.79 |            82.96 |

## Severe MNAR, unit weights: paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | -0.19 [-0.58, +0.21] | -0.20 [-0.62, +0.22] | -0.42 [-1.25, +0.40] |                    10 |
| lsvrg − ppi              | same updates |       350 |               350 | +0.09 [-0.19, +0.37] | +0.08 [-0.19, +0.36] | +0.17 [-0.40, +0.74] |                    10 |
| lsvrg − ppi              | same updates |       500 |               500 | -0.01 [-0.30, +0.27] | -0.03 [-0.32, +0.26] | +0.01 [-0.59, +0.60] |                    11 |
| lsvrg − ppi              | same work    |       200 |               389 | -0.47 [-1.12, +0.18] | -0.45 [-1.11, +0.21] | -0.31 [-1.71, +1.09] |                     7 |
| lsvrg − ppi              | same work    |       350 |               675 | -0.12 [-0.60, +0.36] | -0.11 [-0.60, +0.38] | +0.28 [-0.69, +1.25] |                    11 |
| lsvrg − ppi              | same work    |       500 |               966 | -0.01 [-0.38, +0.35] | -0.03 [-0.40, +0.34] | +0.26 [-0.48, +1.01] |                    12 |
| lsvrg − distill          | same updates |       200 |               200 | +0.09 [-0.32, +0.49] | +0.09 [-0.33, +0.52] | +0.36 [-0.48, +1.19] |                    12 |
| lsvrg − distill          | same updates |       350 |               350 | -0.07 [-0.34, +0.20] | -0.08 [-0.35, +0.19] | -0.04 [-0.58, +0.51] |                     8 |
| lsvrg − distill          | same updates |       500 |               500 | -0.15 [-0.43, +0.12] | -0.16 [-0.43, +0.11] | -0.18 [-0.75, +0.38] |                     9 |
| lsvrg − distill          | same work    |       200 |               389 | -0.41 [-0.98, +0.16] | -0.39 [-0.98, +0.19] | -0.05 [-1.25, +1.15] |                     6 |
| lsvrg − distill          | same work    |       350 |               675 | -0.25 [-0.68, +0.18] | -0.24 [-0.68, +0.20] | -0.07 [-0.95, +0.81] |                     8 |
| lsvrg − distill          | same work    |       500 |               966 | -0.29 [-0.72, +0.13] | -0.31 [-0.74, +0.12] | -0.25 [-1.10, +0.60] |                     8 |
| full_rectifier − ppi     | same updates |       200 |               200 | -0.13 [-0.47, +0.21] | -0.13 [-0.47, +0.21] | -0.41 [-1.14, +0.32] |                    11 |
| full_rectifier − ppi     | same updates |       350 |               350 | +0.19 [-0.09, +0.47] | +0.19 [-0.10, +0.48] | +0.28 [-0.27, +0.84] |                    14 |
| full_rectifier − ppi     | same updates |       500 |               500 | +0.02 [-0.21, +0.24] | +0.02 [-0.20, +0.25] | +0.07 [-0.40, +0.54] |                    11 |
| full_rectifier − distill | same updates |       200 |               200 | +0.15 [-0.19, +0.48] | +0.16 [-0.18, +0.51] | +0.37 [-0.31, +1.05] |                    12 |
| full_rectifier − distill | same updates |       350 |               350 | +0.03 [-0.23, +0.29] | +0.02 [-0.24, +0.29] | +0.08 [-0.46, +0.62] |                    10 |
| full_rectifier − distill | same updates |       500 |               500 | -0.12 [-0.37, +0.12] | -0.11 [-0.36, +0.13] | -0.12 [-0.60, +0.36] |                    10 |
| ppi − distill            | same updates |       200 |               200 | +0.27 [+0.02, +0.52] | +0.29 [+0.03, +0.55] | +0.78 [+0.24, +1.32] |                    12 |
| ppi − distill            | same updates |       350 |               350 | -0.16 [-0.50, +0.18] | -0.16 [-0.52, +0.19] | -0.20 [-0.87, +0.46] |                     8 |
| ppi − distill            | same updates |       500 |               500 | -0.14 [-0.39, +0.11] | -0.14 [-0.40, +0.13] | -0.19 [-0.68, +0.30] |                     6 |

## Severe MNAR, estimated label-shift weights (BBSE): means



## Severe MNAR, estimated label-shift weights (BBSE): paired differences



## MCAR, unit weights: means

|   Updates | Method                                        | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:----------------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (mechanism reference) | 531,320            |          95.27 |             95.22 |            96.33 |
|       200 | Labelled-side PPI-SVRG                        | 199,211            |          95.04 |             94.99 |            96.05 |
|       200 | Bounded PPI                                   | 102,400            |          95.06 |             95.01 |            96.11 |
|       200 | Soft distillation                             | 102,400            |          95.24 |             95.19 |            96.19 |
|       350 | Full-labelled rectifier (mechanism reference) | 929,810            |          95.56 |             95.52 |            96.33 |
|       350 | Labelled-side PPI-SVRG                        | 345,619            |          95.38 |             95.34 |            96.44 |
|       350 | Bounded PPI                                   | 179,200            |          95.43 |             95.39 |            96.47 |
|       350 | Soft distillation                             | 179,200            |          95.69 |             95.65 |            96.66 |
|       500 | Full-labelled rectifier (mechanism reference) | 1,328,300          |          95.77 |             95.74 |            96.48 |
|       500 | Labelled-side PPI-SVRG                        | 494,428            |          95.82 |             95.78 |            96.62 |
|       500 | Bounded PPI                                   | 256,000            |          95.72 |             95.68 |            96.47 |
|       500 | Soft distillation                             | 256,000            |          95.87 |             95.83 |            96.57 |

## MCAR, unit weights: paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | -0.02 [-0.17, +0.13] | -0.02 [-0.17, +0.13] | -0.06 [-0.37, +0.25] |                    11 |
| lsvrg − ppi              | same updates |       350 |               350 | -0.05 [-0.20, +0.11] | -0.05 [-0.21, +0.11] | -0.03 [-0.32, +0.26] |                     9 |
| lsvrg − ppi              | same updates |       500 |               500 | +0.10 [-0.02, +0.21] | +0.10 [-0.01, +0.21] | +0.15 [-0.00, +0.29] |                    14 |
| lsvrg − ppi              | same work    |       200 |               389 | -0.54 [-0.75, -0.32] | -0.54 [-0.76, -0.33] | -0.41 [-0.65, -0.16] |                     2 |
| lsvrg − ppi              | same work    |       350 |               675 | -0.52 [-0.74, -0.31] | -0.54 [-0.76, -0.31] | -0.30 [-0.64, +0.04] |                     1 |
| lsvrg − ppi              | same work    |       500 |               965 | -0.27 [-0.40, -0.14] | -0.27 [-0.41, -0.14] | -0.28 [-0.52, -0.05] |                     4 |
| lsvrg − distill          | same updates |       200 |               200 | -0.20 [-0.36, -0.04] | -0.20 [-0.36, -0.04] | -0.14 [-0.35, +0.07] |                     6 |
| lsvrg − distill          | same updates |       350 |               350 | -0.31 [-0.49, -0.12] | -0.32 [-0.50, -0.13] | -0.22 [-0.50, +0.06] |                     5 |
| lsvrg − distill          | same updates |       500 |               500 | -0.05 [-0.19, +0.08] | -0.05 [-0.19, +0.09] | +0.05 [-0.19, +0.30] |                     8 |
| lsvrg − distill          | same work    |       200 |               389 | -0.72 [-0.91, -0.54] | -0.73 [-0.92, -0.54] | -0.44 [-0.68, -0.19] |                     1 |
| lsvrg − distill          | same work    |       350 |               675 | -0.64 [-0.84, -0.44] | -0.65 [-0.86, -0.45] | -0.29 [-0.62, +0.05] |                     1 |
| lsvrg − distill          | same work    |       500 |               965 | -0.38 [-0.54, -0.22] | -0.39 [-0.55, -0.22] | -0.48 [-0.77, -0.19] |                     3 |
| full_rectifier − ppi     | same updates |       200 |               200 | +0.21 [+0.08, +0.33] | +0.21 [+0.08, +0.34] | +0.22 [-0.07, +0.51] |                    16 |
| full_rectifier − ppi     | same updates |       350 |               350 | +0.14 [-0.00, +0.27] | +0.14 [-0.01, +0.28] | -0.14 [-0.41, +0.14] |                    12 |
| full_rectifier − ppi     | same updates |       500 |               500 | +0.05 [-0.09, +0.20] | +0.05 [-0.09, +0.20] | +0.01 [-0.28, +0.30] |                    13 |
| full_rectifier − distill | same updates |       200 |               200 | +0.03 [-0.08, +0.14] | +0.03 [-0.08, +0.14] | +0.14 [-0.13, +0.41] |                    11 |
| full_rectifier − distill | same updates |       350 |               350 | -0.12 [-0.24, -0.01] | -0.13 [-0.24, -0.01] | -0.33 [-0.55, -0.11] |                     9 |
| full_rectifier − distill | same updates |       500 |               500 | -0.10 [-0.23, +0.04] | -0.10 [-0.23, +0.04] | -0.08 [-0.35, +0.19] |                     5 |
| ppi − distill            | same updates |       200 |               200 | -0.18 [-0.28, -0.08] | -0.18 [-0.28, -0.08] | -0.08 [-0.39, +0.22] |                     4 |
| ppi − distill            | same updates |       350 |               350 | -0.26 [-0.39, -0.13] | -0.26 [-0.40, -0.13] | -0.19 [-0.44, +0.06] |                     3 |
| ppi − distill            | same updates |       500 |               500 | -0.15 [-0.29, -0.00] | -0.15 [-0.30, -0.00] | -0.09 [-0.32, +0.14] |                     7 |
