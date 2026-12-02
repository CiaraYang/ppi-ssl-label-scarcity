# Labelled-side PPI-SVRG on bounded PPI

20 masks per regime; paired 95% t intervals. Update: β·P_b(θ) + r_b(θ) − (r_b(θ̃) − R̄(θ̃)), R̄ = full weighted rectifier over all visible labels at the snapshot, refreshed every 11 updates; each snapshot term is one backward pass, so cost = 3×256 per update + ≈2,400 per refresh in per-image backward passes. Same gradient budget: the control checkpoint at exactly ⌊budget / 512⌋ updates. The full-labelled rectifier removes labelled minibatch sampling noise at fixed θ; it is a mechanism reference, not a hard upper bound on test accuracy. Choices (KL cap, refresh) were selected on development masks by validation labels, never test images.

Mean labelled ESS: Severe MNAR, unit weights 2409, Severe MNAR, estimated label-shift weights (BBSE) 417, MCAR, unit weights 2401.

## Severe MNAR, unit weights: means

|   Updates | Method                                        | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:----------------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (mechanism reference) | 532,960            |          88.2  |             88.11 |            82.84 |
|       200 | Labelled-side PPI-SVRG                        | 199,367            |          88.13 |             88.04 |            82.79 |
|       200 | Bounded PPI                                   | 102,400            |          87.94 |             87.86 |            82.82 |
|       200 | Soft distillation                             | 102,400            |          86.42 |             86.27 |            79.13 |
|       350 | Full-labelled rectifier (mechanism reference) | 932,680            |          88.98 |             88.89 |            83.24 |
|       350 | Labelled-side PPI-SVRG                        | 345,882            |          88.96 |             88.87 |            83.26 |
|       350 | Bounded PPI                                   | 179,200            |          88.8  |             88.72 |            83.21 |
|       350 | Soft distillation                             | 179,200            |          88.21 |             88.09 |            81.49 |
|       500 | Full-labelled rectifier (mechanism reference) | 1,332,400          |          89.13 |             89.03 |            83    |
|       500 | Labelled-side PPI-SVRG                        | 494,805            |          89.2  |             89.11 |            83.19 |
|       500 | Bounded PPI                                   | 256,000            |          89.06 |             88.97 |            83.07 |
|       500 | Soft distillation                             | 256,000            |          88.69 |             88.58 |            81.88 |

## Severe MNAR, unit weights: paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | +0.19 [-0.09, +0.46] | +0.19 [-0.09, +0.46] | -0.03 [-0.60, +0.54] |                    15 |
| lsvrg − ppi              | same updates |       350 |               350 | +0.16 [-0.00, +0.32] | +0.16 [-0.01, +0.32] | +0.06 [-0.29, +0.40] |                    12 |
| lsvrg − ppi              | same updates |       500 |               500 | +0.14 [+0.00, +0.27] | +0.14 [+0.00, +0.27] | +0.12 [-0.14, +0.37] |                    14 |
| lsvrg − ppi              | same work    |       200 |               389 | -0.74 [-1.14, -0.33] | -0.71 [-1.13, -0.30] | -0.31 [-1.15, +0.53] |                     4 |
| lsvrg − ppi              | same work    |       350 |               675 | -0.23 [-0.60, +0.13] | -0.25 [-0.61, +0.11] | +0.40 [-0.42, +1.22] |                     8 |
| lsvrg − ppi              | same work    |       500 |               966 | -0.09 [-0.50, +0.33] | -0.08 [-0.50, +0.34] | +0.54 [-0.33, +1.41] |                    10 |
| lsvrg − distill          | same updates |       200 |               200 | +1.71 [+1.39, +2.02] | +1.78 [+1.45, +2.10] | +3.67 [+2.98, +4.35] |                    20 |
| lsvrg − distill          | same updates |       350 |               350 | +0.75 [+0.55, +0.95] | +0.78 [+0.58, +0.98] | +1.77 [+1.34, +2.20] |                    20 |
| lsvrg − distill          | same updates |       500 |               500 | +0.51 [+0.36, +0.66] | +0.53 [+0.38, +0.68] | +1.30 [+1.00, +1.61] |                    18 |
| lsvrg − distill          | same work    |       200 |               389 | -0.12 [-0.53, +0.29] | -0.06 [-0.49, +0.37] | +1.42 [+0.54, +2.30] |                     7 |
| lsvrg − distill          | same work    |       350 |               675 | +0.01 [-0.36, +0.38] | +0.02 [-0.33, +0.38] | +1.32 [+0.55, +2.10] |                     8 |
| lsvrg − distill          | same work    |       500 |               966 | +0.02 [-0.36, +0.40] | +0.04 [-0.34, +0.43] | +1.21 [+0.39, +2.02] |                    11 |
| full_rectifier − ppi     | same updates |       200 |               200 | +0.26 [-0.04, +0.56] | +0.25 [-0.05, +0.56] | +0.02 [-0.59, +0.62] |                    16 |
| full_rectifier − ppi     | same updates |       350 |               350 | +0.18 [+0.01, +0.35] | +0.18 [+0.00, +0.35] | +0.03 [-0.34, +0.41] |                    15 |
| full_rectifier − ppi     | same updates |       500 |               500 | +0.07 [-0.11, +0.24] | +0.06 [-0.11, +0.24] | -0.07 [-0.43, +0.29] |                    10 |
| full_rectifier − distill | same updates |       200 |               200 | +1.78 [+1.43, +2.13] | +1.84 [+1.48, +2.20] | +3.71 [+2.98, +4.45] |                    20 |
| full_rectifier − distill | same updates |       350 |               350 | +0.77 [+0.57, +0.98] | +0.80 [+0.59, +1.01] | +1.75 [+1.28, +2.21] |                    20 |
| full_rectifier − distill | same updates |       500 |               500 | +0.43 [+0.25, +0.62] | +0.45 [+0.27, +0.64] | +1.12 [+0.76, +1.47] |                    17 |
| ppi − distill            | same updates |       200 |               200 | +1.52 [+1.37, +1.66] | +1.59 [+1.43, +1.74] | +3.70 [+3.36, +4.03] |                    20 |
| ppi − distill            | same updates |       350 |               350 | +0.59 [+0.43, +0.76] | +0.62 [+0.46, +0.79] | +1.71 [+1.36, +2.07] |                    19 |
| ppi − distill            | same updates |       500 |               500 | +0.37 [+0.19, +0.55] | +0.39 [+0.21, +0.57] | +1.19 [+0.86, +1.51] |                    16 |

## Severe MNAR, estimated label-shift weights (BBSE): means

|   Updates | Method                                        | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:----------------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (mechanism reference) | 532,960            |          88.06 |             87.96 |            82.94 |
|       200 | Labelled-side PPI-SVRG                        | 199,367            |          87.84 |             87.75 |            82.95 |
|       200 | Bounded PPI                                   | 102,400            |          87.6  |             87.51 |            83.55 |
|       200 | Soft distillation                             | 102,400            |          87.06 |             86.97 |            81.79 |
|       350 | Full-labelled rectifier (mechanism reference) | 932,680            |          88.34 |             88.23 |            82.14 |
|       350 | Labelled-side PPI-SVRG                        | 345,882            |          88.26 |             88.14 |            82.22 |
|       350 | Bounded PPI                                   | 179,200            |          88.23 |             88.12 |            82.61 |
|       350 | Soft distillation                             | 179,200            |          88.09 |             87.99 |            81.77 |
|       500 | Full-labelled rectifier (mechanism reference) | 1,332,400          |          88.73 |             88.6  |            82.3  |
|       500 | Labelled-side PPI-SVRG                        | 494,805            |          88.68 |             88.56 |            82.4  |
|       500 | Bounded PPI                                   | 256,000            |          88.57 |             88.46 |            82.47 |
|       500 | Soft distillation                             | 256,000            |          88.57 |             88.46 |            81.88 |

## Severe MNAR, estimated label-shift weights (BBSE): paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | +0.24 [-0.14, +0.62] | +0.24 [-0.15, +0.62] | -0.61 [-1.40, +0.19] |                    13 |
| lsvrg − ppi              | same updates |       350 |               350 | +0.03 [-0.25, +0.31] | +0.02 [-0.26, +0.29] | -0.39 [-1.02, +0.24] |                     9 |
| lsvrg − ppi              | same updates |       500 |               500 | +0.11 [-0.12, +0.34] | +0.10 [-0.13, +0.33] | -0.07 [-0.56, +0.41] |                    12 |
| lsvrg − ppi              | same work    |       200 |               389 | -0.69 [-1.09, -0.30] | -0.67 [-1.07, -0.27] | -0.07 [-0.96, +0.81] |                     3 |
| lsvrg − ppi              | same work    |       350 |               675 | -0.49 [-0.95, -0.03] | -0.54 [-1.00, -0.07] | -0.05 [-1.09, +0.98] |                     4 |
| lsvrg − ppi              | same work    |       500 |               966 | -0.15 [-0.53, +0.22] | -0.16 [-0.54, +0.23] | +0.53 [-0.24, +1.30] |                     9 |
| lsvrg − distill          | same updates |       200 |               200 | +0.78 [+0.48, +1.07] | +0.78 [+0.48, +1.08] | +1.16 [+0.51, +1.81] |                    19 |
| lsvrg − distill          | same updates |       350 |               350 | +0.17 [-0.04, +0.38] | +0.15 [-0.07, +0.37] | +0.46 [-0.03, +0.95] |                    14 |
| lsvrg − distill          | same updates |       500 |               500 | +0.11 [-0.09, +0.31] | +0.10 [-0.10, +0.30] | +0.51 [+0.09, +0.93] |                    10 |
| lsvrg − distill          | same work    |       200 |               389 | -0.40 [-0.90, +0.09] | -0.38 [-0.88, +0.13] | +1.10 [+0.01, +2.19] |                     5 |
| lsvrg − distill          | same work    |       350 |               675 | -0.60 [-0.98, -0.22] | -0.63 [-1.02, -0.24] | +0.23 [-0.66, +1.12] |                     4 |
| lsvrg − distill          | same work    |       500 |               966 | -0.44 [-0.80, -0.08] | -0.44 [-0.81, -0.08] | +0.38 [-0.38, +1.14] |                     6 |
| full_rectifier − ppi     | same updates |       200 |               200 | +0.46 [+0.13, +0.79] | +0.45 [+0.11, +0.79] | -0.61 [-1.25, +0.03] |                    15 |
| full_rectifier − ppi     | same updates |       350 |               350 | +0.11 [-0.19, +0.42] | +0.11 [-0.19, +0.41] | -0.47 [-1.16, +0.21] |                    12 |
| full_rectifier − ppi     | same updates |       500 |               500 | +0.15 [-0.14, +0.45] | +0.14 [-0.16, +0.44] | -0.17 [-0.80, +0.46] |                    16 |
| full_rectifier − distill | same updates |       200 |               200 | +1.00 [+0.74, +1.26] | +1.00 [+0.74, +1.26] | +1.15 [+0.61, +1.70] |                    19 |
| full_rectifier − distill | same updates |       350 |               350 | +0.25 [+0.04, +0.46] | +0.25 [+0.03, +0.47] | +0.37 [-0.12, +0.86] |                    15 |
| full_rectifier − distill | same updates |       500 |               500 | +0.15 [-0.01, +0.32] | +0.14 [-0.03, +0.31] | +0.41 [+0.06, +0.77] |                    14 |
| ppi − distill            | same updates |       200 |               200 | +0.54 [+0.30, +0.78] | +0.54 [+0.30, +0.79] | +1.76 [+1.27, +2.26] |                    19 |
| ppi − distill            | same updates |       350 |               350 | +0.14 [-0.04, +0.31] | +0.14 [-0.03, +0.30] | +0.84 [+0.48, +1.21] |                    13 |
| ppi − distill            | same updates |       500 |               500 | -0.00 [-0.23, +0.23] | -0.00 [-0.23, +0.23] | +0.58 [+0.09, +1.07] |                    10 |

## MCAR, unit weights: means

|   Updates | Method                                        | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:----------------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (mechanism reference) | 531,320            |          92.31 |             92.2  |            94.2  |
|       200 | Labelled-side PPI-SVRG                        | 199,211            |          92.16 |             92.04 |            94.23 |
|       200 | Bounded PPI                                   | 102,400            |          91.7  |             91.57 |            93.74 |
|       200 | Soft distillation                             | 102,400            |          91.66 |             91.53 |            93.73 |
|       350 | Full-labelled rectifier (mechanism reference) | 929,810            |          93.63 |             93.55 |            95.05 |
|       350 | Labelled-side PPI-SVRG                        | 345,619            |          93.49 |             93.41 |            94.93 |
|       350 | Bounded PPI                                   | 179,200            |          93.11 |             93.02 |            94.79 |
|       350 | Soft distillation                             | 179,200            |          93.06 |             92.97 |            94.71 |
|       500 | Full-labelled rectifier (mechanism reference) | 1,328,300          |          94.37 |             94.31 |            95.41 |
|       500 | Labelled-side PPI-SVRG                        | 494,428            |          94.28 |             94.22 |            95.41 |
|       500 | Bounded PPI                                   | 256,000            |          94    |             93.93 |            95.27 |
|       500 | Soft distillation                             | 256,000            |          94.05 |             93.99 |            95.29 |

## MCAR, unit weights: paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | +0.45 [+0.29, +0.62] | +0.47 [+0.30, +0.63] | +0.50 [+0.26, +0.74] |                    16 |
| lsvrg − ppi              | same updates |       350 |               350 | +0.38 [+0.31, +0.45] | +0.39 [+0.32, +0.46] | +0.13 [-0.12, +0.39] |                    20 |
| lsvrg − ppi              | same updates |       500 |               500 | +0.28 [+0.20, +0.37] | +0.29 [+0.21, +0.38] | +0.14 [-0.02, +0.30] |                    19 |
| lsvrg − ppi              | same work    |       200 |               389 | -1.22 [-1.33, -1.11] | -1.25 [-1.36, -1.14] | -0.68 [-0.98, -0.38] |                     0 |
| lsvrg − ppi              | same work    |       350 |               675 | -1.09 [-1.20, -0.99] | -1.12 [-1.22, -1.01] | -0.76 [-0.98, -0.53] |                     0 |
| lsvrg − ppi              | same work    |       500 |               965 | -0.81 [-0.96, -0.66] | -0.82 [-0.97, -0.67] | -0.73 [-1.10, -0.37] |                     0 |
| lsvrg − distill          | same updates |       200 |               200 | +0.50 [+0.36, +0.63] | +0.51 [+0.37, +0.65] | +0.50 [+0.24, +0.76] |                    20 |
| lsvrg − distill          | same updates |       350 |               350 | +0.43 [+0.35, +0.50] | +0.44 [+0.37, +0.52] | +0.21 [-0.01, +0.44] |                    20 |
| lsvrg − distill          | same updates |       500 |               500 | +0.23 [+0.12, +0.33] | +0.23 [+0.13, +0.34] | +0.13 [-0.05, +0.30] |                    18 |
| lsvrg − distill          | same work    |       200 |               389 | -1.25 [-1.36, -1.14] | -1.28 [-1.39, -1.17] | -0.65 [-0.96, -0.33] |                     0 |
| lsvrg − distill          | same work    |       350 |               675 | -1.18 [-1.27, -1.08] | -1.20 [-1.30, -1.10] | -0.86 [-1.11, -0.60] |                     0 |
| lsvrg − distill          | same work    |       500 |               965 | -0.95 [-1.09, -0.81] | -0.96 [-1.10, -0.82] | -0.93 [-1.24, -0.61] |                     0 |
| full_rectifier − ppi     | same updates |       200 |               200 | +0.61 [+0.47, +0.76] | +0.63 [+0.48, +0.78] | +0.47 [+0.24, +0.69] |                    20 |
| full_rectifier − ppi     | same updates |       350 |               350 | +0.52 [+0.40, +0.64] | +0.53 [+0.41, +0.65] | +0.26 [+0.02, +0.50] |                    19 |
| full_rectifier − ppi     | same updates |       500 |               500 | +0.37 [+0.29, +0.46] | +0.38 [+0.30, +0.47] | +0.13 [-0.02, +0.29] |                    20 |
| full_rectifier − distill | same updates |       200 |               200 | +0.66 [+0.53, +0.78] | +0.68 [+0.55, +0.81] | +0.47 [+0.24, +0.70] |                    20 |
| full_rectifier − distill | same updates |       350 |               350 | +0.57 [+0.46, +0.67] | +0.58 [+0.48, +0.69] | +0.34 [+0.12, +0.55] |                    20 |
| full_rectifier − distill | same updates |       500 |               500 | +0.32 [+0.23, +0.41] | +0.32 [+0.23, +0.42] | +0.12 [-0.02, +0.26] |                    19 |
| ppi − distill            | same updates |       200 |               200 | +0.04 [-0.04, +0.12] | +0.05 [-0.03, +0.13] | +0.00 [-0.13, +0.13] |                    13 |
| ppi − distill            | same updates |       350 |               350 | +0.05 [-0.03, +0.13] | +0.05 [-0.03, +0.13] | +0.08 [-0.09, +0.25] |                    11 |
| ppi − distill            | same updates |       500 |               500 | -0.06 [-0.12, +0.01] | -0.06 [-0.12, +0.01] | -0.02 [-0.15, +0.12] |                     6 |
