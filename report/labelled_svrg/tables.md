# Labelled-side PPI-SVRG on bounded PPI

20 masks per regime; paired 95% t intervals. Update: β·P_b(θ) + r_b(θ) − (r_b(θ̃) − R̄(θ̃)), R̄ = full weighted rectifier over all visible labels at the snapshot, refreshed every 11 updates (cost 3×256 per update + ≈2,400 per refresh). Same gradient budget: the control's last checkpoint (every 25 updates) whose cumulative sample gradients do not exceed the SVRG arm's.

Mean labelled ESS: Severe MNAR, unit weights 2409, Severe MNAR, estimated label-shift weights (BBSE) 417, MCAR, unit weights 2401.

## Severe MNAR, unit weights: means

|   Updates | Method                                | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:--------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (upper bound) | 532,960            |          88.2  |             88.11 |            82.84 |
|       200 | Labelled-side PPI-SVRG                | 199,367            |          88.14 |             88.05 |            82.82 |
|       200 | Bounded PPI                           | 102,400            |          87.94 |             87.86 |            82.82 |
|       200 | Soft distillation                     | 102,400            |          86.42 |             86.27 |            79.13 |
|       350 | Full-labelled rectifier (upper bound) | 932,680            |          88.98 |             88.89 |            83.24 |
|       350 | Labelled-side PPI-SVRG                | 345,882            |          88.97 |             88.88 |            83.29 |
|       350 | Bounded PPI                           | 179,200            |          88.8  |             88.72 |            83.21 |
|       350 | Soft distillation                     | 179,200            |          88.21 |             88.09 |            81.49 |
|       500 | Full-labelled rectifier (upper bound) | 1,332,400          |          89.13 |             89.03 |            83    |
|       500 | Labelled-side PPI-SVRG                | 494,805            |          89.19 |             89.1  |            83.19 |
|       500 | Bounded PPI                           | 256,000            |          89.06 |             88.97 |            83.07 |
|       500 | Soft distillation                     | 256,000            |          88.69 |             88.58 |            81.88 |

## Severe MNAR, unit weights: paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | +0.20 [-0.11, +0.50] | +0.19 [-0.11, +0.50] | -0.00 [-0.63, +0.63] |                    15 |
| lsvrg − ppi              | same updates |       350 |               350 | +0.17 [+0.00, +0.34] | +0.17 [-0.01, +0.34] | +0.08 [-0.27, +0.43] |                    11 |
| lsvrg − ppi              | same updates |       500 |               500 | +0.13 [+0.00, +0.26] | +0.13 [+0.01, +0.26] | +0.12 [-0.12, +0.36] |                    14 |
| lsvrg − ppi              | same work    |       200 |               375 | -0.70 [-1.06, -0.34] | -0.68 [-1.04, -0.33] | -0.26 [-1.03, +0.51] |                     3 |
| lsvrg − ppi              | same work    |       350 |               665 | -0.26 [-0.65, +0.13] | -0.27 [-0.67, +0.13] | +0.24 [-0.61, +1.10] |                    10 |
| lsvrg − ppi              | same work    |       500 |               966 | -0.09 [-0.51, +0.33] | -0.08 [-0.51, +0.34] | +0.54 [-0.32, +1.41] |                     9 |
| lsvrg − distill          | same updates |       200 |               200 | +1.71 [+1.38, +2.05] | +1.78 [+1.44, +2.13] | +3.70 [+2.97, +4.42] |                    20 |
| lsvrg − distill          | same updates |       350 |               350 | +0.77 [+0.56, +0.97] | +0.79 [+0.58, +1.00] | +1.80 [+1.36, +2.24] |                    20 |
| lsvrg − distill          | same updates |       500 |               500 | +0.50 [+0.35, +0.65] | +0.52 [+0.37, +0.67] | +1.31 [+1.02, +1.60] |                    18 |
| lsvrg − distill          | same work    |       200 |               375 | -0.06 [-0.43, +0.31] | -0.02 [-0.39, +0.36] | +1.50 [+0.71, +2.29] |                    10 |
| lsvrg − distill          | same work    |       350 |               665 | -0.11 [-0.47, +0.25] | -0.09 [-0.46, +0.27] | +1.06 [+0.27, +1.86] |                    10 |
| lsvrg − distill          | same work    |       500 |               966 | +0.02 [-0.37, +0.40] | +0.04 [-0.35, +0.43] | +1.21 [+0.40, +2.01] |                    11 |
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

|   Updates | Method                                | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:--------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (upper bound) | 532,960            |          88.06 |             87.96 |            82.94 |
|       200 | Labelled-side PPI-SVRG                | 199,367            |          87.86 |             87.76 |            83.1  |
|       200 | Bounded PPI                           | 102,400            |          87.6  |             87.51 |            83.55 |
|       200 | Soft distillation                     | 102,400            |          87.06 |             86.97 |            81.79 |
|       350 | Full-labelled rectifier (upper bound) | 932,680            |          88.34 |             88.23 |            82.14 |
|       350 | Labelled-side PPI-SVRG                | 345,882            |          88.29 |             88.17 |            82.27 |
|       350 | Bounded PPI                           | 179,200            |          88.23 |             88.12 |            82.61 |
|       350 | Soft distillation                     | 179,200            |          88.09 |             87.99 |            81.77 |
|       500 | Full-labelled rectifier (upper bound) | 1,332,400          |          88.73 |             88.6  |            82.3  |
|       500 | Labelled-side PPI-SVRG                | 494,805            |          88.66 |             88.53 |            82.34 |
|       500 | Bounded PPI                           | 256,000            |          88.57 |             88.46 |            82.47 |
|       500 | Soft distillation                     | 256,000            |          88.57 |             88.46 |            81.88 |

## Severe MNAR, estimated label-shift weights (BBSE): paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | +0.26 [-0.03, +0.55] | +0.25 [-0.04, +0.54] | -0.45 [-1.07, +0.16] |                    14 |
| lsvrg − ppi              | same updates |       350 |               350 | +0.06 [-0.19, +0.31] | +0.05 [-0.21, +0.31] | -0.34 [-0.92, +0.25] |                    10 |
| lsvrg − ppi              | same updates |       500 |               500 | +0.09 [-0.13, +0.31] | +0.07 [-0.15, +0.29] | -0.13 [-0.59, +0.33] |                    14 |
| lsvrg − ppi              | same work    |       200 |               375 | -0.28 [-0.69, +0.14] | -0.28 [-0.70, +0.14] | +0.91 [-0.08, +1.90] |                     9 |
| lsvrg − ppi              | same work    |       350 |               665 | -0.61 [-1.04, -0.18] | -0.64 [-1.09, -0.19] | -0.41 [-1.37, +0.56] |                     7 |
| lsvrg − ppi              | same work    |       500 |               966 | -0.17 [-0.54, +0.19] | -0.19 [-0.56, +0.18] | +0.47 [-0.28, +1.23] |                     9 |
| lsvrg − distill          | same updates |       200 |               200 | +0.80 [+0.57, +1.03] | +0.79 [+0.56, +1.03] | +1.31 [+0.81, +1.81] |                    19 |
| lsvrg − distill          | same updates |       350 |               350 | +0.20 [+0.01, +0.38] | +0.19 [-0.01, +0.39] | +0.50 [+0.06, +0.94] |                    13 |
| lsvrg − distill          | same updates |       500 |               500 | +0.09 [-0.05, +0.22] | +0.07 [-0.07, +0.20] | +0.45 [+0.18, +0.73] |                    13 |
| lsvrg − distill          | same work    |       200 |               375 | -0.35 [-0.66, -0.04] | -0.35 [-0.67, -0.03] | +1.26 [+0.52, +2.00] |                     6 |
| lsvrg − distill          | same work    |       350 |               665 | -0.66 [-1.06, -0.25] | -0.67 [-1.09, -0.25] | +0.06 [-0.83, +0.95] |                     4 |
| lsvrg − distill          | same work    |       500 |               966 | -0.46 [-0.78, -0.13] | -0.47 [-0.80, -0.15] | +0.32 [-0.36, +1.00] |                     7 |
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

|   Updates | Method                                | Sample gradients   |   Accuracy (%) |   Macro-F1 (×100) |   0–4 recall (%) |
|----------:|:--------------------------------------|:-------------------|---------------:|------------------:|-----------------:|
|       200 | Full-labelled rectifier (upper bound) | 531,320            |          92.31 |             92.2  |            94.2  |
|       200 | Labelled-side PPI-SVRG                | 199,211            |          92.16 |             92.05 |            94.24 |
|       200 | Bounded PPI                           | 102,400            |          91.7  |             91.57 |            93.74 |
|       200 | Soft distillation                     | 102,400            |          91.66 |             91.53 |            93.73 |
|       350 | Full-labelled rectifier (upper bound) | 929,810            |          93.63 |             93.55 |            95.05 |
|       350 | Labelled-side PPI-SVRG                | 345,619            |          93.49 |             93.41 |            94.93 |
|       350 | Bounded PPI                           | 179,200            |          93.11 |             93.02 |            94.79 |
|       350 | Soft distillation                     | 179,200            |          93.06 |             92.97 |            94.71 |
|       500 | Full-labelled rectifier (upper bound) | 1,328,300          |          94.37 |             94.31 |            95.41 |
|       500 | Labelled-side PPI-SVRG                | 494,428            |          94.26 |             94.2  |            95.39 |
|       500 | Bounded PPI                           | 256,000            |          94    |             93.93 |            95.27 |
|       500 | Soft distillation                     | 256,000            |          94.05 |             93.99 |            95.29 |

## MCAR, unit weights: paired differences

| Contrast                 | Condition    |   Horizon |   Control updates | Accuracy (%)         | Macro-F1 (×100)      | 0–4 recall (%)       |   Masks better (acc.) |
|:-------------------------|:-------------|----------:|------------------:|:---------------------|:---------------------|:---------------------|----------------------:|
| lsvrg − ppi              | same updates |       200 |               200 | +0.46 [+0.31, +0.61] | +0.47 [+0.32, +0.62] | +0.51 [+0.27, +0.74] |                    18 |
| lsvrg − ppi              | same updates |       350 |               350 | +0.38 [+0.31, +0.45] | +0.39 [+0.32, +0.46] | +0.14 [-0.13, +0.40] |                    20 |
| lsvrg − ppi              | same updates |       500 |               500 | +0.26 [+0.18, +0.34] | +0.27 [+0.19, +0.35] | +0.12 [-0.02, +0.27] |                    19 |
| lsvrg − ppi              | same work    |       200 |               375 | -1.07 [-1.18, -0.97] | -1.10 [-1.21, -1.00] | -0.52 [-0.92, -0.13] |                     0 |
| lsvrg − ppi              | same work    |       350 |               660 | -1.11 [-1.21, -1.01] | -1.13 [-1.23, -1.03] | -0.77 [-1.07, -0.47] |                     0 |
| lsvrg − ppi              | same work    |       500 |               965 | -0.83 [-0.97, -0.68] | -0.84 [-0.98, -0.69] | -0.75 [-1.11, -0.39] |                     0 |
| lsvrg − distill          | same updates |       200 |               200 | +0.50 [+0.38, +0.62] | +0.52 [+0.39, +0.64] | +0.51 [+0.26, +0.76] |                    20 |
| lsvrg − distill          | same updates |       350 |               350 | +0.43 [+0.36, +0.50] | +0.44 [+0.37, +0.51] | +0.22 [-0.02, +0.45] |                    20 |
| lsvrg − distill          | same updates |       500 |               500 | +0.20 [+0.10, +0.31] | +0.21 [+0.11, +0.31] | +0.11 [-0.04, +0.25] |                    17 |
| lsvrg − distill          | same work    |       200 |               375 | -1.11 [-1.21, -1.01] | -1.14 [-1.24, -1.04] | -0.56 [-0.93, -0.18] |                     0 |
| lsvrg − distill          | same work    |       350 |               660 | -1.16 [-1.24, -1.08] | -1.18 [-1.26, -1.10] | -0.83 [-1.06, -0.59] |                     0 |
| lsvrg − distill          | same work    |       500 |               965 | -0.97 [-1.10, -0.83] | -0.98 [-1.11, -0.84] | -0.95 [-1.26, -0.64] |                     0 |
| full_rectifier − ppi     | same updates |       200 |               200 | +0.61 [+0.47, +0.76] | +0.63 [+0.48, +0.78] | +0.47 [+0.24, +0.69] |                    20 |
| full_rectifier − ppi     | same updates |       350 |               350 | +0.52 [+0.40, +0.64] | +0.53 [+0.41, +0.65] | +0.26 [+0.02, +0.50] |                    19 |
| full_rectifier − ppi     | same updates |       500 |               500 | +0.37 [+0.29, +0.46] | +0.38 [+0.30, +0.47] | +0.13 [-0.02, +0.29] |                    20 |
| full_rectifier − distill | same updates |       200 |               200 | +0.66 [+0.53, +0.78] | +0.68 [+0.55, +0.81] | +0.47 [+0.24, +0.70] |                    20 |
| full_rectifier − distill | same updates |       350 |               350 | +0.57 [+0.46, +0.67] | +0.58 [+0.48, +0.69] | +0.34 [+0.12, +0.55] |                    20 |
| full_rectifier − distill | same updates |       500 |               500 | +0.32 [+0.23, +0.41] | +0.32 [+0.23, +0.42] | +0.12 [-0.02, +0.26] |                    19 |
| ppi − distill            | same updates |       200 |               200 | +0.04 [-0.04, +0.12] | +0.05 [-0.03, +0.13] | +0.00 [-0.13, +0.13] |                    13 |
| ppi − distill            | same updates |       350 |               350 | +0.05 [-0.03, +0.13] | +0.05 [-0.03, +0.13] | +0.08 [-0.09, +0.25] |                    11 |
| ppi − distill            | same updates |       500 |               500 | -0.06 [-0.12, +0.01] | -0.06 [-0.12, +0.01] | -0.02 [-0.15, +0.12] |                     6 |
