# Report figures

The four figures of the final report, drawn by [`ppi_mnar/paper_figures.py`](../ppi_mnar/paper_figures.py) from the saved results only. Rebuild them with `python run.py paper_figures` (or `python run.py report`, which also checks them). Each figure has a vector PDF for the report, a 300-dpi PNG for previews, and a CSV in `data/` with the numbers it plots.

All panels use severe class-dependent MNAR (digits 0–4 labelled at 1/20 the rate of digits 5–9). Differences are paired over 20 masks with pointwise 95% t intervals.

## Figure 1. Test accuracy at matched gradient cost

[PDF](r41_accuracy.pdf) · [PNG](r41_accuracy.png) · [Plotted data](data/r41_accuracy.csv)

Learning rates tuned for validation accuracy. Each difference is a snapshot method minus its baseline at the same gradient cost, so positive values favour the snapshot method. Points show mean paired differences and the right-hand column gives the means. (a) MLP: the standard and light snapshot variants minus PPI, with gradient cost in snapshot updates (masks 100–119). (b) Logistic regression: SVRG minus SGD with a decaying step size and minus averaged SGD with a precomputed correction (ASGD+PC), with gradient cost in effective passes, including snapshot and precomputation costs (masks 140–159). Both panels share the horizontal scale.

Sources: `results/all_runs.csv` (experiment `mlp_study`), `results/accuracy/pc_paired.csv`.

## Figure 2. Precision of logistic PPI at 5% labels

[PDF](r42_precision.pdf) · [PNG](r42_precision.png) · [Plotted data](data/r42_precision.csv)

Learning rates tuned for precision (masks 160–179). Lines show the median functional error over masks, bands show interquartile ranges, and dotted lines mark the 0.1 and 0.03 SE targets.

Source: `results/all_runs.csv` (experiment `precision_budget`).

## Figure 3. Cost of precision by label visibility

[PDF](r43_label_fraction.pdf) · [PNG](r43_label_fraction.png) · [Plotted data](data/r43_label_fraction.csv)

Every solver retuned at each fraction (nested masks 180–199). Each panel shows the median number of passes over 20 masks after which the error stays at or below the target (0.1 or 0.03 SE) through pass 50. Non-attainment counts as infinite cost; NR means the median was not reached. The plotted data also gives the number of masks meeting each target.

Source: `results/label_fraction/passes_to_threshold.csv`.

## Figure 4. SVRG minus Adam by label visibility

[PDF](r44_recall.pdf) · [PNG](r44_recall.png) · [Plotted data](data/r44_recall.csv)

After 20 effective passes of logistic PPI (masks 180–199), with both solvers tuned for precision at each fraction. Points show mean paired differences in test accuracy and in mean recall on digits 0–4, which weights the five digits equally.

Source: `results/label_fraction/paired.csv`.
