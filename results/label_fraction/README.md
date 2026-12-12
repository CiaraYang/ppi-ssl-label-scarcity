# Label-budget sensitivity (active common-mu protocol v2)

Current protocol: `protocol.json`, version `nested_precision_v2_common_mu`.
Status: complete for all four fractions (`run_status_v2.json`).
Current log: `../../logs/label_fraction_v2.log` (local-only).

The full pipeline started after a real-MNIST reference/solver smoke check.
Expected revealed fractions: 1%, 5%, 10%, 20%. Train/validation are separately nested,
80/20 in expectation. Severe MNAR only in this extension. Prior MCAR/MLP results remain
under their original directories. Common mu=0.001 was previously selected on development
masks at 5%; it is not reselected using class-sparse 1% validation sets. All ten methods
are independently precision-tuned per fraction/lambda, on development masks only.

The v1 draft considered reselecting mu by fraction. Class-count diagnostics showed
validation-class absence in 22/24 masks at 1%, so the active protocol was revised before
any new evaluation solver results to use the common previously selected mu. Draft protocol
files and the initial draft status are retained for provenance; they are not active results.
Frozen-protocol checks prevent draft and active jobs from being mixed.

Per-fraction outputs are in `fraction_*/`. Aggregates: `all_runs.csv`, `passes_to_threshold.csv`,
`paired.csv`. Figures and the teacher table are redrawn from these files by
`python run.py label_fraction_plot` (`ppi_mnar/label_fraction_plot.py`, kept outside the
frozen source hash): `passes_vs_fraction`, `accuracy_vs_fraction`, `label_fraction_precision`,
`teacher_quality.csv/.md`. Missing training classes are
not repaired/redrawn; report eligible and planned mask counts separately. SE-normalised
errors are optimisation diagnostics, not an MNAR inference guarantee.

Resume manually with `python run.py label_fraction --jobs 4` after the current process
finishes or stops; do not launch a concurrent second copy against the same output directory.
