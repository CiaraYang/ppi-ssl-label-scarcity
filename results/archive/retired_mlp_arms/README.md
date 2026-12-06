# Retired exploratory arms

The class-weight^0.5, stratified-batch, Brier and alpha-SVRG training branches were removed from the active workflow to keep the project focused. Their original result rows remain here, including negative and positive differences; they are not included in the main figures or summary. This is a scope decision, not proof that these methods can never help.

`curves.csv` and `paired.csv` were partitioned from the committed MLP outputs without changing numeric fields. Implementations are recoverable from commit `5db2ad3`. Existing local per-mask caches remain untouched; the active study filters cached rows against its supported arms so retired methods do not return on rerun.

The standard/light snapshot results, pool/labelled control variates, instability diagnostics, both missingness mechanisms, and all convex solver comparisons remain active, regardless of outcome. No training data, teacher caches or local `legacy/` files were deleted.
