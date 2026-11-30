"""Build report tables from paired results and original study exports."""

from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd
from scipy.stats import t as student_t

METHOD_NAMES = {
    "adam": "Supervised Adam", "baseline": "Supervised Adam", "ipw": "Adam + IPW",
    "ppi_only": "PPI-only", "soft_distill": "Soft distillation", "ppi_svrg": "PPI-SVRG",
    "original_svrg": "PPI-SVRG (original)", "subsampled_svrg": "PPI-SVRG (lightweight)",
    "ipw_ppi": "PPI-only + IPW", "ipw_ppi_svrg": "PPI-SVRG + IPW",
    "svrg": "Supervised SVRG", "svrg_2epoch": "Supervised SVRG (2-epoch refresh)",
    "ppi_wide": "PPI-only (wider auxiliary batch)", "late_snapshot": "Late snapshot",
    "soft_capped_ppi": "Soft PPI + cap", "bounded_ppi": "Hard-target PPI + cap",
    "bounded_svrg": "Hard-target PPI-SVRG + cap", "reliable_ppi": "Hard-target PPI + reliability",
    "reliable_svrg": "Hard-target PPI-SVRG + reliability", "point_prior_ppi": "Point-prior PPI",
    "sensitivity_ppi": "Sensitivity-set PPI",
}
SCENARIOS = {
    "mcar": "MCAR", "mar_confidence": "MAR (teacher confidence)",
    "mnar_mild": "Mild MNAR", "mnar_severe": "Severe MNAR",
}
MODES = {"same_steps": "Same updates", "same_work": "Same gradient cap"}
CONFIRM_CASES = {
    "reduced_snapshot_matched_updates_and_work":
        ("Same updates and gradient count", "subsampled_svrg", "step_350"),
    "original_snapshot_matched_updates":
        ("Same updates", "original_svrg", "step_350"),
    "original_snapshot_matched_work":
        ("Same gradient cap", "original_svrg", "work_227200"),
}
METRIC_NAMES = {
    "accuracy_pct": "Accuracy (pp)", "macro_f1": "Macro-F1 (points)",
    "low_group_recall_pct": "Recall 0–4 (pp)", "loss": "Test cross-entropy",
}


@dataclass
class Table:
    slug: str
    title: str
    note: str
    data: pd.DataFrame


def name(method):
    return METHOD_NAMES.get(method, method)


def evaluate_accuracy_pair(method, baseline, mode, a, b, paired, holm, count, cap):
    return {
        "Comparison": mode, "PPI-SVRG variant": name(method), "Baseline": name(baseline), "Masks": count,
        "SVRG updates": int(a["updates"]), "Baseline updates": int(b["updates"]),
        "SVRG gradients": int(a["gradient_examples"]), "Baseline gradients": int(b["gradient_examples"]),
        "Gradient cap": cap,
        "SVRG accuracy (%)": a["accuracy_pct"], "Baseline accuracy (%)": b["accuracy_pct"],
        "Delta accuracy (pp)": paired.mean_delta, "CI low (pp)": paired.ci95_low, "CI high (pp)": paired.ci95_high,
        "Win masks": paired.improved_masks, "Joint Holm p": holm,
        "SVRG time (s)": a["training_seconds"], "Baseline time (s)": b["training_seconds"],
    }


def confirmation(source):
    study = source("snapshot_confirm", "summary").set_index(["method", "checkpoint"])
    study = study.rename(columns=lambda key: key.removesuffix("_mean"))
    pairs = source("snapshot_confirm", "paired_comparisons").query("metric == 'accuracy_pct'")
    tests = source("snapshot_confirm", "hypothesis_tests").set_index("hypothesis")
    rows = []
    for pair in pairs.itertuples(index=False):
        label, method, point = CONFIRM_CASES[pair.hypothesis]
        a, b = study.loc[method, "step_350"], study.loc[pair.baseline, point]
        test = tests.loc[pair.hypothesis]
        cap = None if point == "step_350" and method == "original_svrg" else int(a.gradient_examples)
        rows.append(evaluate_accuracy_pair(method, pair.baseline, label, a, b, pair,
                                           test.p_win_all_holm, test.masks, cap))
    columns = {
        "Masks": study["masks"], "Updates": study["updates"].astype(int),
        "Sample gradients": study["gradient_examples"].astype(int), "Time (s)": study["training_seconds"],
        "Accuracy (%)": study["accuracy_pct"], "Macro-F1 (×100)": 100 * study["macro_f1"],
        "Recall 0–4 (%)": study["low_group_recall_pct"], "Test cross-entropy": study["loss"],
    }
    scores = pd.DataFrame(columns).reset_index()
    scores["method"] = scores["method"].map(name)
    scores = scores.rename(columns={"method": "Method", "checkpoint": "Checkpoint"})
    return (
        Table("01_confirmation", "Table 1. Fixed 350-step confirmation",
              "Nominal paired 95% t intervals across masks. Joint Holm p tests beating both baselines, "
              "adjusted across the three prespecified hypotheses. A shared cap allows only whole baseline updates.",
              pd.DataFrame(rows)),
        Table("01b_confirmation_scores", "Table 1b. Absolute scores for the 350-step study",
              "Training time includes gradient and snapshot computation and excludes scoring. "
              "Macro-F1 is scaled to 0–100.", scores),
    )


def sweep(source):
    summary = source("snapshot_sweep", "summary").set_index(["method", "checkpoint"])
    pairs = source("snapshot_sweep", "paired_comparisons").query("metric == 'accuracy_pct'")
    tests = source("snapshot_sweep", "win_windows").set_index(["horizon", "method", "condition"])
    rows = []
    for pair in pairs.itertuples(index=False):
        point = f"step_{pair.horizon}"
        control = point if pair.condition == "same_steps" else f"{pair.method}_work_{pair.horizon}"
        a, b = summary.loc[pair.method, point], summary.loc[pair.baseline, control]
        test = tests.loc[pair.horizon, pair.method, pair.condition]
        cap = int(a.gradient_examples) if pair.condition == "same_work" else None
        rows.append({"Horizon": pair.horizon,
                     **evaluate_accuracy_pair(pair.method, pair.baseline, MODES[pair.condition], a, b, pair,
                                              test.p_win_all_holm, test.masks, cap)})
    data = pd.DataFrame(rows)
    focus = data[(data.Horizon == 400) & (data.Comparison == MODES["same_work"])]
    fixed = summary.reset_index().loc[lambda d: d.checkpoint.str.startswith("step_")]
    scores = pd.DataFrame({
        "Updates": fixed.updates.astype(int), "Method": fixed.method.map(name), "Masks": fixed.masks,
        "Accuracy (%)": fixed.accuracy_pct, "Macro-F1 (×100)": 100 * fixed.macro_f1,
        "Recall 0–4 (%)": fixed.low_group_recall_pct, "Test cross-entropy": fixed.loss,
        "Sample gradients": fixed.gradient_examples.astype(int),
        "Unique auxiliary pool images": fixed.unique_aux_pool_images.astype(int),
        "Time (s)": fixed.training_seconds,
    }).sort_values(["Updates", "Method"])
    return (
        Table("02_400_gradient_cap", "Table 2. The 400-step gradient-cap comparison",
              "The two snapshot variants define different gradient caps. The sweep reuses the 350-step "
              "confirmation masks. Joint p-values are adjusted over the full sweep.", focus),
        Table("03_sweep_scores", "Table S1. Sweep scores at fixed updates",
              "Each row summarizes one method and one of the tested stopping points.", scores),
        Table("04_sweep_pairs", "Table S2. Sweep comparisons at fixed updates and gradient caps",
              "Paired 95% intervals are pointwise. Joint Holm p is repeated for the two baselines within each "
              "variant, horizon and budget condition.", data),
    )


def mean_scores(frame, *, scenario=False):
    return pd.DataFrame({
        **({"Mechanism": frame.scenario.map(SCENARIOS)} if scenario else {}),
        "Method": frame.method.map(name), "Masks": frame.masks,
        "Updates": frame.updates_mean, "Sample gradients": frame.gradient_examples_mean,
        "Accuracy (%)": frame.accuracy_pct_mean, "Macro-F1 (×100)": 100 * frame.macro_f1_mean,
        "Recall 0–4 (%)": frame.low_group_recall_pct_mean, "Test cross-entropy": frame.loss_mean,
        "Time (s)": frame.training_seconds_mean,
    })


def missingness(source):
    scores = source("fair_ipw", "summary").query(
        "checkpoint == 'same_budget' and method in ['adam', 'ppi_only']"
    )
    return Table("A1_missingness", "Table A1. Missingness and the soft PPI baseline",
                 "Five paired masks per mechanism. The common gradient cap is 281,600. "
                 "Adam completes 1,100 updates and PPI-only completes 550.", mean_scores(scores, scenario=True))


def teacher(source):
    summary = source("teacher_ablation", "summary").set_index("method")
    comparison = source("teacher_ablation", "paired_comparisons").query(
        "optimizer == 'adam' and method == 'ppi_only' and comparator == 'soft_distill'"
    ).iloc[0]
    distill, ppi = summary.loc["soft_distill"], summary.loc["ppi_only"]
    scores = pd.DataFrame([{
        "Comparison": "PPI-only minus soft distillation", "Setting": "MCAR, original 30K B pool",
        "Paired seeds": comparison.paired_seeds,
        "Soft distillation accuracy (%)": distill.accuracy_mean_pct, "PPI-only accuracy (%)": ppi.accuracy_mean_pct,
        "Delta accuracy (pp)": comparison.accuracy_gain_mean_pp,
        "CI low (pp)": comparison.ci95_low_pp, "CI high (pp)": comparison.ci95_high_pp,
        "Soft distillation loss": distill.test_loss_mean, "PPI-only loss": ppi.test_loss_mean,
        "Gradients per method": ppi.gradient_examples,
    }])
    return Table("A2_teacher_baseline", "Table A2. Same-teacher MCAR control",
                 "Both students combine visible labels and the same teacher. PPI-only adds the labeled "
                 "teacher correction. Loss is test cross-entropy.", scores)


def convert_effects(rows):
    scale = rows.metric.map({"macro_f1": 100.0}).fillna(1.0)
    return pd.DataFrame({
        "Mechanism": rows.scenario.map(SCENARIOS), "Contrast": rows.contrast,
        "Metric": rows.metric.map(METRIC_NAMES), "Paired masks": rows.paired_masks,
        "Delta": rows.mean_delta * scale, "CI low": rows.ci95_low * scale,
        "CI high": rows.ci95_high * scale, "Positive-delta masks": rows.improved_masks,
    })


def ipw(source):
    rows = source("fair_ipw", "paired_comparisons").query(
        "checkpoint == 'same_budget' and contrast in ['ipw_added_to_adam','ipw_added_to_ppi'] "
        "and metric in ['macro_f1','low_group_recall_pct']"
    ).copy()
    rows.contrast = rows.contrast.map({"ipw_added_to_adam": "IPW added to Adam",
                                      "ipw_added_to_ppi": "IPW added to PPI-only"})
    probe = source("fair_ipw", "gradient_diagnostics").query("scenario == 'mnar_severe'")
    measurements = probe.groupby("weights", sort=False, as_index=False).agg(
        masks=("mask_seed", "nunique"), centering=("centering_l2", "mean"),
        ppi=("ppi_trace_variance", "mean"), svrg=("svrg_total_trace_variance", "mean"),
    ).rename(columns={
        "weights": "Training weights", "masks": "Masks", "centering": "Centering error (L2)",
        "ppi": "PPI variance trace", "svrg": "Snapshot variance trace",
    })
    return (
        Table("B1_ipw", "Table B1. Effect of adding IPW",
              "Paired nominal 95% intervals at a common cap within the fair-IPW study. Positive-delta "
              "counts correspond to higher macro-F1 or recall.", convert_effects(rows)),
        Table("B1b_gradient_probe", "Table B1b. Severe-MNAR gradient probe",
              "Full-network probe at update 335 with a five-step-old snapshot. Snapshot variance includes "
              "the reference contribution across resampled anchors. This probe concerns the IPW experiment.",
              measurements),
    )


def hard_soft_effects(archived):
    hard_splits = archived("hard_targets", "split_counts")
    keys = ["scenario", "mask_seed"]
    digests = ["train_labels_id_sha256", "validation_labels_id_sha256"]
    soft_splits = archived("fair_ipw", "split_counts").merge(hard_splits[keys], on=keys)
    match = hard_splits.merge(soft_splits, on=keys, suffixes=("_hard", "_soft"), validate="one_to_one")
    if len(match) != len(hard_splits) or any((match[f"{key}_hard"] != match[f"{key}_soft"]).any() for key in digests):
        raise ValueError("Cannot pair the archived hard and soft arms. Their mask hashes differ.")
    hard = archived("hard_targets", "checkpoints").query("checkpoint == 'same_budget' and method == 'bounded_ppi'")
    soft = archived("fair_ipw", "checkpoints").query("checkpoint == 'same_budget' and method == 'ppi_only'")
    paired = hard.merge(soft, on=keys, suffixes=("_hard", "_soft"), validate="one_to_one")
    if len(paired) != len(match) or (paired.gradient_examples_hard != paired.gradient_examples_soft).any():
        raise ValueError("The archived hard and soft endpoint rows must have a common gradient budget.")
    rows = []
    for scenario, fits in paired.groupby("scenario", sort=False):
        for metric in ("macro_f1", "low_group_recall_pct"):
            differences = fits[f"{metric}_hard"] - fits[f"{metric}_soft"]
            n = len(differences)
            delta = differences.mean()
            radius = student_t.ppf(.975, n - 1) * differences.std(ddof=1) / math.sqrt(n)
            rows.append({"scenario": scenario, "contrast": "Hard target + cap minus original soft PPI",
                         "metric": metric, "paired_masks": n, "mean_delta": delta,
                         "ci95_low": delta - radius, "ci95_high": delta + radius,
                         "improved_masks": int((differences > 0).sum())})
    return pd.DataFrame(rows)


def targets(source, archived):
    choices = ["macro_f1", "low_group_recall_pct"]
    capped = source("soft_cap", "paired_comparisons").query(
        "checkpoint == 'same_budget' and metric in @choices"
    ).assign(contrast="Add cap to soft PPI")
    reliable = archived("hard_targets", "paired_comparisons").query(
        "checkpoint == 'same_budget' and metric in @choices "
        "and contrast in ['reliability_on_ppi','reliability_on_svrg']"
    ).copy()
    reliable.contrast = reliable.contrast.map({"reliability_on_ppi": "Add reliability weights to hard-target PPI",
                                               "reliability_on_svrg": "Add reliability weights to hard-target PPI-SVRG"})
    data = pd.concat([hard_soft_effects(archived), capped, reliable], ignore_index=True)
    return Table("B2_target_variants", "Table B2. Target, cap and reliability ablations",
                 "The hard-vs-soft rows pair archived masks and compare full historical implementations, "
                 "which also differ in temperature handling and loss scaling. Intervals are nominal.", convert_effects(data))


def full_pool(archived):
    scores = archived("v12_ablation", "summary")
    ppi_cost = scores.loc[scores.method == "ppi_only", "gradient_examples"].iloc[0]
    data = pd.DataFrame({
        "Method": scores.method.map(name), "Seeds": scores.seeds, "Updates": 550,
        "Accuracy (%)": scores.accuracy_mean_pct, "Sample gradients": scores.gradient_examples,
        "Cost relative to PPI-only": scores.gradient_examples / ppi_cost, "Time (s)": scores.training_seconds_mean,
    })
    return Table("C1_v12_full_pool", "Table C1. v1.2 full-pool and supervised-SVRG controls",
                 "Archived Windows MCAR run. All arms used 550 updates. The PPI-SVRG anchor used the 30K pool. "
                 "See the original paired-comparisons CSV for inference.", data)


def budget_variants(source):
    scores = source("mcar_budget", "summary")
    return Table("C2_earlier_budget_variants", "Table C2. Wider teacher batches and late snapshots",
                 "Earlier exploratory MCAR comparison, five student seeds. A cap may leave work unused "
                 "when one more whole update would exceed it.",
                 pd.DataFrame({"Gradient cap": scores.budget, "Method": scores.method.map(name),
                               "Seeds": scores.seeds, "Updates": scores.updates, "Sample gradients": scores.gradient_examples,
                               "Accuracy (%)": scores.accuracy_mean_pct, "Time (s)": scores.training_seconds_mean}))


def weighted_missingness(source):
    scores = source("weighted_missingness", "summary").query("checkpoint == 'same_budget'")
    return Table("A3_weighted_missingness", "Table A3. Earlier IPW-first missingness study",
                 "The original 30K student pool and five masks per mechanism. This protocol introduced IPW "
                 "before testing PPI and snapshots. The fair-IPW study added the unweighted PPI-only control.",
                 mean_scores(scores, scenario=True))


def weight_pilot(source):
    scores = source("mnar_weights_single", "summary")
    return Table("D3_weighting_pilot", "Table D3. Early selection-weight pilot",
                 "One mild-MNAR seed. Accuracy and group recall are descriptive.",
                 pd.DataFrame({
                     "Weight source": scores.weight_source, "Method": scores.method,
                     "Seeds": scores.successful_seeds, "Accuracy (%)": scores.accuracy_mean_pct,
                     "Macro-F1 (×100)": 100 * scores.macro_f1_mean,
                     "Recall 0–4 (%)": scores.low_group_recall_mean_pct, "Time (s)": scores.training_seconds_mean,
                 }))


def prior_pilot(source):
    scores = source("mnar_sensitivity", "summary")
    probe = source("mnar_sensitivity", "head_gradient_audit")
    averages = probe.groupby("method")["head_labeled_residual_minibatch_variance_trace"].mean()
    data = mean_scores(scores)
    data.insert(data.columns.get_loc("Time (s)"), "Worst-mix accuracy (%)", scores.worst_mix_accuracy_pct_mean)
    probe_methods = {"ppi_only": "ppi_only", "point_prior_ppi": "point_prior_ppi",
                     "sensitivity_ppi": "sensitivity_ppi_mean_prior"}
    data["Head residual variance trace"] = scores.method.map(probe_methods).map(averages)
    return Table("D1_mnar_prior_pilot", "Table D1. Severe-MNAR class-prior pilot",
                 "Fixed 400 updates and 204,800 sample gradients. The head diagnostic uses a common initialization. "
                 "Worst-mix accuracy uses empirical sensitivity scenarios.", data)


def paper(source):
    scores = source("paper", "summary")
    return Table("D2_paper_reproduction", "Table D2. Original paper reproduction",
                 "Fixed final epoch. Score differences are relative to the values reported in the reference paper.",
                 pd.DataFrame({
                     "Optimizer": scores.optimizer.map({"adam": "Adam", "momentum": "Momentum"}),
                     "Method": scores.method.map({"baseline": "Supervised", "ppi_svrg": "PPI-SVRG"}),
                     "Seeds": scores.successful_seeds, "Our accuracy (%)": scores.test_accuracy_mean_pct,
                     "Paper accuracy (%)": scores.paper_accuracy_pct,
                     "Difference (pp)": scores.difference_from_paper_pp, "Time (s)": scores.training_seconds_mean,
                 }))


def experiment_tables(source, archived):
    early = source("step_budget", "summary").query("checkpoint == 'same_work'")
    splits = source("snapshot_sweep", "split_counts")
    split_table = pd.DataFrame([{
        "Masks": splits.mask_seed.nunique(),
        "Training images": splits.train_pool.iloc[0], "Validation images": splits.validation_pool.iloc[0],
        "Official test images": 10000, "Mean visible train labels": splits.train_labels.mean(),
        "Mean visible validation labels": splits.validation_labels.mean(),
        "Mean visible train labels 0–4": splits.train_labels_0_4.mean(),
        "Mean visible validation labels 0–4": splits.validation_labels_0_4.mean(),
    }])
    return [
        *confirmation(source), *sweep(source),
        Table("05_main_split", "Table S3. Severe-MNAR student split",
              "Fixed image pools and mean label availability across evaluation masks.", split_table),
        missingness(source), teacher(source), weighted_missingness(source), *ipw(source),
        targets(source, archived), full_pool(archived), budget_variants(source),
        Table("C3_four_mechanism_budget", "Table C3. Early cross-mechanism gradient-cap comparison",
              "Five development masks per mechanism, common cap of 281,600. The 20-mask main result is a separate study.",
              mean_scores(early, scenario=True)),
        prior_pilot(source), paper(source), weight_pilot(source),
    ]
