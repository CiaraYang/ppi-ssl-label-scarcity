"""Generate the offline report page, publication figures and Excel-readable CSVs."""

from __future__ import annotations

from html import escape
import json
import os

import pandas as pd

from ppi_svrg.report_figures import draw_figures
from ppi_svrg.report_tables import experiment_tables

MAIN_GROUPS = ("snapshot_confirm", "snapshot_sweep")
COMPONENT_GROUPS = {
    *MAIN_GROUPS, "paper", "step_budget", "fair_ipw", "soft_cap", "teacher_ablation",
    "mnar_supervised_single", "mcar_budget", "weighted_missingness", "mnar_sensitivity",
    "mnar_weights_single",
}

STYLE = """
:root { color-scheme: light; --ink:#202b39; --muted:#515e70; --line:#dce4ed; --accent:#066e64; }
* { box-sizing:border-box; }
body { margin:0; font:16px/1.55 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
       color:var(--ink); background:#f5f8fb; }
main { max-width:1200px; margin:auto; padding:clamp(1rem,3.4vw,3rem); background:#fff; }
h1,h2,h3 { line-height:1.2; letter-spacing:-.025em; }
h1 { max-width:900px; margin:.4rem 0 1rem; font-size:clamp(2rem,5vw,3.45rem); }
h2 { margin:2.6rem 0 1rem; font-size:clamp(1.45rem,3vw,2rem); }
h3 { margin:1.15rem 0 .4rem; font-size:1.13rem; }
p { margin:.55rem 0 1rem; }
.subhead { max-width:820px; font-size:1.08rem; color:var(--muted); }
a { color:#07645c; text-underline-offset:.17em; }
nav { display:flex; flex-wrap:wrap; gap:.55rem 1.4rem; margin:1.2rem 0 1.75rem;
      border-block:1px solid var(--line); padding:.75rem 0; }
.highlights { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:.85rem; margin:1rem 0; }
.highlight { padding:1rem 1.15rem; background:#eef6f5; border-top:3px solid var(--accent); }
.highlight strong { display:block; margin:.15rem 0 .35rem; font-size:1.55rem; font-variant-numeric:tabular-nums; }
.highlight span { display:block; color:var(--muted); font-size:.94rem; }
figure { margin:1.25rem 0 1.75rem; padding:.75rem 1rem 1rem; border:1px solid var(--line); }
figure img { display:block; width:100%; height:auto; }
figcaption,.note { color:var(--muted); font-size:.92rem; }
.figlinks { margin:.35rem 0 0; display:flex; gap:1.1rem; font-size:.9rem; }
.table-area { overflow:auto; max-width:100%; margin:.55rem 0; border:1px solid var(--line); }
table { border-collapse:collapse; width:100%; text-align:left; font-size:.88rem;
        font-variant-numeric:tabular-nums; }
th,td { padding:.58rem .65rem; border-bottom:1px solid var(--line); }
thead th { background:#edf3f8; color:#203650; min-width:5rem; vertical-align:bottom; }
tbody tr:nth-child(even) { background:#f7fafc; }
tbody tr:last-child td { border-bottom:none; }
.table-section { margin:1rem 0 1.65rem; }
summary { cursor:pointer; color:#254267; font-weight:650; }
details { border-top:1px solid var(--line); padding:.8rem 0; }
code { background:#eef2f7; padding:.1rem .25rem; }
ul { padding-left:1.35rem; }
@media print { body { background:white; } main { padding:0; } nav,.figlinks { display:none; }
               figure,.table-section { break-inside:avoid; } }
"""

HTML_COLUMNS = {
    "01_confirmation": ("Comparison", "PPI-SVRG variant", "Baseline", "Baseline updates", "SVRG gradients",
                        "Baseline gradients", "Delta accuracy (pp)", "95% CI (pp)", "Joint Holm p"),
    "02_400_gradient_cap": ("PPI-SVRG variant", "Baseline", "Baseline updates", "SVRG gradients",
                            "Baseline gradients", "Delta accuracy (pp)", "95% CI (pp)", "Joint Holm p"),
}


def archive_reader(root):
    def load(group, filename):
        return pd.read_csv(root / group / f"{filename}.csv", encoding="utf-8-sig")
    return load


def read_runs(runs):
    if runs is None:
        return set()
    if not runs.is_dir():
        raise ValueError(f"Runs directory does not exist: {runs}")
    groups = set()
    for group in COMPONENT_GROUPS:
        marker = runs / group / "completed.json"
        if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("quick") is False:
            groups.add(group)
    if not groups:
        raise ValueError("No completed full studies found in --runs. Smoke outputs are excluded from the report.")
    if groups.intersection(MAIN_GROUPS) and not set(MAIN_GROUPS).issubset(groups):
        raise ValueError("The main run needs both the 350-step confirmation and the step sweep.")
    return groups


def format_numeric(column, value):
    if pd.isna(value):
        return "—"
    if column.endswith("Holm p"):
        return f"{value:.3g}"
    if column in ("Delta accuracy (pp)", "Delta", "CI low", "CI high", "Difference (pp)"):
        return f"{value:+.3f}"
    if ("gradients" in column.lower() or "updates" in column.lower() or "mask" in column.lower()
            or column in ("Horizon", "Seeds", "Paired seeds", "Gradient cap", "Unique auxiliary pool images")):
        return f"{value:,.0f}"
    if "loss" in column.lower() or "entropy" in column.lower():
        return f"{value:.4f}"
    return f"{value:.2f}"


def table_html(table, *, csv_only=False):
    path = f"tables/{table.slug}.csv"
    info = f'<p class="note">{escape(table.note)} <a href="{path}">CSV</a></p>'
    if csv_only:
        return f'<div class="table-section"><h3>{escape(table.title)}</h3>{info}</div>'
    frame = table.data.copy()
    if table.slug in HTML_COLUMNS:
        frame["95% CI (pp)"] = [f"[{low:+.3f}, {high:+.3f}]" for low, high in
                                zip(frame["CI low (pp)"], frame["CI high (pp)"])]
        frame = frame[list(HTML_COLUMNS[table.slug])]
    for column in frame.select_dtypes(include="number"):
        frame[column] = frame[column].map(lambda value: format_numeric(column, value))
    output = frame.to_html(index=False, border=0, na_rep="—", justify="left")
    return (f'<section class="table-section" id="{table.slug}"><h3>{escape(table.title)}</h3>'
            f'{info}<div class="table-area">{output}</div></section>')


def figure_html(descriptor):
    slug, title, note = descriptor
    return (f'<figure><h3>{escape(title)}</h3><img src="figures/{slug}.png" alt="{escape(title)}">'
            f'<figcaption>{escape(note)}</figcaption><p class="figlinks"><a href="figures/{slug}.pdf">Vector PDF</a>'
            f'<a href="figures/{slug}.png">PNG</a></p></figure>')


def highlight_cards(figures_tables):
    confirm = figures_tables["01_confirmation"].data
    row = confirm[(confirm.Comparison == "Same updates") & (confirm.Baseline == "PPI-only")].iloc[0]
    focus = figures_tables["02_400_gradient_cap"].data
    light = focus[(focus["PPI-SVRG variant"] == "PPI-SVRG (lightweight)") & (focus.Baseline == "PPI-only")].iloc[0]
    extra = 100 * (light["SVRG gradients"] / light["Baseline gradients"] - 1)
    cards = [
        ("Original snapshot at 350 updates", f'{row["Delta accuracy (pp)"]:+.3f} pp',
         f'vs PPI-only at equal updates. Joint Holm p = {row["Joint Holm p"]:.3g}.'),
        ("Lightweight snapshot at 400 updates", f'{light["Delta accuracy (pp)"]:+.3f} pp',
         f'vs PPI-only at a shared cap. Actual sample-gradient counts differ by {extra:+.2f}%. '
         f'Joint Holm p = {light["Joint Holm p"]:.3g}.'),
    ]
    return '<div class="highlights">' + "".join(
        f'<div class="highlight">{escape(label)}<strong>{escape(value)}</strong><span>{escape(note)}</span></div>'
        for label, value, note in cards
    ) + '</div>'


def relative_link(out, path):
    try:
        return escape(os.path.relpath(path, out).replace(os.path.sep, "/"), quote=True)
    except ValueError:
        return None


def html_index(archive, out, tables, figures, fresh):
    table_map = {table.slug: table for table in tables}
    figure_map = {figure[0]: figure for figure in figures}
    main = "".join(figure_html(figure_map[key]) for key in (
        "fig_01_accuracy_by_update", "fig_02_paired_accuracy_gains", "fig_03_sample_gradient_budget",
    ))
    main += "".join(table_html(table_map[key]) for key in
                    ("01_confirmation", "01b_confirmation_scores", "02_400_gradient_cap"))
    main += table_html(table_map["03_sweep_scores"], csv_only=True)
    main += table_html(table_map["04_sweep_pairs"], csv_only=True)
    main += table_html(table_map["05_main_split"], csv_only=True)
    appendix = [
        ("A. Missingness and teacher controls", ("A1_missingness", "A2_teacher_baseline",
                                                 "A3_weighted_missingness"), ("fig_a1_missingness",)),
        ("B. IPW, soft targets and reliability", ("B1_ipw", "B1b_gradient_probe", "B2_target_variants"), ()),
        ("C. Snapshot and supervised controls", ("C1_v12_full_pool", "C2_earlier_budget_variants",
                                                 "C3_four_mechanism_budget"), ("fig_c1_cross_mechanism_sweep",)),
        ("D. Class-prior pilot and reproduction", ("D1_mnar_prior_pilot", "D2_paper_reproduction",
                                                  "D3_weighting_pilot"), ()),
    ]
    contents = ""
    for title, table_keys, figure_keys in appendix:
        block = "".join(figure_html(figure_map[key]) for key in figure_keys)
        block += "".join(table_html(table_map[key]) for key in table_keys)
        contents += f'<details><summary>{escape(title)}</summary>{block}</details>'
    notes = archive.parent / "docs"
    links = []
    for label, path in (("Theory derivation", notes / "theory.md"), ("Discussion guide", notes / "discussion_zh.md"),
                        ("Source and rerun guide", notes / "sources.md"), ("Raw CSVs", archive)):
        address = relative_link(out, path)
        if address:
            links.append(f'<a href="{address}">{escape(label)}</a>')
    provenance = ("Rebuilt from the bundled experiment exports." if not fresh else
                  "Completed reruns used for " + ", ".join(sorted(fresh)) + ". Remaining tables use the bundled exports.")
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MNIST PPI-SVRG results</title><style>{STYLE}</style></head>
<body><main>
<header><h1>MNIST PPI-SVRG results</h1>
<p class="subhead">How much does a frozen-teacher snapshot improve accuracy when student updates or sample-gradient computations are limited?</p>
<nav aria-label="Report sections"><a href="#main">Main results</a><a href="#appendix">Appendix</a><a href="#protocol">Study protocol</a></nav>
</header>
<section id="main"><h2>Severe MNAR</h2>
{highlight_cards(table_map)}
<p>The 350-update confirmation and the step sweep use the same 20 evaluation masks. The 400-update result comes from the exploratory sweep. Intervals quantify paired differences across masks on one fixed test set.</p>
{main}
</section>
<section id="appendix"><h2>Appendix</h2>{contents}</section>
<section id="protocol"><h2>Study protocol</h2>
<p>The teacher uses 30,000 fully labeled MNIST training images. The student uses a separate pool of 24,000 training images and 6,000 validation images. The main studies use a fixed 10,000-image test set and a label budget of 3,000 in expectation across the student training and validation pools. Digits 0–4 have one-twentieth the label availability of digits 5–9 in severe MNAR.</p>
<p>PPI-only uses the frozen teacher on both the auxiliary pool and the visible batch. Soft distillation uses the same teacher and true-label supervision, with only the pool teacher term. The main arms use unit training weights. Candidate selection at 350 uses held-out labels and simulated propensity weights for validation scoring.</p>
<p class="note">{escape(provenance)}</p><div class="figlinks">{''.join(links)}</div>
</section>
</main></body></html>"""


def build_report(archive, out, runs=None):
    archived = archive_reader(archive)
    fresh = read_runs(runs)
    rerun = archive_reader(runs) if fresh else archived

    def source(group, filename):
        return (rerun if group in fresh else archived)(group, filename)

    tables = experiment_tables(source, archived)
    table_dir, figure_dir = out / "tables", out / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for table in tables:
        table.data.to_csv(table_dir / f"{table.slug}.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    figures = draw_figures(source, figure_dir)
    index = out / "index.html"
    index.write_text(html_index(archive, out, tables, figures, fresh), encoding="utf-8")
    print(f"Saved report, {len(figures)} figures (PNG and PDF), and {len(tables)} tables: {index}")
