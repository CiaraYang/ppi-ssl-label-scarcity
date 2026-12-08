"""Shared method names and publication plot style; importing names does not import pyplot."""

SCEN = {"mnar_severe": "Severe MNAR", "mcar": "MCAR"}
NAME = {
    "soft_distill": "Soft distillation", "ppi": "Bounded PPI", "ppi_unbounded": "Original PPI",
    "snapshot_standard": "Standard snapshot", "snapshot_light": "Light snapshot",
    "svrg_pool": "Pool-side SVRG", "labelled_svrg": "Labelled-side SVRG",
    "sgd_const": "SGD (constant step)", "sgd_decay": "SGD (decaying step)",
    "sgd_avg": "Averaged SGD", "adam": "Adam", "svrg": "SVRG",
    "exact": "PPI reference solution", "soft_distill_exact": "Soft-distillation reference",
}
COLOR = {
    "soft_distill": "#009E73", "ppi": "#222222", "ppi_unbounded": "#8A8F98",
    "snapshot_standard": "#0072B2", "snapshot_light": "#D89000",
    "svrg_pool": "#CC79A7", "labelled_svrg": "#5F69A8",
    "svrg": "#D55E00", "sgd_avg": "#009E73", "sgd_decay": "#B78800",
    "adam": "#0072B2", "sgd_const": "#8A8F98", "exact": "#333333",
    "soft_distill_exact": "#CC79A7",
}
MARKER = {"svrg": "o", "sgd_avg": "^", "sgd_decay": "D", "adam": "s", "sgd_const": "v",
          "snapshot_standard": "o", "snapshot_light": "s"}
for base in ("sgd_avg", "sgd_decay", "adam"):
    for suffix, label in (("pc", "PC"), ("pcall", "PC-all")):
        method = f"{base}_{suffix}"
        NAME[method] = f"{NAME[base]} + {label}"
        COLOR[method], MARKER[method] = COLOR[base], MARKER[base]


def configure():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#666666", "axes.linewidth": 0.7,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#DADDE2", "grid.alpha": 0.65, "grid.linewidth": 0.6,
        "lines.linewidth": 1.9, "figure.dpi": 130, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
