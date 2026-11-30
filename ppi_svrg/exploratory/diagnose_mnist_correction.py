"""Local final-head diagnostics on OBSERVED labels; never train or tune on test.

The saved final model is treated as a new snapshot, with the last epoch's fixed
caps, coefficients and beta. This is not a replay of the actual training path.
Only the final affine layer is examined, not the full network. Centered-energy
shares decompose empirical trace covariance; raw squared norms are not variance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F


class HeadMoments:
    def __init__(self):
        self.groups = {}

    def update(self, features, logits, labels, teacher, weights, beta, *,
               soft=False, temperature=1.0, coefficients=None, cap=None):
        n, classes = logits.shape
        target = teacher.argmax(-1)
        w = weights.detach().cpu().double()
        logits = logits.detach().cpu()
        labels, target = labels.cpu(), target.cpu()
        f = features.detach().cpu().double()
        f = torch.cat([f, torch.ones(n, 1, dtype=f.dtype)], dim=1)
        c = torch.ones(classes, dtype=torch.float64) if coefficients is None else coefficients.cpu().double()
        g = (logits.softmax(-1).double() - F.one_hot(labels, classes)) * w[:, None]
        if soft:
            h = temperature * ((logits / temperature).softmax(-1) -
                               (teacher.detach().cpu() / temperature).softmax(-1)).double()
        else:
            h = logits.softmax(-1).double() - F.one_hot(target, classes)
            if cap is not None:
                maximum = cap.detach().cpu()[target] if isinstance(cap, torch.Tensor) else cap
                h *= (F.cross_entropy(logits, target, reduction="none") <= maximum)[:, None]
        h = h * (beta * w * c[target])[:, None]
        r = g - h
        scale = f.square().sum(-1)
        g2, h2, r2 = [scale * v.square().sum(-1) for v in (g, h, r)]
        correct = target == labels
        masks = {"all": torch.ones(n, dtype=torch.bool),
                 "teacher_correct": correct, "teacher_wrong": ~correct}
        masks.update({f"digit_{digit}": labels == digit for digit in range(classes)})
        for name, mask in masks.items():
            if name not in self.groups:
                self.groups[name] = {"count": 0, "weight_sum": 0.0, "weight_sq_sum": 0.0,
                    "supervised_energy": 0.0, "auxiliary_energy": 0.0, "residual_energy": 0.0,
                    "sum_residual": torch.zeros(classes * f.shape[1], dtype=torch.float64)}
            a = self.groups[name]
            a["count"] += int(mask.sum())
            a["weight_sum"] += float(w[mask].sum())
            a["weight_sq_sum"] += float(w[mask].square().sum())
            for name2, value in [("supervised_energy", g2), ("auxiliary_energy", h2), ("residual_energy", r2)]:
                a[name2] += float(value[mask].sum())
            a["sum_residual"] += (r[mask].T @ f[mask]).reshape(-1)

    def rows(self):
        total = self.groups["all"]
        n = total["count"]
        mean = total["sum_residual"] / n
        norm_mean = float(mean.square().sum())
        centered_total = max(0.0, total["residual_energy"] - n * norm_mean)
        rows = []
        for group, a in self.groups.items():
            count = a["count"]
            centered = max(0.0, a["residual_energy"] -
                           2 * float(a["sum_residual"] @ mean) + count * norm_mean)
            rows.append({"group":group, "observed_count":count, "label_fraction":count/n,
                "weight_mean":a["weight_sum"]/count if count else None,
                "weight_mass_fraction":a["weight_sum"]/total["weight_sum"],
                "effective_count":a["weight_sum"]**2/a["weight_sq_sum"] if a["weight_sq_sum"] else 0,
                "supervised_squared_norm_sum":a["supervised_energy"],
                "scaled_auxiliary_squared_norm_sum":a["auxiliary_energy"],
                "residual_squared_norm_sum":a["residual_energy"],
                "residual_centered_energy":centered,
                "residual_variance_share":centered/centered_total if centered_total>1e-14 else None,
                "trace_variance_contribution":centered/n})
        return rows


def saved_controls(saved, config, method):
    classes = 10
    c = torch.ones(classes)
    cap = None if method in ("hard_unbounded", "ppi_original", "stable_soft") else config["aux_cap"]
    epoch = saved["epoch"]
    if method in ("quantile_bounded", "classwise_quantile"):
        records = [r for r in saved["cap_history"] if r["epoch"] == epoch]
        if len(records) != classes:
            raise ValueError("Incomplete saved class-cap history")
        cap = torch.tensor([next(r["cap"] for r in records if r["teacher_stratum"]==s) for s in range(classes)])
    if method in ("classwise_bounded", "classwise_quantile"):
        records = [r for r in saved["class_history"] if r["epoch"] == epoch]
        if len(records) != classes:
            raise ValueError("Incomplete saved coefficient history")
        c = torch.tensor([next(r["coefficient"] for r in records if r["teacher_stratum"]==s) for s in range(classes)])
    return c, cap, float(saved["curves"][-1]["end_epoch_beta"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    if a.batch_size<1 or a.threads<1:
        parser.error("batch size and threads must be positive")
    from ppi_svrg.models import StudentMLP
    from ppi_svrg.mnist_data import load_mnist
    from ppi_svrg.mnar_core import reference_prior, selection_weights
    from ppi_svrg.run_mnist_ppi_svrg import write_csv, save_json
    from ppi_svrg.run_mnist_mnar_combination import file_sha
    torch.set_num_threads(a.threads)
    refpath = a.reference_run.expanduser().resolve()
    root, out = a.run_root.expanduser().resolve(), a.out.expanduser().resolve()
    if out == refpath or refpath in out.parents or out == root:
        parser.error("Use a separate diagnostic output directory")
    configs = [root/"run_config.json"] if (root/"run_config.json").exists() else sorted(root.glob("mask_*/run_config.json"))
    if not configs:
        parser.error("No completed V2 run found; run pilot first or specify --run-root")
    x, y, _xt, _yt, info = load_mnist(a.data_dir)
    del _xt, _yt  # No test metric is evaluated by this diagnostic.
    ref = json.loads((refpath/"run_config.json").read_text(encoding="utf-8-sig"))
    if info["array_sha256"] != ref["dataset_sha256"]:
        raise ValueError("MNIST differs from the reference data")
    with np.load(refpath/"split_manifest.npz",allow_pickle=False) as split:
        ia, full_ib = split["A_train_indices"], split["B_train_indices"]
    teacher_all = torch.load(refpath/"teacher_logits_B.pt",map_location="cpu",weights_only=True)
    prior = reference_prior(y[ia])
    all_rows, skipped = [], []
    for path in configs:
        cfg = json.loads(path.read_text())
        if not cfg.get("version", "").startswith("mnist-classwise-bounded-"):
            raise ValueError(f"Not a V2 run: {path}")
        for key, filename in [("split_sha256","split_manifest.npz"),("logits_sha256","teacher_logits_B.pt")]:
            if cfg[key] != file_sha(refpath/filename):
                raise ValueError(f"Reference cache differs from {path}: {filename}")
        if cfg["dataset_sha256"] != info["array_sha256"]:
            raise ValueError("Run and dataset hashes differ")
        ib = full_ib[:cfg["main_n"]]
        teacher = teacher_all[:len(ib)]
        for final in sorted(path.parent.glob("*/*/final.json")):
            record = json.loads(final.read_text())
            method = record["method"]
            if record["status"]!="completed" or method=="distill_only":
                skipped.append({"run":str(final.parent),"reason":"no observed-label correction or incomplete fit"})
                continue
            checkpoint = final.parent/"checkpoint.pt"
            if not checkpoint.exists():
                skipped.append({"run":str(final.parent),"reason":"checkpoint not available"})
                continue
            saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
            if saved["epoch"] != cfg["epochs"]:
                skipped.append({"run":str(final.parent),"reason":"partial checkpoint; resume original training command"})
                continue
            with np.load(final.parent.parent/"mask.npz",allow_pickle=False) as mask:
                ids, pi = mask["visible_positions_B"], mask["oracle_pi_visible"]
            if len(ids)!=record["observed_labels"] or np.any((ids<0)|(ids>=len(ib))):
                raise ValueError("Visible-label mask is inconsistent")
            # Only these visible B labels are passed to the diagnostic.
            visible_y = y[ib[ids]].copy()
            if method in ("ppi_original","bounded_unweighted"):
                weight = np.ones(len(ids),dtype=np.float32)
            else:
                weight,_ = selection_weights(visible_y,pi,len(ib),cfg["weight_source"],prior,
                                            "mnar_class",cfg["ess_floor_fraction"])
            model = StudentMLP()
            model.load_state_dict(saved["model"])
            model.eval()
            c, cap, beta = saved_controls(saved,cfg,method)
            moments = HeadMoments()
            with torch.no_grad():
                for start in range(0,len(ids),a.batch_size):
                    local = slice(start,min(start+a.batch_size,len(ids)))
                    positions = ids[local]
                    f = torch.from_numpy(x[ib[positions],None]).float()/255
                    for layer in list(model.children())[:-1]:
                        f = layer(f)
                    logits = model[-1](f)
                    moments.update(f,logits,torch.from_numpy(visible_y[local]),teacher[positions],
                        torch.from_numpy(weight[local]),beta,soft=method in ("ppi_original","stable_soft"),
                        temperature=cfg["ppi_config"][cfg["optimizer"]]["temperature"],coefficients=c,cap=cap)
            prefix = {"mask_seed":cfg["mask_seed"],"case":record["case"],"ratio":record["ratio"],
                      "method":method,"seed":record["seed"],"checkpoint_epoch":saved["epoch"],
                      "beta":beta,"smoke_only":cfg["smoke"],
                      "analysis":"final_model_as_new_snapshot_with_last_epoch_controls"}
            all_rows.extend({**prefix,**r} for r in moments.rows())
    if not all_rows:
        raise ValueError("No completed correction checkpoints available to diagnose")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"teacher_error_influence.csv",[r for r in all_rows if not r["group"].startswith("digit_")])
    write_csv(out/"per_class_influence.csv",[r for r in all_rows if r["group"].startswith("digit_")])
    save_json(out/"diagnostic_scope.json",{"run_root":str(root),"skipped":skipped,
        "uses_test_metrics":False,"uses_hidden_B_labels":False,
        "scope":"Final affine layer; final model as a new snapshot with saved last-epoch controls. Not a replay of actual training or causal proof.",
        "variance_definition":"sum ||r_i-mean(r)||^2 / n; group shares use the same global mean. The population anchor is constant over labeled minibatches and does not affect their conditional covariance."})
    print(f"Saved observed-label influence diagnostics to {out}",flush=True)


if __name__ == "__main__":
    main()
