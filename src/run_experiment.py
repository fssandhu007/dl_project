"""Experiment runner: train KANs on the synthetic benchmark and compare
coverage scores against baselines.   (needs torch)

    python run_experiment.py --funcs sin kan_ex2d prod2d --seeds 3
    python run_experiment.py --shallow --funcs sin          # no hidden layer: layer-wise == input-level (control)

Reports, per function (mean over seeds), for each score:
  spearman  : Spearman(score, normalised error) on the test set
  partial   : same, after controlling for bounding-box distance
  auroc     : failure detection AUROC (failure = err > 95th pct of validation err)
"""
import argparse
import numpy as np
import pandas as pd
import torch

from benchmark import FUNCS, make_dataset
from kan import KAN, fit
from oog import coverage_scores
from evaluation import (bbox_distance, knn_distance, mahalanobis, HistogramScore, spearman,
                        partial_spearman, partial_spearman_multi, failure_threshold, auroc, risk_coverage, incremental_auroc,
                        hidden_layer_diagnostics, region_diagnostics)


CONTROLS = ("B0_bbox", "B4_pred_dev", "B5_out_overshoot")


def to_np(t):
    return t.detach().cpu().numpy().astype("float64")


def run_one(name, seed, a, keep=None):
    torch.manual_seed(seed)
    data = make_dataset(name, noise=a.noise, D=a.D, seed=seed, hole=(0.4, 0.6) if a.hole else None,
                        legacy_draw=getattr(a, "legacy_data", False))
    d = data["d"]
    mu, sd = data["ytr"].mean(), data["ytr"].std()
    T = lambda x: torch.tensor(x, dtype=torch.float32)
    Xtr, ytr = T(data["Xtr"]), T((data["ytr"] - mu) / sd)

    widths = [d, 1] if a.shallow else [d, a.hidden, 1]
    model = KAN(widths, G=a.G, k=a.k, input_range=(0.0, 1.0), hidden_range=a.hidden_range, base_fn=not a.no_base)
    model.set_input_grid(Xtr, pad=0.0)
    train_loss = fit(model, Xtr, ytr, epochs=a.epochs, lr=a.lr)
    model.freeze_support(Xtr)
    model.eval()

    def predict(X):
        with torch.no_grad():
            y, inputs = model(T(X), return_inputs=True)
        return to_np(y.squeeze(-1)) * sd + mu, [to_np(h) for h in inputs]

    _, in_tr = predict(data["Xtr"])
    yv, in_val = predict(data["Xval"])
    yt, in_te = predict(data["Xte"])
    e_val = np.abs(yv - data["yval"]) / data["sigma"]
    e_te = np.abs(yt - data["yte"]) / data["sigma"]
    fail = e_te > failure_threshold(e_val)

    sup, imp = model.support(), model.importance(Xtr)
    g_u = coverage_scores(in_te, sup["grid_lo"], sup["grid_hi"], sup["cell"], a.k)
    g_i = coverage_scores(in_te, sup["grid_lo"], sup["grid_hi"], sup["cell"], a.k, weights=imp)
    d_u = coverage_scores(in_te, sup["data_lo"], sup["data_hi"], sup["cell"], a.k)
    hist = HistogramScore().fit(in_tr).score(in_te)

    bbox = bbox_distance(data["Xtr"], data["Xte"])
    # output-magnitude controls: how far the PREDICTION is from the training mean / training output range
    pred_dev = np.abs(yt - mu) / data["sigma"]
    out_over = np.maximum(0.0, np.maximum(data["ytr"].min() - yt, yt - data["ytr"].max())) / data["sigma"]
    scores = {
        "B0_bbox": bbox,
        "B4_pred_dev": pred_dev,
        "B5_out_overshoot": out_over,
        "B1_mahalanobis": mahalanobis(data["Xtr"], data["Xte"]),
        "B2_knn": knn_distance(data["Xtr"], data["Xte"]),
        "B3_hist_input": hist[:, 0],
        "B3_hist_sum": hist.sum(1),
        "OOG_input_soft": g_u["soft_layer"][:, 0],
        "OOG_input_raw": g_u["raw_layer"][:, 0],
        "OOG_layer_raw_sum": g_u["raw_sum"],
        "OOG_layer_soft_max": g_u["soft_max"],
        "OOG_layer_soft_sum": g_u["soft_sum"],
        "OOG_layer_hard_max": g_u["hard_max"],
        "OOG_layer_soft_sum_imp": g_i["soft_sum"],
        "OOG_data_support_sum": d_u["soft_sum"],
    }
    outside = bbox > 0          # test points outside the training box
    rows = [{"func": name, "seed": seed, "score": s, "spearman": spearman(v, e_te),
             "spearman_out": spearman(v[outside], e_te[outside]) if outside.sum() > 10 else np.nan,
             "partial": np.nan if s == "B0_bbox" else partial_spearman(v, e_te, bbox),
             "partial_mag": np.nan if s in CONTROLS else partial_spearman_multi(v, e_te, [bbox, pred_dev, out_over]),
             "partial_out_mag": (np.nan if (s in CONTROLS or outside.sum() <= 10) else
                                 partial_spearman_multi(v[outside], e_te[outside],
                                                        [bbox[outside], pred_dev[outside], out_over[outside]])),
             "auroc_out_rel": auroc(v[outside], (e_te > 0.1)[outside]) if outside.sum() > 10 else np.nan,
             "auroc": auroc(v, fail), "aurc": risk_coverage(v, e_te)[2]} for s, v in scores.items()]

    base = np.column_stack([scores["B0_bbox"], scores["B1_mahalanobis"], scores["B2_knn"]])
    extra = np.column_stack([scores["OOG_layer_soft_max"], scores["OOG_layer_soft_sum_imp"]])
    try:
        inc = incremental_auroc(base, extra, fail.astype(int), seed)
    except Exception:
        inc = (np.nan, np.nan)

    # diagnostics: do in-distribution validation samples already escape hidden grids?
    g_val = coverage_scores(in_val, sup["grid_lo"], sup["grid_hi"], sup["cell"], a.k)
    diag = {"func": name, "seed": seed, "train_mse": train_loss, "val_err_med": float(np.median(e_val)),
            "ID_escape_rate_per_layer": g_val["hard_layer"].mean(0).round(3).tolist(),
            "test_fail_rate": float(fail.mean()), "inc_auroc_base": inc[0], "inc_auroc_with_oog": inc[1],
            "hidden_range": a.hidden_range,
            "ID_hidden_escape": float(g_val["hard_layer"][:, 1:].mean()) if g_val["hard_layer"].shape[1] > 1 else 0.0}
    diag.update(hidden_layer_diagnostics(g_u, e_te))
    diag.update(region_diagnostics(scores, e_te, outside, data["hole"]))
    diag["base_fn"] = not a.no_base
    if keep is not None:
        keep.update({"dist": data["dist"], "err": e_te, "scores": scores, "fail": fail})
    return rows, diag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--funcs", nargs="+", default=list(FUNCS))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--hidden", type=int, default=5)
    p.add_argument("--shallow", action="store_true")
    p.add_argument("--no_base", action="store_true", help="remove the SiLU base term (H5 ablation)")
    p.add_argument("--hole", action="store_true", help="remove training slab x0 in [0.4,0.6) (E5)")
    p.add_argument("--legacy_data", action="store_true", help="draw order of the initial E0 experiments (exact reproduction of those CSVs)")
    p.add_argument("--G", type=int, default=5)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--hidden_range", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=1500)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--D", type=float, default=1.0)
    p.add_argument("--out", default="results.csv")
    a = p.parse_args()

    rows, diags = [], []
    for name in a.funcs:
        for seed in range(a.seeds):
            r, dg = run_one(name, seed, a)
            rows += r
            diags.append(dg)
            print(f"done {name} seed {seed}: train MSE {dg['train_mse']:.2e}, "
                  f"ID escape/layer {dg['ID_escape_rate_per_layer']}")
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.DataFrame(diags).to_csv(a.out.replace(".csv", "_diagnostics.csv"), index=False)
    pd.set_option("display.width", 200)
    for m in ["spearman", "partial", "auroc"]:
        print(f"\n=== {m} (mean over seeds) ===")
        print(df.pivot_table(index="score", columns="func", values=m, aggfunc="mean").round(3))
    print("\n=== incremental failure AUROC (baselines B0-B2 vs + layer-wise coverage) ===")
    print(pd.DataFrame(diags).groupby("func")[["inc_auroc_base", "inc_auroc_with_oog"]].mean().round(3))


if __name__ == "__main__":
    main()
