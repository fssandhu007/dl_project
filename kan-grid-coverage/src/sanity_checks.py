"""Runs WITHOUT torch. (1) unit checks of the maths, (2) a Week-1 style demo:
fit an additive 1-layer 'KAN' (spline + SiLU base) by ridge least squares on
[0,1], then see how coverage relates to extrapolation error.

    python check_numpy.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bspline import bspline_basis, make_grid_np
from oog import overshoot, coverage_scores
from evaluation import (bbox_distance, spearman, partial_spearman, failure_threshold,
                        auroc, risk_coverage, HistogramScore)
from benchmark import FUNCS, make_dataset


def check_basis():
    G, k = 5, 3
    grid = make_grid_np([0.0], [1.0], G, k)
    h = 1.0 / G
    x_in = np.linspace(0, 1 - 1e-9, 400)[:, None]
    B = bspline_basis(x_in, grid, k)
    assert B.shape == (400, 1, G + k)
    assert np.allclose(B.sum(-1), 1.0), "partition of unity fails inside the grid"
    assert B.min() > -1e-12
    x_edge = np.array([[1.0 + 0.5 * h]])                     # half a cell past the edge
    s = bspline_basis(x_edge, grid, k).sum()
    assert 0 < s < 1, "spline should be partially lost just past the edge"
    x_far = np.array([[1.0 + k * h + 1e-6], [-k * h - 1e-6], [5.0]])
    assert np.allclose(bspline_basis(x_far, grid, k), 0.0), "bases must vanish k cells past the edge"
    print(f"[ok] basis: sums to 1 inside; partial at +0.5 cell (sum={s:.3f}); exactly 0 beyond k={k} cells")


def check_scores():
    lo, hi, cell = [np.zeros(4)], [np.ones(4)], [np.full(4, 0.2)]
    h = np.array([[0.5, 1.1, 1.5, -0.3]])                    # overshoot in cells: 0, .5, 2.5, 1.5
    r = coverage_scores([h], lo, hi, cell, k=3)
    assert np.allclose(r["soft_layer"], np.mean([0, .5 / 3, 2.5 / 3, 1.5 / 3]))
    assert np.allclose(r["hard_layer"], 0.75)
    r2 = coverage_scores([h, np.zeros((1, 2))], lo + [np.zeros(2)], hi + [np.ones(2)], cell + [np.full(2, .2)], 3)
    assert r2["origin"][0] == 1
    print("[ok] overshoot / soft / hard / origin-depth on a hand-computed example")


def check_metrics():
    rng = np.random.default_rng(0)
    c = rng.normal(size=500)
    s = c + 0.3 * rng.normal(size=500)
    e = c + 0.3 * rng.normal(size=500)
    assert spearman(s, e) > 0.6
    assert abs(partial_spearman(s, e, c)) < abs(spearman(s, e))   # control removes shared signal
    assert np.isnan(spearman(np.zeros(10), np.arange(10.0)))
    cov, risk, aurc = risk_coverage(s, np.exp(e))
    assert risk[0] < risk[-1]
    print("[ok] spearman / partial spearman / risk-coverage behave sensibly")


def silu(x):
    return x / (1 + np.exp(-x))


def fit_additive(Xtr, ytr, G=8, k=3, lam=1e-6):
    grid = make_grid_np(Xtr.min(0), Xtr.max(0), G, k)
    feats = lambda X: np.hstack([bspline_basis(X, grid, k).reshape(len(X), -1), silu(X), np.ones((len(X), 1))])
    A = feats(Xtr)
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
    return (lambda X: feats(X) @ w), grid


def demo():
    names = ["linear_tail", "cubic", "sin", "exp"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    print("\nDemo: additive spline+SiLU model fitted on [0,1], tested on [-1,2]")
    print(f"{'function':12s} {'tail':22s} {'spearman(soft OOG, err)':>24s} {'AUROC fail':>11s} {'median err in-grid':>19s} {'median err out':>15s}")
    for ax, name in zip(axes, names):
        data = make_dataset(name, D=1.0, seed=0)
        predict, grid = fit_additive(data["Xtr"], data["ytr"])
        err = lambda X, y: np.abs(predict(X) - y) / data["sigma"]
        e_val, e_te = err(data["Xval"], data["yval"]), err(data["Xte"], data["yte"])
        lo, hi = grid[:, 3], grid[:, -4]
        cell = (hi - lo) / 8
        soft = coverage_scores([data["Xte"]], [lo], [hi], [cell], k=3)["soft_layer"][:, 0]
        fail = e_te > failure_threshold(e_val)
        inside = soft == 0
        print(f"{name:12s} {FUNCS[name][2]:22s} {spearman(soft, e_te):24.3f} {auroc(soft, fail):11.3f} "
              f"{np.median(e_te[inside]):19.4f} {np.median(e_te[~inside]):15.3f}")
        xs = np.linspace(-1, 2, 400)[:, None]
        ax.axvspan(lo[0], hi[0], color="tab:cyan", alpha=0.15)
        ax.plot(xs, FUNCS[name][0](xs), "k--", lw=1, label="true f")
        ax.plot(xs, predict(xs), "tab:red", lw=1.6, label="fit")
        ax.set_title(name, fontsize=10)
        ax.set_ylim(np.percentile(FUNCS[name][0](xs), [0, 100]) + np.array([-1, 1]) * 1.5)
    axes[0].legend(fontsize=8)
    fig.suptitle("Shaded = grid support. Outside it the learned spline vanishes; only the SiLU base term remains.", fontsize=10)
    fig.tight_layout()
    fig.savefig("demo_1d_fit.png", dpi=130)
    print("saved demo_1d_fit.png")


if __name__ == "__main__":
    check_basis(); check_scores(); check_metrics(); demo()
