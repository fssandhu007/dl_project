"""Unit tests for the parts of the project that do not need PyTorch.
Run from the repository root:  pytest -q"""
import numpy as np

from bspline import bspline_basis, make_grid_np
from oog import coverage_scores
from evaluation import (HistogramScore, bbox_distance, hidden_layer_diagnostics, partial_spearman,
                        partial_spearman_multi, region_diagnostics, risk_coverage, spearman)
from benchmark import FUNCS, make_dataset


def test_basis_partition_of_unity_and_exact_zero_beyond_k_cells():
    G, k = 5, 3
    grid = make_grid_np([0.0], [1.0], G, k)
    h = 1.0 / G
    x = np.linspace(0, 1 - 1e-9, 400)[:, None]
    B = bspline_basis(x, grid, k)
    assert B.shape == (400, 1, G + k)
    assert np.allclose(B.sum(-1), 1.0) and B.min() > -1e-12
    partial = bspline_basis(np.array([[1.0 + 0.5 * h]]), grid, k).sum()
    assert 0 < partial < 1                                   # decays just past the edge
    far = np.array([[1.0 + k * h + 1e-6], [-k * h - 1e-6], [5.0]])
    assert np.allclose(bspline_basis(far, grid, k), 0.0)     # exactly zero beyond k cells


def test_coverage_scores_hand_example():
    lo, hi, cell = [np.zeros(4)], [np.ones(4)], [np.full(4, 0.2)]
    h = np.array([[0.5, 1.1, 1.5, -0.3]])                    # overshoot in cells: 0, 0.5, 2.5, 1.5
    r = coverage_scores([h], lo, hi, cell, k=3)
    assert np.allclose(r["soft_layer"], np.mean([0, .5 / 3, 2.5 / 3, 1.5 / 3]))
    assert np.allclose(r["hard_layer"], 0.75)
    assert np.allclose(r["raw_layer"], np.mean([0, .5, 2.5, 1.5]))
    r2 = coverage_scores([h, np.zeros((1, 2))], lo + [np.zeros(2)], hi + [np.ones(2)], cell + [np.full(2, .2)], 3)
    assert r2["origin"][0] == 1


def test_partial_spearman_multi_separates_magnitude_proxy_from_real_signal():
    rng = np.random.default_rng(1); n = 4000
    bbox = np.abs(rng.normal(size=n)); m = bbox + 0.8 * np.abs(rng.normal(size=n))
    err = np.exp(1.5 * m) + 0.05 * rng.normal(size=n)
    proxy = m + 0.2 * rng.normal(size=n)
    extra = rng.normal(size=n); err2 = err * np.exp(0.5 * extra); real = m + 0.2 * rng.normal(size=n) + extra
    assert partial_spearman(proxy, err, bbox) > 0.8                       # looks informative...
    assert abs(partial_spearman_multi(proxy, err, [bbox, m])) < 0.1       # ...but is only magnitude
    assert partial_spearman_multi(real, err2, [bbox, m]) > 0.8            # genuine extra signal survives


def test_metrics_basic_behaviour():
    rng = np.random.default_rng(0)
    c = rng.normal(size=500); s = c + 0.3 * rng.normal(size=500); e = c + 0.3 * rng.normal(size=500)
    assert spearman(s, e) > 0.6
    assert abs(partial_spearman(s, e, c)) < abs(spearman(s, e))
    assert np.isnan(spearman(np.zeros(10), np.arange(10.0)))
    _, risk, _ = risk_coverage(s, np.exp(e))
    assert risk[0] < risk[-1]


def test_benchmark_is_deterministic_and_hole_is_removed():
    a, b = make_dataset("kan_ex2d", seed=3), make_dataset("kan_ex2d", seed=3)
    assert all(np.array_equal(a[k], b[k]) for k in ["Xtr", "ytr", "Xte", "yte"])
    d = make_dataset("kan_ex2d", hole=(0.4, 0.6), seed=0)
    assert len(d["Xtr"]) == 1000 and len(d["Xval"]) == 500
    assert not ((d["Xtr"][:, 0] >= 0.4) & (d["Xtr"][:, 0] < 0.6)).any()
    assert d["hole"].sum() > 0 and (d["dist"][d["hole"]] == 0).all()
    assert make_dataset("sin", seed=0)["hole"].sum() == 0
    new, old = make_dataset("sin", seed=0), make_dataset("sin", seed=0, legacy_draw=True)   # E0 draw order
    assert np.array_equal(new["Xtr"], old["Xtr"]) and not np.array_equal(new["Xval"], old["Xval"])
    for name in FUNCS:                                       # all functions evaluate on the test box
        assert np.isfinite(make_dataset(name, seed=0)["yte"]).all()


def test_histogram_score_is_higher_outside_training_range():
    rng = np.random.default_rng(0)
    train = [rng.uniform(0, 1, (2000, 2))]
    hs = HistogramScore().fit(train)
    inside, outside = hs.score([rng.uniform(0, 1, (500, 2))]), hs.score([rng.uniform(2, 3, (500, 2))])
    assert outside.mean() > inside.mean()


def test_bbox_distance_and_diagnostics_shapes():
    Xtr = np.random.default_rng(0).uniform(0, 1, (200, 2))
    assert bbox_distance(Xtr, Xtr).max() == 0
    assert bbox_distance(Xtr, np.array([[Xtr[:, 0].max() + 1.0, 0.5]]))[0] > 0
    rng = np.random.default_rng(0)
    h1, h2 = rng.uniform(-0.5, 1.5, (1000, 2)), rng.normal(0, 1.5, (1000, 3))
    cov = coverage_scores([h1, h2], [np.zeros(2), -2 * np.ones(3)], [np.ones(2), 2 * np.ones(3)],
                          [np.full(2, .2), np.full(3, .8)], 3)
    d = hidden_layer_diagnostics(cov, rng.random(1000))
    assert 0 <= d["hidden_only_rate"] <= d["test_hidden_escape_rate"] <= 1
    scores = {k: rng.normal(size=1000) for k in ["B0_bbox", "B1_mahalanobis", "B2_knn", "B3_hist_sum",
              "OOG_input_soft", "OOG_layer_soft_sum", "OOG_data_support_sum"]}
    outside = rng.random(1000) < 0.5
    out = region_diagnostics(scores, rng.random(1000), outside, np.zeros(1000, bool))
    assert "err_med_in" in out and "hole_err_med" not in out
