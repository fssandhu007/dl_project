"""Synthetic extrapolation benchmark with known ground truth.

Train/val inputs ~ U[0,1]^d. Test inputs ~ U[-D, 1+D]^d, so test points lie at
every L-infinity distance (in training-width units) from the training box.
`dist` is that distance (0 = inside the box).
"""
import numpy as np

FUNCS = {
    # name: (function, input dim, tail behaviour)
    "linear_tail": (lambda X: 2 * X[:, 0] + 0.15 * np.sin(2 * np.pi * X[:, 0]), 1, "near-linear (benign?)"),
    "cubic":       (lambda X: (2 * X[:, 0] - 1) ** 3,                           1, "polynomial"),
    "sin":         (lambda X: np.sin(2 * np.pi * X[:, 0]),                      1, "periodic"),
    "exp":         (lambda X: np.exp(2 * X[:, 0]),                              1, "exponential"),
    "kan_ex2d":    (lambda X: np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2),   2, "composition (needs depth)"),
    "prod2d":      (lambda X: X[:, 0] * X[:, 1],                                2, "multiplicative (needs depth)"),
}


def _draw(rng, n, d, hole):
    """n points ~ U[0,1]^d, optionally excluding a slab hole=(lo,hi) in feature 0."""
    X = rng.uniform(0, 1, (4 * n, d))
    if hole is not None:
        X = X[~((X[:, 0] >= hole[0]) & (X[:, 0] < hole[1]))]
    return X[:n]


def make_dataset(name, n_train=1000, n_val=500, n_test=4000, D=1.0, noise=0.0, seed=0, hole=None, legacy_draw=False):
    if name == "california":
        return make_california(seed)
    f, d, _ = FUNCS[name]
    rng = np.random.default_rng(seed)
    if legacy_draw and hole is None:
        # draw order of the first (E0) experiments, kept so that those results can be reproduced exactly
        Xtr, Xval = rng.uniform(0, 1, (n_train, d)), rng.uniform(0, 1, (n_val, d))
    else:
        Xtr, Xval = _draw(rng, n_train, d, hole), _draw(rng, n_val, d, hole)
    Xte = rng.uniform(-D, 1 + D, (n_test, d))
    ytr = f(Xtr) + noise * rng.standard_normal(n_train)
    yval, yte = f(Xval), f(Xte)
    dist = np.maximum(0.0, np.maximum(-Xte, Xte - 1)).max(1)
    hole_mask = np.zeros(len(Xte), bool)
    if hole is not None:                      # test points INSIDE the training box but inside the removed slab
        hole_mask = (Xte[:, 0] >= hole[0]) & (Xte[:, 0] < hole[1]) & (dist == 0)
    return {"Xtr": Xtr, "ytr": ytr, "Xval": Xval, "yval": yval, "Xte": Xte, "yte": yte,
            "dist": dist, "sigma": float(np.std(yval)), "d": d, "hole": hole_mask}


def make_california(seed=0):
    """Natural covariate shift: train on the southern 60% of California block groups
    (by latitude), test on the northern 40%. Latitude/longitude are NOT used as features.
    Skewed columns are log1p-transformed, then everything is standardised on the training set.
    Needs internet on first call (scikit-learn downloads the data)."""
    from sklearn.datasets import fetch_california_housing
    ds = fetch_california_housing()
    X, y, lat = ds.data[:, :6].copy(), ds.target, ds.data[:, 6]
    X[:, 2:6] = np.log1p(X[:, 2:6])
    south = lat < np.quantile(lat, 0.6)
    rng = np.random.default_rng(seed)
    idx = np.where(south)[0]
    rng.shuffle(idx)
    n_val = int(0.15 * len(idx))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    te_idx = rng.choice(np.where(~south)[0], 5000, replace=False)
    mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0)
    Z = (X - mu) / sd
    lo, hi = Z[tr_idx].min(0), Z[tr_idx].max(0)
    dist = (np.maximum(0.0, np.maximum(lo - Z[te_idx], Z[te_idx] - hi)) / (hi - lo)).max(1)
    return {"Xtr": Z[tr_idx], "ytr": y[tr_idx], "Xval": Z[val_idx], "yval": y[val_idx],
            "Xte": Z[te_idx], "yte": y[te_idx], "dist": dist, "sigma": float(np.std(y[val_idx])),
            "d": 6, "hole": np.zeros(len(te_idx), bool)}
