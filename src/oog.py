"""Layer-wise out-of-grid (OOG) coverage scores. Pure numpy.

For layer l, input node i, sample x:
    overshoot  o = max(0, lo - h, h - hi) / cell_width
    soft       rho = min(1, o / k)       (spline fully lost k cells past the edge)
    hard       1[o > 0]
Layer score S_l = sum_i w_i * rho_i  (uniform or importance weights).
"""
import numpy as np


def overshoot(h, lo, hi, cell):
    return np.maximum(0.0, np.maximum(lo[None, :] - h, h - hi[None, :])) / cell[None, :]


def coverage_scores(layer_inputs, lo, hi, cell, k, weights=None):
    soft_cols, hard_cols, raw_cols = [], [], []
    for l, h in enumerate(layer_inputs):
        o = overshoot(h, lo[l], hi[l], cell[l])
        w = np.full(h.shape[1], 1.0 / h.shape[1]) if weights is None else np.asarray(weights[l], float)
        w = w / max(w.sum(), 1e-12)
        soft_cols.append((np.minimum(1.0, o / k) * w[None, :]).sum(1))
        hard_cols.append(((o > 0) * w[None, :]).sum(1))
        raw_cols.append((o * w[None, :]).sum(1))          # unsaturated overshoot (in cells)
    soft, hard, raw = np.stack(soft_cols, 1), np.stack(hard_cols, 1), np.stack(raw_cols, 1)   # (N, L)
    viol = hard > 0
    origin = np.where(viol.any(1), viol.argmax(1) + 1, 0)               # 0 = no escape
    return {"soft_layer": soft, "hard_layer": hard,
            "soft_max": soft.max(1), "soft_sum": soft.sum(1),
            "hard_max": hard.max(1), "hard_sum": hard.sum(1), "origin": origin,
            "raw_layer": raw, "raw_sum": raw.sum(1)}
