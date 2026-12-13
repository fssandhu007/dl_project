"""Array-agnostic B-spline basis (Cox-de Boor).

Uses only indexing and arithmetic, so the SAME function works on numpy arrays
(for testing without torch) and on torch tensors (inside the KAN).

Knot convention (same as pykan / efficient-KAN): a grid with G cells on [lo, hi]
is extended by k extra cells on each side -> G + 2k + 1 knots per input node.
Consequence: every basis function is exactly zero beyond hi + k*cell
(and below lo - k*cell). Between hi and hi + k*cell the bases decay but no
longer sum to 1. check_numpy.py verifies this numerically.
"""
import numpy as np


def bspline_basis(x, grid, k):
    """x: (N, n_in); grid: (n_in, G+2k+1) -> bases (N, n_in, G+k)."""
    x = x[..., None]
    bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])) * 1.0
    for j in range(1, k + 1):
        left = (x - grid[:, : -(j + 1)]) / (grid[:, j:-1] - grid[:, : -(j + 1)]) * bases[..., :-1]
        right = (grid[:, j + 1:] - x) / (grid[:, j + 1:] - grid[:, 1:-j]) * bases[..., 1:]
        bases = left + right
    return bases


def make_grid_np(lo, hi, G, k):
    """lo, hi: (n_in,) numpy arrays -> extended knots (n_in, G+2k+1)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    h = (hi - lo) / G
    idx = np.arange(-k, G + k + 1)
    return lo[:, None] + h[:, None] * idx[None, :]
