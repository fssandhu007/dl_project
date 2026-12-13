"""Minimal PyTorch KAN (efficient-KAN style) with per-layer grid / support tracking.

Edge function:  phi_ij(z) = w_b[j,i] * silu(z) + sum_m c[j,i,m] * B_m(z)
Each INPUT node i of each layer has its own grid [grid_lo_i, grid_hi_i].

Grid policy implemented here ("fixed grid", policy P1 of the proposal):
  * layer 0 grid  = training-data range of each input feature (set_input_grid)
  * hidden grids  = fixed [-hidden_range, hidden_range]
  * grids are NEVER updated during training
After training, freeze_support() stores the training min/max of every layer
input (the "data support"), next to the grid ("grid support").
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from bspline import bspline_basis


class KANLayer(nn.Module):
    def __init__(self, n_in, n_out, G=5, k=3, grid_range=(-1.0, 1.0), base_fn=True):
        super().__init__()
        self.n_in, self.n_out, self.G, self.k, self.base_fn = n_in, n_out, G, k, base_fn
        self.register_buffer("grid", torch.zeros(n_in, G + 2 * k + 1))
        self.set_grid(torch.full((n_in,), float(grid_range[0])),
                      torch.full((n_in,), float(grid_range[1])))
        self.base_weight = nn.Parameter(torch.empty(n_out, n_in))
        self.spline_weight = nn.Parameter(torch.empty(n_out, n_in, G + k))
        self.register_buffer("data_lo", torch.full((n_in,), float("nan")))
        self.register_buffer("data_hi", torch.full((n_in,), float("nan")))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=0.1)

    @torch.no_grad()
    def set_grid(self, lo, hi):
        h = (hi - lo) / self.G
        idx = torch.arange(-self.k, self.G + self.k + 1, dtype=lo.dtype, device=lo.device)
        self.grid.copy_(lo[:, None] + h[:, None] * idx[None, :])

    @property
    def grid_lo(self):
        return self.grid[:, self.k]

    @property
    def grid_hi(self):
        return self.grid[:, -self.k - 1]

    @property
    def cell(self):
        return (self.grid_hi - self.grid_lo) / self.G

    def forward(self, x):
        B = bspline_basis(x, self.grid, self.k)                      # (N, n_in, G+k)
        out = B.reshape(x.shape[0], -1) @ self.spline_weight.reshape(self.n_out, -1).T
        if self.base_fn:
            out = out + F.silu(x) @ self.base_weight.T
        return out

    def edge_values(self, x):
        """phi_ij(x_i) for every edge: (N, n_out, n_in)."""
        B = bspline_basis(x, self.grid, self.k)
        phi = torch.einsum("nim,jim->nji", B, self.spline_weight)
        if self.base_fn:
            phi = phi + F.silu(x)[:, None, :] * self.base_weight[None, :, :]
        return phi


class KAN(nn.Module):
    def __init__(self, widths, G=5, k=3, input_range=(0.0, 1.0), hidden_range=2.0, base_fn=True):
        super().__init__()
        self.widths, self.G, self.k = list(widths), G, k
        self.layers = nn.ModuleList()
        for l, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            rng = input_range if l == 0 else (-hidden_range, hidden_range)
            self.layers.append(KANLayer(a, b, G, k, rng, base_fn))

    def forward(self, x, return_inputs=False):
        inputs = []
        for layer in self.layers:
            inputs.append(x)             # activation entering this layer
            x = layer(x)
        return (x, inputs) if return_inputs else x

    @torch.no_grad()
    def set_input_grid(self, X, pad=0.0):
        lo, hi = X.min(0).values, X.max(0).values
        w = (hi - lo).clamp_min(1e-3)
        self.layers[0].set_grid(lo - pad * w, hi + pad * w)

    @torch.no_grad()
    def freeze_support(self, X):
        _, inputs = self(X, return_inputs=True)
        for layer, h in zip(self.layers, inputs):
            layer.data_lo.copy_(h.min(0).values)
            layer.data_hi.copy_(h.max(0).values)

    @torch.no_grad()
    def support(self):
        f = lambda t: [getattr(l, t).detach().cpu().numpy().astype("float64") for l in self.layers]
        return {"grid_lo": f("grid_lo"), "grid_hi": f("grid_hi"), "cell": f("cell"),
                "data_lo": f("data_lo"), "data_hi": f("data_hi")}

    @torch.no_grad()
    def importance(self, X):
        """Node importance I_{l,i} = sum_j E|phi_ij(h_i)|, normalised per layer."""
        _, inputs = self(X, return_inputs=True)
        out = []
        for layer, h in zip(self.layers, inputs):
            imp = layer.edge_values(h).abs().mean(0).sum(0)           # (n_in,)
            out.append((imp / imp.sum().clamp_min(1e-12)).cpu().numpy().astype("float64"))
        return out


def fit(model, X, y, epochs=1500, lr=1e-2, weight_decay=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.mse_loss(model(X).squeeze(-1), y)
        loss.backward()
        opt.step()
    return float(loss.detach())
