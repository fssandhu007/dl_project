"""Recreates fig_h2.png (hidden-grid sweep) and fig_base_holes.png (base-term ablation and holes), used in the report from results/final_experiments/*.csv.
Run from this folder:  python make_figures.py      (needs numpy, pandas, scipy, matplotlib)"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from scipy import stats

SRC, OUT = "../results/final_experiments", "../report"
R = [0.25, 0.5, 1.0, 2.0]; F = ["exp", "sin", "kan_ex2d", "prod2d"]
lab = {"exp": "exp", "sin": "sine", "kan_ex2d": "2D comp.", "prod2d": "2D prod."}
S = pd.concat([pd.read_csv(f"{SRC}/sweep_{r}.csv").assign(hidden_range=r) for r in R])
D = pd.concat([pd.read_csv(f"{SRC}/sweep_{r}_diagnostics.csv") for r in R])

# gain of layer-wise over input-level (unsaturated) in partial Spearman; in 1-D the input-level partial is 0 by construction
idx = ["func", "hidden_range", "seed"]
a = S[S.score == "OOG_layer_raw_sum"].set_index(idx).sort_index()["partial"].fillna(0)
b = S[S.score == "OOG_input_raw"].set_index(idx).sort_index()["partial"].fillna(0)
t = stats.t.ppf(0.975, 4)
T = ((a - b).groupby(["func", "hidden_range"]).agg(mean="mean", sd="std")
       .assign(ci95=lambda x: t * x["sd"] / np.sqrt(5)).reset_index())
T.round(3).to_csv("h2_table_5seeds.csv", index=False); print(T.round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for f in F:
    x = T[T.func == f]; ax[0].errorbar(x.hidden_range, x["mean"], yerr=x.ci95, marker="o", capsize=3, label=lab[f])
    y = D[D.func == f].groupby("hidden_range").ID_hidden_escape.mean(); ax[1].plot(y.index, y.values, marker="o", label=lab[f])
ax[0].axhline(0, color="k", lw=.8); ax[0].legend(fontsize=8)
ax[0].set_ylabel("layer-wise minus input-level\npartial Spearman (95% CI)"); ax[0].set_title("Hidden layers add rank information", fontsize=10)
ax[1].set_ylabel("in-distribution hidden escape rate"); ax[1].set_title("...but narrow grids make training data escape too", fontsize=10)
for k in ax:
    k.set_xscale("log"); k.set_xticks(R); k.set_xticklabels(R); k.xaxis.set_minor_formatter(NullFormatter()); k.set_xlabel("hidden-grid half-width")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_h2.png", dpi=140); plt.close()

w = pd.read_csv(f"{SRC}/sweep_1.0_diagnostics.csv"); n = pd.read_csv(f"{SRC}/nobase_diagnostics.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); x = np.arange(4)
ax[0].bar(x - .18, [w[w.func == f].err_med_out.mean() for f in F], .36, yerr=[w[w.func == f].err_med_out.std() for f in F], capsize=3, label="with SiLU base")
ax[0].bar(x + .18, [n[n.func == f].err_med_out.mean() for f in F], .36, yerr=[n[n.func == f].err_med_out.std() for f in F], capsize=3, label="no base")
ax[0].set_xticks(x); ax[0].set_xticklabels([lab[f] for f in F]); ax[0].set_ylabel("median normalised error outside box")
ax[0].legend(fontsize=8); ax[0].set_title("Base term changes how badly KANs fail", fontsize=10)
H = pd.read_csv(f"{SRC}/holes_diagnostics.csv")
sc = ["B1_mahalanobis", "B2_knn", "B3_hist_sum", "OOG_input_soft", "OOG_layer_soft_sum", "OOG_data_support_sum"]
ax[1].bar(range(6), [H["hole_auroc_" + s].mean() for s in sc], color=["tab:gray", "tab:green", "tab:green", "tab:red", "tab:red", "tab:red"])
ax[1].axhline(.5, color="k", ls="--", lw=.8); ax[1].set_ylim(0, 1.05); ax[1].set_xticks(range(6))
ax[1].set_xticklabels(["Mahal.", "kNN", "histogram", "cov. input", "cov. layer", "cov. data"], rotation=25, fontsize=8)
ax[1].set_ylabel("AUROC: in-hole vs other in-box"); ax[1].set_title("Coverage is blind to holes; density scores see them", fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_base_holes.png", dpi=140)
print("wrote fig_h2.png and fig_base_holes.png to", OUT)
