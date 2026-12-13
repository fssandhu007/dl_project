"""Reproduces the output-magnitude-control table of the report (ten seeds) from results/magnitude_control/*.csv.
Run from this folder:  python magnitude_table.py"""
import numpy as np, pandas as pd
from scipy import stats
SRC, RANGES, SEEDS = "../results/magnitude_control", [0.5, 1.0], 10
S = pd.concat([pd.read_csv(f"{SRC}/mag_{R}.csv").assign(hidden_range=R) for R in RANGES])
tq = stats.t.ppf(0.975, SEEDS - 1)

def gain(a_name, b_name, metric):
    idx = ["func", "hidden_range", "seed"]
    a = S[S.score == a_name].set_index(idx).sort_index()[metric].fillna(0)
    b = S[S.score == b_name].set_index(idx).sort_index()[metric].fillna(0)
    o = (a - b).groupby(["func", "hidden_range"]).agg(mean="mean", sd="std")
    o["ci95"] = tq * o["sd"] / np.sqrt(SEEDS)
    o["verdict"] = np.where(o["mean"] - o["ci95"] > 0, "SURVIVES", np.where(o["mean"] > 0, "positive, inconclusive", "gone"))
    return o[["mean", "ci95", "verdict"]].round(3)

out = []
for metric, desc in [("partial", "box only"), ("partial_mag", "box + magnitude, all points"), ("partial_out_mag", "box + magnitude, out-of-box only")]:
    g = gain("OOG_layer_raw_sum", "OOG_input_raw", metric); print("\n==", desc); print(g.to_string()); out.append(g.assign(control=desc))
pd.concat(out).to_csv("magnitude_table.csv")
print("\n== soft variant, box + magnitude (all points)"); print(gain("OOG_layer_soft_sum", "OOG_input_soft", "partial_mag").to_string())
print("\n== magnitude baselines alone, Spearman with error (out-of-box)")
print(S[S.score.isin(["B4_pred_dev", "B5_out_overshoot"])].pivot_table(index=["func", "hidden_range"], columns="score", values="spearman_out", aggfunc="mean").round(3).to_string())
