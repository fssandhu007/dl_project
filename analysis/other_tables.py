"""Reproduces the remaining result tables of the report from the shipped (or reproduced) CSV files:
hidden-escape statistics, base-term ablation, hole experiment, California housing.
Run from this folder:  python other_tables.py [results_dir]     (default ../results/final_experiments)"""
import sys
import numpy as np
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "../results/final_experiments"
pd.set_option("display.width", 200)
R = [0.25, 0.5, 1.0, 2.0]; F = ["exp", "sin", "kan_ex2d", "prod2d"]

D = pd.concat([pd.read_csv(f"{src}/sweep_{r}_diagnostics.csv") for r in R])
D["ratio"] = D.err_med_hidden_only / D.err_med_inbox_clean
print("== Hidden-escape statistics (mean over functions and seeds)")
print(D.groupby("hidden_range")[["ID_hidden_escape", "test_hidden_escape_rate", "hidden_only_rate", "ratio"]].mean().round(3).to_string())

w = pd.read_csv(f"{src}/sweep_1.0_diagnostics.csv"); n = pd.read_csv(f"{src}/nobase_diagnostics.csv")
print("\n== Base-term ablation at R=1 (mean over seeds): median error outside box / test samples escaping a hidden layer")
t = pd.concat([w.groupby("func")[["err_med_out", "test_hidden_escape_rate"]].mean().add_suffix("_with_base"),
               n.groupby("func")[["err_med_out", "test_hidden_escape_rate"]].mean().add_suffix("_no_base")], axis=1)
print(t.loc[F].round(3).to_string())

H = pd.read_csv(f"{src}/holes_diagnostics.csv")
hc = [c for c in H.columns if c.startswith("hole_auroc_")]
print("\n== Holes: median error in-hole vs other in-box")
print(H.groupby("func")[["hole_err_med", "inbox_nohole_err_med"]].mean().round(4).to_string())
print("\n== Holes: AUROC for separating in-hole from other in-box points (0.5 = blind)")
print(H.groupby("func")[hc].mean().round(3).T.to_string())

Rr = pd.read_csv(f"{src}/california.csv"); Dd = pd.read_csv(f"{src}/california_diagnostics.csv")
print("\n== California housing (mean over seeds)")
print(Rr.groupby("score")[["spearman", "auroc", "aurc"]].mean().round(3).to_string())
print("test failure rate per seed:", Dd.test_fail_rate.round(3).tolist())
print("incremental AUROC, baselines vs baselines + layer-wise coverage:", round(Dd.inc_auroc_base.mean(), 3), "->", round(Dd.inc_auroc_with_oog.mean(), 3))
