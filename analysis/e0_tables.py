"""Reproduces the E0 table of the report (initial experiment): Spearman correlation of each score with error, mean over seeds.
Run from this folder:  python e0_tables.py [path/to/results.csv]"""
import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "../results/e0_initial/results.csv"
df = pd.read_csv(path)
rows = ["B0_bbox", "B1_mahalanobis", "B2_knn", "B3_hist_sum", "OOG_input_soft", "OOG_layer_soft_sum", "OOG_data_support_sum"]
cols = ["linear_tail", "cubic", "sin", "exp", "kan_ex2d", "prod2d"]
t = df.pivot_table(index="score", columns="func", values="spearman", aggfunc="mean").reindex(index=rows, columns=cols)
print("Spearman(score, error), all test points, mean over", df.seed.nunique(), "seeds"); print(t.round(3).to_string())
