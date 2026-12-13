"""Export the exact datasets / splits used in the experiments as .npz files (no PyTorch needed).

    python scripts/export_data.py                 # synthetic benchmark: 6 functions x seeds 0-9, hole variants x seeds 0-4
    python scripts/export_data.py --california    # also export the California housing split (needs internet once)

Each .npz holds: Xtr, ytr, Xval, yval, Xte, yte, dist (L-infinity distance of each test point from the training box,
0 = inside), sigma (std of validation targets, used to normalise errors), hole (bool mask of test points inside a removed slab).
The synthetic data are generated deterministically from the seed, so these files are a convenience: regenerating them
with benchmark.make_dataset(name, seed=s) gives identical arrays.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from benchmark import FUNCS, make_dataset  # noqa: E402


def save(path, d):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in d.items() if k != "d"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--california", action="store_true")
    a = p.parse_args()
    out = os.path.join(ROOT, "data", "synthetic")
    os.makedirs(out, exist_ok=True)
    n = 0
    for name in FUNCS:
        for seed in range(10):
            save(os.path.join(out, f"{name}_seed{seed}.npz"), make_dataset(name, seed=seed)); n += 1
    for name in ["sin", "kan_ex2d", "prod2d"]:
        for seed in range(5):
            save(os.path.join(out, f"{name}_hole_seed{seed}.npz"), make_dataset(name, seed=seed, hole=(0.4, 0.6))); n += 1
    out0 = os.path.join(ROOT, "data", "synthetic_e0")
    os.makedirs(out0, exist_ok=True)
    for name in FUNCS:                                   # the initial E0 experiments used an earlier draw order
        for seed in range(3):
            save(os.path.join(out0, f"{name}_seed{seed}.npz"), make_dataset(name, seed=seed, legacy_draw=True)); n += 1
    print(f"wrote {n} synthetic datasets to data/synthetic/ and data/synthetic_e0/")
    if a.california:
        os.makedirs(os.path.join(ROOT, "data", "california"), exist_ok=True)
        from benchmark import make_california
        for seed in range(5):
            save(os.path.join(ROOT, "data", "california", f"california_seed{seed}.npz"), make_california(seed))
        print("wrote 5 California housing splits to data/california/")


if __name__ == "__main__":
    main()
