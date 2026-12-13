"""One command to regenerate the raw results behind every table and figure.

    python scripts/reproduce.py --experiment all              # full settings (hours on a laptop CPU)
    python scripts/reproduce.py --experiment magnitude --quick # 1 seed, 100 epochs, to check the pipeline
    python scripts/reproduce.py --experiment final --dry-run   # only print the commands

Experiments (they match the notebooks and the report):
    e0         initial experiment, hidden half-width 2, 6 functions, 3 seeds, plus the no-hidden-layer control
    final      hidden-grid sweep (A), base-term ablation (B), hole experiment (C), California housing (D); 5 seeds
    magnitude  output-magnitude control (M), 4 functions, hidden half-widths 0.5 and 1, 10 seeds

Outputs go to results/reproduced/<experiment>/ so the shipped results in results/ are never overwritten.
Seeds are 0..N-1. Run times are for a CPU; each training run takes roughly 5-15 s for these small networks.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNNER = os.path.join(ROOT, "src", "run_experiment.py")
FOUR = ["exp", "sin", "kan_ex2d", "prod2d"]


def plan(name, quick):
    seeds = lambda n: "1" if quick else str(n)
    ep = "100" if quick else "1500"
    common = lambda n: ["--seeds", seeds(n), "--epochs", ep]
    jobs = []
    if name == "e0":
        jobs.append(("results.csv", ["--hidden_range", "2.0", "--legacy_data"] + common(3)))
        jobs.append(("results_shallow.csv", ["--funcs", "sin", "cubic", "exp", "linear_tail", "--shallow", "--legacy_data"] + common(3)))
    elif name == "final":
        for R in ["0.25", "0.5", "1.0", "2.0"]:
            jobs.append((f"sweep_{R}.csv", ["--funcs", *FOUR, "--hidden_range", R] + common(5)))
        jobs.append(("nobase.csv", ["--funcs", *FOUR, "--hidden_range", "1.0", "--no_base"] + common(5)))
        jobs.append(("holes.csv", ["--funcs", "sin", "kan_ex2d", "prod2d", "--hidden_range", "1.0", "--hole"] + common(5)))
        jobs.append(("california.csv", ["--funcs", "california", "--hidden_range", "1.0"] + common(5)))
    elif name == "magnitude":
        for R in ["0.5", "1.0"]:
            jobs.append((f"mag_{R}.csv", ["--funcs", *FOUR, "--hidden_range", R] + common(10)))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", choices=["e0", "final", "magnitude", "all"], required=True)
    p.add_argument("--quick", action="store_true", help="1 seed and 100 epochs (pipeline check only)")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = p.parse_args()
    names = ["e0", "final", "magnitude"] if a.experiment == "all" else [a.experiment]
    for name in names:
        outdir = os.path.join(ROOT, "results", "reproduced", name)
        os.makedirs(outdir, exist_ok=True)
        for fname, args in plan(name, a.quick):
            cmd = [sys.executable, RUNNER] + args + ["--out", os.path.join(outdir, fname)]
            shown = ["python"] + [os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd[1:]]
            print("$", " ".join(shown), flush=True)
            if not a.dry_run:
                subprocess.run(cmd, check=True)
    print("\nDone. Results in results/reproduced/. Compare with the shipped results in results/ using analysis/*.py")


if __name__ == "__main__":
    main()
