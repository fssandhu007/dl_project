# Where the Splines Run Out

**Layer-wise grid-support coverage as a predictor of extrapolation error in Kolmogorov-Arnold Networks (KANs).**

> Replace `YOUR_USERNAME` in the links below after you push this repository to GitHub.
> [![Tests](https://github.com/YOUR_USERNAME/kan-grid-coverage/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR_USERNAME/kan-grid-coverage/actions)

A KAN edge is `phi(z) = w_b*silu(z) + w_s*sum_m c_m B_m(z)` with B-splines on a finite grid. Outside the grid the spline term is exactly zero and only the base term remains. This project asks: **can the fraction and severity of a sample's activations that fall outside the grids a KAN was trained on predict that KAN's error on that sample?** The full write-up is in [`report/kan_oog_final_report.pdf`](report/kan_oog_final_report.pdf).

## Main findings (details and caveats in the report; tables and figures in [`FINDINGS.md`](FINDINGS.md))
* Leaving the grid is a **cliff**: error rises from about 1e-3 to 0.2-1 (in units of the target's standard deviation) right outside the training range. The spline basis is verified to be exactly zero beyond `k` cells past the grid edge.
* **Input-level coverage is redundant** with bounding-box / k-NN / Mahalanobis distance.
* **Hidden-layer coverage adds information only in specific conditions:** robustly for the exponential function (survives a control for output magnitude, 10 seeds), not for the other three functions tested. Hidden escapes exist only because the SiLU base term carries out-of-grid activations forward.
* Coverage is **blind to holes** inside the training data (AUROC about 0.5); k-NN and histogram scores detect them (AUROC >= 0.987).
* On **California housing** (a joint covariate shift) coverage does not predict error.

## Repository layout
```
src/           bspline.py (array-agnostic B-spline basis), kan.py (PyTorch KAN with grid/support tracking),
               oog.py (coverage scores), evaluation.py (baselines + metrics), benchmark.py (data),
               run_experiment.py (train + evaluate CLI), sanity_checks.py (checks + 1-D demo)
scripts/       reproduce.py (one command per experiment), export_data.py (dump the exact data splits)
analysis/      scripts that rebuild every table and figure of the report from results/*.csv
               (build_findings.py writes FINDINGS.md, results/tables/*.csv and results/figures/)
notebooks/     three self-contained Colab notebooks (see notebooks/README.md)
results/       raw CSV files behind the report (shipped; reproduced runs go to results/reproduced/),
               plus results/tables/ (CSV tables) and results/figures/ (PNG figures)
data/          exported synthetic data and the data/split documentation (data/README.md)
tests/         unit tests for everything that does not need PyTorch
report/        final report (LaTeX + PDF);  presentation/  slides;  proposal/  project proposal
```

## Setup
Requires Python >= 3.9. A GPU is **not** needed (the networks have roughly 100 to 150 parameters).
```bash
git clone https://github.com/YOUR_USERNAME/kan-grid-coverage.git
cd kan-grid-coverage
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # CPU-only PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu
```
Zero-setup alternative: open a notebook from `notebooks/` in Google Colab (it installs what it needs).

## Check the installation (about 1 minute)
```bash
pip install -r requirements-dev.txt && pytest -q          # 7 unit tests, no PyTorch needed
python src/sanity_checks.py                                # numerical checks + 1-D demo figure (no PyTorch needed)
python scripts/reproduce.py --experiment magnitude --quick # 1 seed, 100 epochs: tests the full training pipeline
```

## Train and evaluate one model
```bash
python src/run_experiment.py --funcs exp --seeds 3 --hidden_range 1.0 --out my_run.csv
```
This trains 2-layer KANs `[d,5,1]` (G=5 cells, spline order 3, fixed grids; first layer = training range, hidden layers = `[-R, R]` with `R = --hidden_range`), then scores every test point with the coverage scores and the baselines and writes one CSV row per (function, seed, score) plus `*_diagnostics.csv`. Useful flags: `--no_base` (remove the SiLU term), `--hole` (remove a training slab), `--shallow` (no hidden layer), `--funcs california` (real data; needs internet once). `python src/run_experiment.py -h` lists all options.

## Reproduce the key results
| result (report section, *Results*) | command | raw output | rebuild tables / figures |
|---|---|---|---|
| "The mechanism is a cliff" and "Input-level coverage is redundant with distance (E0)" | `python scripts/reproduce.py --experiment e0` | `results/reproduced/e0/` | `python analysis/e0_tables.py <csv>` |
| "Do hidden layers matter? Hidden-grid sweep (A)" | `python scripts/reproduce.py --experiment final` | `results/reproduced/final/sweep_*.csv` | `cd analysis && python make_figures.py && python other_tables.py` |
| "Output-magnitude control (M)" | `python scripts/reproduce.py --experiment magnitude` | `results/reproduced/magnitude/` | `cd analysis && python magnitude_table.py` |
| "Base-function ablation (B)", "Holes inside the grid (C)", "Real data: California housing (D)" | `python scripts/reproduce.py --experiment final` | `nobase.csv`, `holes.csv`, `california.csv` | `cd analysis && python other_tables.py` (numbers) and `make_figures.py` (figure) |

* The shipped CSVs in `results/` let you rebuild all tables and figures **without retraining**: `cd analysis && python build_findings.py` (writes `FINDINGS.md`, `results/tables/`, `results/figures/`), or individually `python e0_tables.py`, `make_figures.py`, `other_tables.py`, `magnitude_table.py`.
* Approximate full-run times on a laptop CPU: `e0` 5 min, `final` 30 min, `magnitude` 15 min. Use `--quick` for a fast pipeline check and `--dry-run` to print the commands.
* The initial experiment (E0) used an earlier random draw order for the data; `reproduce.py` handles this with `--legacy_data` (see `data/README.md`).
* Seeds are `0..N-1` (N = 3, 5 or 10 per experiment) and seed both NumPy and PyTorch, so reruns on the same machine should match; small numeric differences across hardware/library versions are possible.

## Data
All data are public or generated by the code, nothing is proprietary. See [`data/README.md`](data/README.md) for the exact definitions of the synthetic benchmark, the hole variant and the California-housing split. The exact synthetic arrays are in `data/synthetic/*.npz` (regenerate with `python scripts/export_data.py`; add `--california` to export the real-data split).

## Limitations (see the report for the full list)
One KAN implementation (own, pykan-style knots) with fixed grids; small synthetic benchmark; no pykan / AdaptKAN grid-update policies, no AI Feynman equations, no MLP or ensemble baseline; AdaptKAN's histogram score is re-implemented in simplified form, not taken from the authors' code.

## Authors
Farooq Shafi (457166), Moazam Saif (464994), Hassan Abbas (464995), BESE-14A.
Semester project, Fall 2026. Supervisor: Dr. Daud Abdullah.

## Citation and license
Code released under the MIT license (`LICENSE`). If you use it, please cite the report in `report/`.
