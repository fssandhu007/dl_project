# Notebooks

Three **self-contained** Google Colab notebooks (CPU is enough). Each writes the project code into the Colab session, runs one stage of the experiments, prints the analysis tables and offers a zip of the CSV files.

| notebook | reproduces | approx. time (CPU) |
|---|---|---|
| `1_initial_experiment_E0.ipynb` | initial experiment, shallow control, cliff figure | 5 min |
| `2_final_experiments_A_B_C_D.ipynb` | hidden-grid sweep, base-term ablation, holes, California housing | 30 min |
| `3_magnitude_control_M.ipynb` | output-magnitude control (10 seeds) | 15 min |

Notes
* The notebooks embed a snapshot of the code from `src/` (so they run with zero setup). **`src/` is the source of truth**; if you change the code, regenerate or edit the notebooks.
* Notebook 1 embeds the earlier code version that produced the initial results, so its CSV files lack the columns added later (`spearman_out`, `partial_mag`, ...). The values in the shared columns are unchanged.
* Equivalent command-line route: `python scripts/reproduce.py --experiment e0|final|magnitude`.
