# Torrefied solid yield of forest residues

Machine-learning prediction of torrefaction solid (mass) yield of forest residues from process conditions and
feedstock composition, with model comparison, hyperparameter optimisation (grid vs random vs Optuna, nested CV)
and sensitivity analysis (SHAP, Sobol, ±10 % one-at-a-time, partial dependence).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 and all packages are pinned in `pyproject.toml` / `uv.lock`.

```bash
uv sync
```

## Run

```bash
uv run python run_pipeline.py all          # clean → features → baseline → tune → sensitivity
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb
```

Steps can be run on their own, e.g. `uv run python run_pipeline.py clean baseline`.
`--quick` runs tuning and sensitivity with tiny budgets as a smoke test (outputs get a `_quick` suffix).

| Step | Time (10 cores) | Writes |
|---|---|---|
| `clean` | 1 s | `data/processed/forest_clean.csv`, `results/cleaning_log.txt`, `data_summary.csv`, `species_counts.csv` |
| `features` | ~8 min | `results/feature_study.csv` |
| `baseline` | ~1.5 min | `results/baseline_metrics.csv`, `baseline_predictions.csv` |
| `tune` | ~18 min | `results/tuning_comparison.csv`, `tuning_nested.csv`, `tuned_params.json`, `tuned_holdout.csv`, `default_vs_tuned.csv` |
| `sensitivity` | ~10 s | `results/best_model.joblib`, `shap_*.csv`, `sobol_*.csv`, `oat_sensitivity.csv`, `pdp_*.csv` |

The report notebook reads only `results/` and saves all figures to `results/figures/` (600 dpi PNG).

## Predict new runs

```bash
uv run python predict.py new_runs.csv -o predictions.csv
```

The CSV needs the columns in `src/torrefy/config.py:FEATURES` (temperature °C, time min, proximate analysis and
lignocellulosic composition in wt %, HHV MJ/kg). Missing composition values are imputed.

## Layout

```
data/raw/                  original literature dataset (unchanged)
data/processed/            cleaned modelling table
src/torrefy/config.py      paths, seed, features, CV settings
src/torrefy/data.py        cleaning rules (every change is logged)
src/torrefy/models.py      model zoo: imputer → Yeo-Johnson → model, fit inside each fold
src/torrefy/evaluate.py    metrics, fixed 80/20 hold-out, random and feedstock-grouped CV
src/torrefy/features.py    feature-set / monotone-constraint study
src/torrefy/tuning.py      search spaces, grid / random / Optuna, nested CV
src/torrefy/sensitivity.py SHAP, Sobol, OAT, partial dependence
run_pipeline.py            command-line entry point
predict.py                 predictions from the saved best model
notebooks/report.ipynb     figures and tables for the write-up
```

## Methodological notes

- **Leak-free preprocessing.** Imputation and the Yeo-Johnson transform are inside the model pipeline, so they are
  fit on training folds only.
- **Fixed hold-out.** The 80/20 split uses `SEED = 42` and is never re-drawn.
- **Two CV schemes.** *Random CV* shuffles runs, so a feedstock's other runs are in training: it measures prediction
  at new conditions for studied feedstocks. *Feedstock held out* (GroupKFold over feedstock series) measures
  prediction for unseen feedstocks. Both are reported everywhere; the second is much lower (see `feature_study.csv`).
- **Monotone constraints.** LightGBM and XGBoost are constrained so predicted yield cannot rise with temperature or
  residence time. Sensitivity analysis uses the best constrained model (unconstrained GBR scored slightly higher but
  its partial dependence let yield rise with time).
- **Data cleaning** (details in `results/cleaning_log.txt`): non-forest feedstocks dropped; raw-feedstock reference
  rows, >350 °C pyrolysis rows and ramp-only runs dropped; HHV values in GJ/kg converted; torrefied-product proximate/HHV
  values that had been entered as feedstock properties removed (duplicate rows) or replaced by the series' raw values.
