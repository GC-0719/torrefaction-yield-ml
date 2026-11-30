# Torrefied solid yield of forest residues

Machine-learning prediction of torrefaction solid (mass) yield of forest residues from process conditions and
feedstock composition, with model comparison, hyperparameter optimisation (grid vs random vs Optuna, nested CV)
and sensitivity analysis (SHAP, Sobol, ±10 % one-at-a-time, partial dependence).

*Machine Learning Based Prediction of Torrefied Solid Yield of Forest Residues*, University of Georgia.
Gopichand Yaragarla (MS, Computer Science) and Tasfia Tahsin (PhD, Electrical and Communication Engineering).

## Key results

434 runs from 62 forest feedstock series, 15 inputs. Nested 5-fold CV, each model with its best search method
(`results/tuning_comparison.csv`, `results/paper_table_models.csv`):

| | Known feedstock (random CV) | New feedstock (series held out) |
|---|---|---|
| Best model | TabPFN, R² 0.92, RMSE 4.7 pp | Stacking, R² 0.56, RMSE 11.3 pp |
| Runner-up | Stacking 0.91, GBR 0.90 | CatBoost 0.53, ExtraTrees 0.53 |
| 90 % conformal interval (TabPFN, CatBoost) | ±7–9 pp | ±21–22 pp (random-CV intervals cover only 47–55 % of new-feedstock runs) |

- The top 4–5 models are statistically tied (Friedman p = 5×10⁻⁶; corrected t-test).
- Temperature explains 91 % of the variance in predicted yield (Sobol S1).
- The 11 literature series lift CatBoost from 0.32 to 0.40 on the same held-out original feedstocks, and the
  learning curve is still rising at 45 series (`results/data_effect.csv`, `learning_curve.csv`).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 and all packages are pinned in `pyproject.toml` / `uv.lock`.

```bash
uv sync
```

**TabPFN** (pretrained tabular foundation model) needs a one-time licence acceptance at
https://ux.priorlabs.ai (Licenses tab) and an API key exported as `TABPFN_TOKEN` in your shell profile; the
~0.9 GB weights are then cached in `~/Library/Caches/tabpfn` and it runs offline. On macOS, PyTorch's OpenMP runtime
crashes LightGBM/XGBoost/CatBoost in the same process, so the pipeline runs TabPFN in separate worker processes
(`models.fresh_pool`).

## Run

```bash
source ~/.zshrc                            # TABPFN_TOKEN, needed by the TabPFN steps
uv run python run_pipeline.py all          # clean → features → selection → impute → baseline → tune → sensitivity → stats → data_effect
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb
uv run pytest                              # metrics, cleaning invariants, every model fits (~20 s)
```

Steps can be run on their own, e.g. `uv run python run_pipeline.py clean baseline`.
`--quick` runs tuning and sensitivity with tiny budgets as a smoke test (outputs get a `_quick` suffix).

| Step | Time (10 cores) | Writes |
|---|---|---|
| `clean` | 1 s | `data/processed/forest_clean.csv`, `results/cleaning_log.txt`, `data_summary.csv`, `species_counts.csv` |
| `features` | ~19 min | `results/feature_study.csv` (incl. the teammate's 9- and 13-input sets) |
| `selection` | ~1.5 min | `results/feature_selection.csv`, `feature_selection_paths.csv` (forward selection inside nested CV) |
| `impute` | ~15 min | `results/imputation_{study,masking,formulas}.csv` (imputer comparison, masking test, correlation accuracy) |
| `baseline` | ~12 min | `results/baseline_metrics.csv`, `baseline_predictions.csv` |
| `tune` | ~70 min | `results/tuning_comparison.csv`, `tuning_nested.csv`, `tuned_params.json`, `tuned_holdout.csv`, `default_vs_tuned.csv` |
| `sensitivity` | ~10 s | `results/best_model.joblib`, `shap_*.csv`, `sobol_*.csv`, `oat_sensitivity.csv`, `pdp_*.csv` |
| `stats` | ~16 min | `results/model_comparison_{random,group}.csv`, `conformal_coverage.csv`, `learning_curve.csv` |
| `data_effect` | ~2.5 min | `results/data_effect.csv` (value of the literature additions; external validation on the new series) |

Models: RF, ExtraTrees, GBR, XGBoost, LightGBM, CatBoost, HistGB, SVR, ANN (MLP), Gaussian process, KNN, TabPFN,
Ridge, and a stacking ensemble of GBR/XGBoost/ExtraTrees/CatBoost.

The report notebook reads only `results/` and saves all figures to `results/figures/` (600 dpi PNG).

## Predict new runs

```bash
uv run python predict.py new_runs.csv -o predictions.csv
```

The CSV needs the columns in `src/torrefy/config.py:FEATURES` (temperature °C, time min, proximate analysis and
lignocellulosic composition in wt %, HHV MJ/kg). Missing composition values are imputed.

## Layout

```
data/raw/                  original dataset (unchanged) + literature_additions.csv (runs extracted from published tables)
docs/literature/           literature review, review matrix, verified references, extraction script
data/processed/            cleaned modelling table
src/torrefy/config.py      paths, seed, features, CV settings
src/torrefy/data.py        cleaning rules (every change is logged)
src/torrefy/models.py      model zoo: imputer → Yeo-Johnson → model, fit inside each fold
src/torrefy/evaluate.py    metrics, fixed 80/20 hold-out, random and feedstock-grouped CV
src/torrefy/features.py    feature-set study and nested forward selection
src/torrefy/impute.py      literature fills, fitted imputers, imputation study
src/torrefy/tuning.py      search spaces, grid / random / Optuna, nested CV
src/torrefy/sensitivity.py SHAP, Sobol, OAT, partial dependence
src/torrefy/stats.py       corrected t-test, Friedman/Nemenyi, conformal coverage, learning curve, data effect
tests/                     pytest: metrics, cleaning invariants, model smoke tests
run_pipeline.py            command-line entry point
predict.py                 predictions from the saved best model
notebooks/report.ipynb     figures and tables for the write-up
```

## Data

`data/raw/forest_biomass.csv` is the original compiled dataset (309 runs, 51 feedstock series after cleaning).
`data/raw/literature_additions.csv` adds 129 runs from 7 open-access papers (11 new series; 125 runs after cleaning),
each row with its source DOI, table and extraction notes; no values were digitised from figures. Both pass through the same
cleaning rules, and a `source` column keeps them apart. Set `USE_ADDITIONS = False` in `config.py` to reproduce the
original-data study; its results are kept in `results/original_data/`.

## Methodological notes

- **Leak-free preprocessing.** Imputation and the Yeo-Johnson transform are inside the model pipeline, so they are
  fit on training folds only.
- **Metrics.** R², Pearson R, RMSE, MAE, MAPE and mean bias error (MBE = predicted − measured; positive means
  over-prediction) for every model and scheme. `results/paper_table_models.csv` (written by the notebook) has them
  all for each model's best search method.
- **Fixed hold-out.** The 80/20 split uses `SEED = 42` and is never re-drawn.
- **Two CV schemes.** *Random CV* shuffles runs, so a feedstock's other runs are in training: it measures prediction
  at new conditions for studied feedstocks. *Feedstock held out* (GroupKFold over feedstock series) measures
  prediction for unseen feedstocks. Both are reported everywhere; the second is much lower (see `feature_study.csv`).
- **Missing values.** Boosting models and TabPFN handle missing inputs natively (best for unseen feedstocks on the
  original 309 runs, tied with the median on the merged data);
  other models use median imputation fit inside each fold. Published correlations (Parikh, Channiwala) were scored
  against measured values and found worse than the mean for these feedstocks, so only exact fills are applied.
- **Monotone constraints.** LightGBM, XGBoost, CatBoost and HistGB are constrained so predicted yield cannot rise with temperature or
  residence time. Sensitivity analysis uses the best constrained model (TabPFN and unconstrained GBR score
  higher, but their partial dependence is not guaranteed to be physical).
- **Data cleaning** (details in `results/cleaning_log.txt`): non-forest feedstocks dropped; raw-feedstock reference
  rows, >350 °C pyrolysis rows and ramp-only runs (no or 0-min hold) dropped; HHV values in GJ/kg converted; torrefied-product proximate/HHV
  values that had been entered as feedstock properties removed (duplicate rows) or replaced by the series' raw values.
