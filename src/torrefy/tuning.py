"""Hyperparameter optimisation: grid vs random vs Optuna (TPE) at equal budget, with nested CV.

Each search space is written once; the grid uses the listed grid values, random search and
Optuna sample the same parameters over the full range. Budget per search = grid size.
Inner loop: 5-fold random CV on the outer-training data (objective: mean R2).
Outer loops: 5-fold random CV, and 5-fold GroupKFold (whole feedstock series held out).
"""
import json
import time

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, ParameterGrid, cross_val_score
from sklearn.utils import check_random_state

from . import config as C
from . import data, evaluate, models

optuna.logging.set_verbosity(optuna.logging.WARNING)

# param: (kind, low|choices, high, log, grid values)
SPACES = {
    "RF": {
        "n_estimators": ("int", 100, 1000, False, [300, 800]),
        "max_depth": ("cat", [None, 4, 6, 8, 12, 16], None, False, [None, 8]),
        "min_samples_split": ("int", 2, 12, False, [2, 6]),
        "min_samples_leaf": ("int", 1, 8, False, [1, 3]),
        "max_features": ("float", 0.3, 1.0, False, [0.5, 1.0]),
    },
    "ExtraTrees": {
        "n_estimators": ("int", 100, 1000, False, [300, 800]),
        "max_depth": ("cat", [None, 4, 6, 8, 12, 16], None, False, [None, 8]),
        "min_samples_split": ("int", 2, 12, False, [2, 6]),
        "min_samples_leaf": ("int", 1, 8, False, [1, 3]),
        "max_features": ("float", 0.3, 1.0, False, [0.5, 1.0]),
    },
    "GBR": {
        "n_estimators": ("int", 100, 1500, False, [300, 1000]),
        "learning_rate": ("float", 0.01, 0.2, True, [0.03, 0.1]),
        "max_depth": ("int", 2, 6, False, [2, 4]),
        "subsample": ("float", 0.5, 1.0, False, [0.7, 1.0]),
        "min_samples_leaf": ("int", 1, 10, False, [1, 5]),
    },
    "XGBoost": {
        "n_estimators": ("int", 100, 1500, False, [300, 1000]),
        "learning_rate": ("float", 0.01, 0.2, True, [0.03, 0.1]),
        "max_depth": ("int", 2, 8, False, [3, 6]),
        "subsample": ("float", 0.5, 1.0, False, [0.7, 1.0]),
        "reg_lambda": ("float", 0.01, 30.0, True, [0.1, 10.0]),
    },
    "LightGBM": {
        "n_estimators": ("int", 100, 1500, False, [300, 1000]),
        "learning_rate": ("float", 0.01, 0.2, True, [0.03, 0.1]),
        "num_leaves": ("int", 4, 64, False, [7, 31]),
        "min_child_samples": ("int", 2, 40, False, [5, 20]),
        "colsample_bytree": ("float", 0.5, 1.0, False, [0.7, 1.0]),
    },
    "SVR": {
        "C": ("float", 0.1, 1000.0, True, [1.0, 10.0, 100.0, 1000.0]),
        "gamma": ("float", 0.001, 1.0, True, [0.01, 0.1, 1.0]),
        "epsilon": ("float", 0.01, 0.5, True, [0.05, 0.2]),  # in standardised-target units
    },
    "ANN": {
        "hidden_layer_sizes": ("cat", ["32", "64", "64-32", "128-64"], None, False, ["32", "64", "64-32", "128-64"]),
        "alpha": ("float", 1e-5, 1.0, True, [1e-4, 1e-2]),
        "learning_rate_init": ("float", 1e-4, 1e-2, True, [1e-3, 1e-2]),
        "activation": ("cat", ["relu", "tanh"], None, False, ["relu", "tanh"]),
    },
    "CatBoost": {
        "iterations": ("int", 200, 1500, False, [300, 1000]),
        "learning_rate": ("float", 0.01, 0.2, True, [0.03, 0.1]),
        "depth": ("int", 3, 8, False, [4, 6]),
        "l2_leaf_reg": ("float", 0.5, 30.0, True, [1.0, 10.0]),
        "random_strength": ("float", 0.1, 10.0, True, [0.5, 5.0]),
    },
    "HistGB": {
        "max_iter": ("int", 100, 1500, False, [300, 1000]),
        "learning_rate": ("float", 0.01, 0.2, True, [0.03, 0.1]),
        "max_leaf_nodes": ("int", 7, 63, False, [15, 31]),
        "min_samples_leaf": ("int", 2, 40, False, [5, 20]),
        "l2_regularization": ("float", 1e-3, 10.0, True, [0.01, 1.0]),
    },
    "KNN": {
        "n_neighbors": ("int", 2, 20, False, [3, 5, 8, 12]),
        "weights": ("cat", ["uniform", "distance"], None, False, ["uniform", "distance"]),
        "p": ("cat", [1, 2], None, False, [1, 2]),
    },
}
TUNED_MODELS = list(SPACES)
# Scored with their own fitting (GP: marginal likelihood; TabPFN: pretrained), no hyperparameter search.
UNTUNED_MODELS = ["GP", "TabPFN"]
METHODS = ["grid", "random", "optuna"]
PARALLEL_MODELS = {"RF", "ExtraTrees", "XGBoost", "LightGBM"}


def decode(name: str, params: dict) -> dict:
    """Search-space values -> estimator params (Optuna categoricals must be plain scalars)."""
    params = dict(params)
    if name == "ANN" and isinstance(params.get("hidden_layer_sizes"), str):
        params["hidden_layer_sizes"] = tuple(int(n) for n in params["hidden_layer_sizes"].split("-"))
    if name in PARALLEL_MODELS:
        params["n_jobs"] = 1  # parallelism is across CV tasks instead
    if name == "CatBoost":
        params["thread_count"] = 1
    return params


def make_stack(base_params: dict) -> StackingRegressor:
    """Stacking of config.STACK_BASES with the given tuned params; Ridge meta-learner on 5-fold OOF predictions."""
    bases = [(n, models.make(n, **decode(n, base_params[n]))) for n in C.STACK_BASES]
    return StackingRegressor(bases, final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 13)), cv=evaluate.kfold(), n_jobs=1)


def _stack_task(scheme, fold, tr, te, X, y, base_params):
    model = make_stack(base_params).fit(X.iloc[tr], y.iloc[tr])
    row = {"model": "Stacking", "method": "stack", "outer": scheme, "fold": fold}
    pred = model.predict(X.iloc[te])
    row.update(evaluate.metrics(y.iloc[te], pred))
    row["_pred"] = pd.Series(pred, index=X.index[te])
    return row


def _grid(name: str) -> list[dict]:
    return list(ParameterGrid({p: spec[4] for p, spec in SPACES[name].items()}))


def _sample(name: str, rng) -> dict:
    out = {}
    for p, (kind, lo, hi, log, _) in SPACES[name].items():
        if kind == "cat":
            out[p] = lo[rng.randint(len(lo))]
        elif log:
            v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            out[p] = int(round(v)) if kind == "int" else v
        else:
            out[p] = int(rng.randint(lo, hi + 1)) if kind == "int" else float(rng.uniform(lo, hi))
    return out


def _suggest(name: str, trial) -> dict:
    out = {}
    for p, (kind, lo, hi, log, _) in SPACES[name].items():
        if kind == "cat":
            out[p] = trial.suggest_categorical(p, lo)
        elif kind == "int":
            out[p] = trial.suggest_int(p, lo, hi, log=log)
        else:
            out[p] = trial.suggest_float(p, lo, hi, log=log)
    return out


def _inner_score(name, params, X, y, seed) -> float:
    model = models.make(name, **decode(name, params))
    return cross_val_score(model, X, y, cv=evaluate.kfold(seed=seed), scoring="r2").mean()


def search(name: str, method: str, X, y, budget: int | None, seed: int) -> tuple[dict, float, int]:
    """Return (best params, best inner-CV R2, evaluations used)."""
    grid = _grid(name)
    n = len(grid) if budget is None else min(budget, len(grid))
    if method == "grid":
        if n < len(grid):  # quick mode: a random subset of the grid
            grid = [grid[i] for i in check_random_state(seed).choice(len(grid), n, replace=False)]
        candidates = grid
    elif method == "random":
        rng = check_random_state(seed + 10_000)  # independent of Optuna's random start-up trials
        candidates = [_sample(name, rng) for _ in range(n)]
    elif method == "optuna":
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(lambda t: _inner_score(name, _suggest(name, t), X, y, seed), n_trials=n)
        return study.best_params, study.best_value, n
    else:
        raise ValueError(method)
    scores = [_inner_score(name, p, X, y, seed) for p in candidates]
    best = int(np.argmax(scores))
    return candidates[best], scores[best], n


def _outer_task(name, method, scheme, fold, tr, te, X, y, budget):
    t0 = time.time()
    seed = C.SEED + fold
    params, inner, n = search(name, method, X.iloc[tr], y.iloc[tr], budget, seed)
    model = models.make(name, **decode(name, params)).fit(X.iloc[tr], y.iloc[tr])
    row = {"model": name, "method": method, "outer": scheme, "fold": fold, "evals": n,
           "inner R2": inner, "seconds": time.time() - t0, "params": json.dumps(params)}
    pred = model.predict(X.iloc[te])
    row.update(evaluate.metrics(y.iloc[te], pred))
    row["_pred"] = pd.Series(pred, index=X.index[te])
    return row


def _default_task(name, scheme, fold, tr, te, X, y):
    model = models.make(name, **decode(name, {})).fit(X.iloc[tr], y.iloc[tr])
    row = {"model": name, "method": "default", "outer": scheme, "fold": fold}
    pred = model.predict(X.iloc[te])
    row.update(evaluate.metrics(y.iloc[te], pred))
    row["_pred"] = pd.Series(pred, index=X.index[te])
    return row


def _final_task(name, method, X_tr, y_tr, X_te, y_te, budget):
    t0 = time.time()
    params, inner, n = search(name, method, X_tr, y_tr, budget, C.SEED)
    model = models.make(name, **decode(name, params)).fit(X_tr, y_tr)
    row = {"model": name, "method": method, "evals": n, "inner R2": inner, "seconds": time.time() - t0}
    row.update({f"Test {k}": v for k, v in evaluate.metrics(y_te, model.predict(X_te)).items()})
    row["Train R2"] = evaluate.metrics(y_tr, model.predict(X_tr))["R2"]
    return row, params


def run(quick: bool = False) -> pd.DataFrame:
    budget = 4 if quick else None
    names = ["LightGBM", "SVR"] + C.STACK_BASES if quick else TUNED_MODELS
    names = list(dict.fromkeys(names))
    df = data.load_clean()
    X, y, g = data.xyg(df)
    outer = {
        "random": list(evaluate.kfold().split(X)),
        "group": list(GroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED).split(X, groups=g)),
    }
    train, test = evaluate.holdout(df)
    X_tr, y_tr, _ = data.xyg(train)
    X_te, y_te, _ = data.xyg(test)

    tasks = [delayed(_outer_task)(n, m, s, f, tr, te, X, y, budget)
             for n in names for m in METHODS for s, splits in outer.items() for f, (tr, te) in enumerate(splits)]
    tasks += [delayed(_default_task)(n, s, f, tr, te, X, y)
              for n in names for s, splits in outer.items() for f, (tr, te) in enumerate(splits)]
    finals = [delayed(_final_task)(n, m, X_tr, y_tr, X_te, y_te, budget) for n in names for m in METHODS]
    print(f"{len(tasks)} nested-CV tasks + {len(finals)} final searches on {len(names)} models", flush=True)

    out = Parallel(n_jobs=-1, verbose=5)(tasks + finals)
    # Untuned models. TabPFN loads ~0.9 GB of weights per worker, so only two workers.
    jobs = [(n, s, f, tr, te, X, y) for n in UNTUNED_MODELS for s, splits in outer.items()
            for f, (tr, te) in enumerate(splits)]
    untuned = Parallel(n_jobs=-1)(delayed(_default_task)(*j) for j in jobs if j[0] not in models.NEEDS_TORCH)
    with models.fresh_pool(2) as pool:  # PyTorch models never share a process with LightGBM & co.
        untuned += [f.result() for f in [pool.submit(_default_task, *j) for j in jobs if j[0] in models.NEEDS_TORCH]]
    nested = pd.DataFrame(out[:len(tasks)] + untuned)
    final_rows = [r for r, _ in out[len(tasks):]]
    params = {}
    for r, p in out[len(tasks):]:
        params.setdefault(r["model"], {})[r["method"]] = p

    # Stacking per outer fold, each base learner using the Optuna params tuned on that same fold.
    fold_params = {(r["outer"], r["fold"], r["model"]): json.loads(r["params"])
                   for _, r in nested[nested["method"] == "optuna"].iterrows()}
    stacks = [delayed(_stack_task)(s, f, tr, te, X, y, {n: fold_params[(s, f, n)] for n in C.STACK_BASES})
              for s, splits in outer.items() for f, (tr, te) in enumerate(splits)]
    nested = pd.concat([nested, pd.DataFrame(Parallel(n_jobs=-1)(stacks))], ignore_index=True)
    stack_params = {n: params[n]["optuna"] for n in C.STACK_BASES}
    stack = make_stack(stack_params).fit(X_tr, y_tr)
    final_rows.append({"model": "Stacking", "method": "stack",
                       **{f"Test {k}": v for k, v in evaluate.metrics(y_te, stack.predict(X_te)).items()},
                       "Train R2": evaluate.metrics(y_tr, stack.predict(X_tr))["R2"]})
    params["Stacking"] = {"stack": stack_params}

    suffix = "_quick" if quick else ""
    nested.drop(columns="_pred").to_csv(C.RESULTS / f"tuning_nested{suffix}.csv", index=False)
    (C.RESULTS / f"tuned_params{suffix}.json").write_text(json.dumps(params, indent=2))
    final = pd.DataFrame(final_rows)
    final.round(4).to_csv(C.RESULTS / f"tuned_holdout{suffix}.csv", index=False)

    comparison = summarise(nested, y)
    comparison.to_csv(C.RESULTS / f"tuning_comparison{suffix}.csv", index=False)
    gain = default_vs_tuned(comparison)
    gain.to_csv(C.RESULTS / f"default_vs_tuned{suffix}.csv", index=False)
    print(comparison.to_string(index=False))
    print(gain.to_string(index=False))
    return comparison


def summarise(nested: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Metrics on pooled outer out-of-fold predictions (as in the baseline), plus fold-to-fold R2 sd."""
    rows = []
    for (name, method, scheme), g in nested.groupby(["model", "method", "outer"]):
        pred = pd.concat(g["_pred"].tolist())
        prefix = "CV" if scheme == "random" else "GroupCV"
        row = {"model": name, "method": method}
        row.update({f"{prefix} {k}": v for k, v in evaluate.metrics(y.loc[pred.index], pred).items()})
        row[f"{prefix} R2 fold sd"] = g["R2"].std()
        if scheme == "random" and method != "default":
            row["inner R2"] = g["inner R2"].mean()
            row["seconds per search"] = g["seconds"].mean()
        rows.append(row)
    res = pd.DataFrame(rows).groupby(["model", "method"]).first().reset_index()
    return res.sort_values(["model", "CV R2"], ascending=[True, False]).round(4)


def default_vs_tuned(comparison: pd.DataFrame) -> pd.DataFrame:
    """Per model: default vs best tuning method (by nested random-CV R2), on the same outer folds."""
    rows = []
    for name, g in comparison.groupby("model"):
        if not ((g["method"] == "default").any() and g["method"].isin(METHODS).any()):
            continue  # untuned models and stacking have nothing to compare
        default = g[g["method"] == "default"].iloc[0]
        tuned = g[g["method"].isin(METHODS)].sort_values("CV R2", ascending=False).iloc[0]
        rows.append({
            "model": name, "best method": tuned["method"],
            "default CV R2": default["CV R2"], "tuned CV R2": tuned["CV R2"],
            "default CV RMSE": default["CV RMSE"], "tuned CV RMSE": tuned["CV RMSE"],
            "CV RMSE reduction %": 100 * (1 - tuned["CV RMSE"] / default["CV RMSE"]),
            "default GroupCV R2": default["GroupCV R2"], "tuned GroupCV R2": tuned["GroupCV R2"],
        })
    return pd.DataFrame(rows).sort_values("tuned CV R2", ascending=False).round(4)
