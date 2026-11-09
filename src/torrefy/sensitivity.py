"""Sensitivity analysis of the best tuned model: SHAP, Sobol indices, ±10 % OAT, partial dependence.

Everything here saves tables to results/; notebooks/report.ipynb draws the figures.
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from . import config as C
from . import data, evaluate, models, tuning

PDP_FEATURES = ["torrefaction_temp", "torrefaction_time_min", "hemicellulose", "lignin", "cellulose", "ash"]
OAT_STEP = 0.10


def best_model() -> tuple[str, str, dict]:
    """Best tuned (model, method) by nested random-CV R2 among the monotone-constrained models.
    Unconstrained models can show yield rising with time, which makes PDPs and operating windows
    unphysical; in this dataset the best constrained model is within fold noise of the best overall."""
    comparison = pd.read_csv(C.RESULTS / "tuning_comparison.csv")
    eligible = (comparison["method"] != "default") & comparison["model"].isin(C.MONOTONE_BY_DEFAULT)
    tuned = comparison[eligible].sort_values("CV R2", ascending=False).iloc[0]
    params = json.loads((C.RESULTS / "tuned_params.json").read_text())[tuned["model"]][tuned["method"]]
    return tuned["model"], tuned["method"], params


def fit_best():
    name, method, params = best_model()
    df = data.load_clean()
    train, test = evaluate.holdout(df)
    X_tr, y_tr, _ = data.xyg(train)
    model = models.make(name, **tuning.decode(name, params)).fit(X_tr, y_tr)
    return name, method, params, model, df, train, test


def shap_values(name, model, X_background, X_explain) -> np.ndarray:
    """SHAP values in yield units. Tree models are explained on the transformed inputs; the
    transforms are per-feature and monotone, so each value belongs to the raw feature."""
    pre, est = model[:-1], model[-1]
    if name in models.TREE_MODELS:
        explainer = shap.TreeExplainer(est)
        return explainer.shap_values(pre.transform(X_explain))
    background = shap.sample(X_background, 100, random_state=C.SEED)
    explainer = shap.Explainer(model.predict, background, algorithm="permutation", seed=C.SEED)
    return explainer(X_explain).values


def sobol(model, X: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sobol indices over the central 95 % of each input, sampled independently and uniformly.
    Independent sampling ignores correlations between composition inputs (stated in the report)."""
    lo, hi = X.quantile(0.025), X.quantile(0.975)
    problem = {"num_vars": len(C.FEATURES), "names": C.FEATURES,
               "bounds": [[lo[f], hi[f]] for f in C.FEATURES]}
    samples = sobol_sample.sample(problem, n, calc_second_order=True, seed=C.SEED)
    y = model.predict(pd.DataFrame(samples, columns=C.FEATURES))
    si = sobol_analyze.analyze(problem, y, calc_second_order=True, seed=C.SEED)
    first = pd.DataFrame({"feature": C.FEATURES, "S1": si["S1"], "S1 conf": si["S1_conf"],
                          "ST": si["ST"], "ST conf": si["ST_conf"]})
    pairs = [(C.FEATURES[i], C.FEATURES[j], si["S2"][i, j], si["S2_conf"][i, j])
             for i in range(len(C.FEATURES)) for j in range(i + 1, len(C.FEATURES))]
    second = pd.DataFrame(pairs, columns=["feature 1", "feature 2", "S2", "S2 conf"])
    return first, second.sort_values("S2", ascending=False)


def oat(model, df: pd.DataFrame) -> pd.DataFrame:
    """±10 % one-at-a-time change of each input around a base point. Base points: the dataset
    median, and per species the species-median composition at the dataset-median temperature/time."""
    X = df[C.FEATURES]
    bases = {"dataset median": X.median()}
    for species, g in df.groupby("feedstock_species"):
        base = g[C.FEATURES].median().fillna(X.median())
        base[C.PROCESS_ONLY] = X[C.PROCESS_ONLY].median()
        bases[species] = base
    rows = []
    for label, base in bases.items():
        y0 = model.predict(base.to_frame().T)[0]
        for f in C.FEATURES:
            row = {"base": label, "feature": f, "base value": base[f], "base yield": y0}
            for sign, tag in [(-1, "-10%"), (1, "+10%")]:
                x = base.copy()
                x[f] *= 1 + sign * OAT_STEP
                row[f"yield {tag}"] = model.predict(x.to_frame().T)[0]
            row["delta -10%"] = row["yield -10%"] - y0
            row["delta +10%"] = row["yield +10%"] - y0
            rows.append(row)
    return pd.DataFrame(rows).round(3)


def partial_dependence(model, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average prediction over the dataset with one (or two) inputs set to each grid value."""
    def pd_at(assign: dict) -> float:
        Xg = X.copy()
        for f, v in assign.items():
            Xg[f] = v
        return model.predict(Xg).mean()

    one = []
    for f in PDP_FEATURES:
        for v in np.linspace(X[f].quantile(0.025), X[f].quantile(0.975), 40):
            one.append({"feature": f, "value": v, "yield": pd_at({f: v})})
    two = [{"torrefaction_temp": t, "torrefaction_time_min": m,
            "yield": pd_at({"torrefaction_temp": t, "torrefaction_time_min": m})}
           for t in np.arange(200, 301, 5) for m in np.arange(10, 121, 5)]
    return pd.DataFrame(one), pd.DataFrame(two)


def run(quick: bool = False) -> None:
    name, method, params, model, df, train, test = fit_best()
    print(f"best model: {name} tuned with {method}: {params}")
    X_all = df[C.FEATURES]
    X_tr, X_te = train[C.FEATURES], test[C.FEATURES]
    out = C.RESULTS
    joblib.dump({"model": model, "name": name, "method": method, "params": params, "features": C.FEATURES},
                out / "best_model.joblib")

    for label, X in [("test", X_te), ("all", X_all)]:
        sv = pd.DataFrame(shap_values(name, model, X_tr, X), columns=C.FEATURES, index=X.index)
        sv.to_csv(out / f"shap_values_{label}.csv")
    shap_rank = pd.read_csv(out / "shap_values_all.csv", index_col=0).abs().mean().sort_values(ascending=False)
    shap_rank.rename("mean |SHAP|").to_csv(out / "shap_importance.csv")
    print("mean |SHAP| (all data):\n" + shap_rank.round(2).to_string())

    first, second = sobol(model, X_all, n=256 if quick else 2048)
    first.round(4).to_csv(out / "sobol_indices.csv", index=False)
    second.round(4).to_csv(out / "sobol_second_order.csv", index=False)
    print(first.round(3).to_string(index=False))
    print(f"sum S1 = {first['S1'].sum():.3f}")

    oat(model, df).to_csv(out / "oat_sensitivity.csv", index=False)
    one, two = partial_dependence(model, X_all)
    one.round(3).to_csv(out / "pdp_1d.csv", index=False)
    two.round(3).to_csv(out / "pdp_2d_temp_time.csv", index=False)
    print("saved SHAP, Sobol, OAT and PDP tables to results/")
