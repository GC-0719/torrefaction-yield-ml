"""Missing values: exact deterministic fills, fitted imputers, and the study comparing them.

Deterministic fills (same feedstock series, proximate closure, O by difference) need no fitting and cannot leak.
Published correlations (Parikh, Channiwala) are scored against measured values but not used: they do worse than
the column mean here. Fitted imputers sit inside the model pipeline and are fit on training folds only.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import data, evaluate, models

VM, FC, ASH = "volatile_carbon", "fixed_carbon", "ash"

# Parikh, Channiwala & Ghosal (2007), Fuel 86:1710 — ultimate from proximate (dry basis, wt %).
def parikh_c(fc, vm): return 0.637 * fc + 0.455 * vm
def parikh_h(fc, vm): return 0.052 * fc + 0.062 * vm
def parikh_o(fc, vm): return 0.304 * fc + 0.476 * vm

# Channiwala & Parikh (2002), Fuel 81:1051 — HHV (MJ/kg) from ultimate analysis.
def channiwala_hhv(c, h, s, o, n, a): return 0.3491 * c + 1.1783 * h + 0.1005 * s - 0.1034 * o - 0.0151 * n - 0.0211 * a

# Parikh, Channiwala & Ghosal (2005), Fuel 84:487 — HHV (MJ/kg) from proximate analysis.
def parikh_hhv(fc, vm, a): return 0.3536 * fc + 0.1559 * vm - 0.0078 * a


def inverse_parikh(c, h):
    """FC and VM from C and H by solving the two Parikh (2007) C and H equations."""
    det = 0.637 * 0.062 - 0.455 * 0.052
    return (0.062 * c - 0.455 * h) / det, (0.637 * h - 0.052 * c) / det


def formula_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """How well each correlation reproduces values that were actually measured (rows with all inputs observed)."""
    n0 = lambda s: s.fillna(0)
    checks = {
        "C from proximate (Parikh 2007)": (df["C"], parikh_c(df[FC], df[VM])),
        "H from proximate (Parikh 2007)": (df["H"], parikh_h(df[FC], df[VM])),
        "O from proximate (Parikh 2007)": (df["O"], parikh_o(df[FC], df[VM])),
        "O by difference": (df["O"], 100 - df["C"] - df["H"] - n0(df["N"]) - n0(df["S"]) - df[ASH]),
        "HHV from ultimate (Channiwala 2002)": (df["higher_heating_value"],
                                                channiwala_hhv(df["C"], df["H"], n0(df["S"]), df["O"], n0(df["N"]), df[ASH])),
        "HHV from proximate (Parikh 2005)": (df["higher_heating_value"], parikh_hhv(df[FC], df[VM], df[ASH])),
        "FC from C,H (inverse Parikh)": (df[FC], inverse_parikh(df["C"], df["H"])[0]),
        "VM from C,H (inverse Parikh)": (df[VM], inverse_parikh(df["C"], df["H"])[1]),
    }
    rows = []
    for name, (obs, est) in checks.items():
        ok = obs.notna() & est.notna()
        err = est[ok] - obs[ok]
        rows.append({"correlation": name, "n": int(ok.sum()), "MAE": err.abs().mean(), "bias": err.mean(),
                     "NRMSE": np.sqrt((err ** 2).mean()) / obs[ok].std(), "obs sd": obs[ok].std()})
    return pd.DataFrame(rows).round(3)


def literature_fill(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Exact fills only. Adds a `<col>_filled` flag for every filled column.

    The published correlations above (Parikh 2005/2007, Channiwala & Parikh 2002, inverse Parikh) reproduce
    measured values in this dataset worse than the column mean (NRMSE > 1, results/imputation_formulas.csv),
    so they are reported but not used. O by difference (NRMSE 0.82) is the only ultimate-analysis fill kept.
    """
    df = df.copy()
    log = []

    def fill(col, mask, values, how):
        values = pd.Series(values, index=df.index)
        mask = mask & df[col].isna() & values.notna()
        if mask.any():
            df.loc[mask, col] = values[mask]
            df[f"{col}_filled"] = df.get(f"{col}_filled", False) | mask
            log.append(f"{col}: {mask.sum()} filled ({how})")

    # 1. The same feedstock series reports the value on another row.
    for col in [VM, FC, ASH, "C", "H", "N", "O", "cellulose", "hemicellulose", "lignin", "particle_size_mm", "moisture_content"]:
        known = df.groupby(C.GROUP)[col].transform(lambda s: s.dropna().iloc[0] if s.dropna().nunique() == 1 else np.nan)
        fill(col, df[col].isna(), known, "same feedstock series")
    # 2. Proximate closure (dry basis: VM + FC + ash = 100).
    fill(VM, True, 100 - df[FC] - df[ASH], "100 - FC - ash")
    fill(FC, True, 100 - df[VM] - df[ASH], "100 - VM - ash")
    fill(ASH, True, 100 - df[VM] - df[FC], "100 - VM - FC")
    # 3. O by difference from measured C and H.
    n0 = lambda s: s.fillna(0)
    fill("O", df["C"].notna() & df["H"].notna(), 100 - df["C"] - df["H"] - n0(df["N"]) - n0(df["S"]) - df[ASH], "by difference")
    return df, log


IMPUTERS = ["median", "knn", "mice", "missforest", "none"]


def make_imputer(name: str):
    """Fitted imputer for the model pipeline ('none' leaves NaN for models that handle it natively)."""
    if name == "median":
        return SimpleImputer(strategy="median")
    if name == "knn":  # distances need comparable scales; downstream Yeo-Johnson re-standardises
        return make_pipeline(StandardScaler(), KNNImputer(n_neighbors=5, weights="distance"))
    if name == "mice":
        return IterativeImputer(estimator=BayesianRidge(), max_iter=25, random_state=C.SEED)
    if name == "missforest":
        return IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2, random_state=C.SEED, n_jobs=1),
                                max_iter=10, random_state=C.SEED)
    if name == "none":
        return "passthrough"
    raise ValueError(name)


STUDY_NATIVE_NAN = {"LightGBM", "XGBoost"}  # native-NaN models among this study's three


def masking_test(X: pd.DataFrame, groups: pd.Series, frac: float = 0.15, seeds=range(5)) -> pd.DataFrame:
    """Hide each partly-missing feature for `frac` of the feedstock series that report it, impute, and score
    against the truth. Masking whole series matches how values go missing in practice (a paper doesn't
    report the property) and stops imputers copying the value from sibling rows of the same feedstock."""
    rows = []
    cols = [c for c in X if 0 < X[c].isna().sum() and X[c].notna().sum() > 20]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        Xm = X.copy()
        hidden = {}
        for c in cols:
            series = groups[X[c].notna()].unique()
            pick = rng.choice(series, size=max(1, int(frac * len(series))), replace=False)
            hidden[c] = X.index[groups.isin(pick) & X[c].notna()]
            Xm.loc[hidden[c], c] = np.nan
        for name in IMPUTERS[:-1]:
            filled = pd.DataFrame(make_imputer(name).fit_transform(Xm), index=X.index, columns=X.columns)
            if name == "knn":  # undo the scaler so errors are in original units
                filled = pd.DataFrame(StandardScaler().fit(Xm).inverse_transform(filled), index=X.index, columns=X.columns)
            for c in cols:
                err = filled.loc[hidden[c], c] - X.loc[hidden[c], c]
                rows.append({"imputer": name, "seed": seed, "feature": c,
                             "NRMSE": np.sqrt((err ** 2).mean()) / X[c].std(), "MAE": err.abs().mean()})
    res = pd.DataFrame(rows)
    return res.groupby(["feature", "imputer"])[["NRMSE", "MAE"]].mean().round(3).reset_index()


def _downstream(fill, imputer, set_name, feats, model_name, df, y, groups):
    params = {"n_jobs": 1} if model_name in STUDY_NATIVE_NAN else {}
    model = models.make(model_name, features=feats, imputer=imputer, **params)
    X = df[feats]
    rand = evaluate.cross_validate(model, X, y, evaluate.random_splits(X))
    group = evaluate.grouped_cv(model, X, y, groups)
    return {"literature fills": fill, "imputer": imputer, "features": set_name, "model": model_name,
            "CV R2": rand["R2"].mean(), "CV R": rand["R"].mean(), "CV RMSE": rand["RMSE"].mean(),
            "CV MAE": rand["MAE"].mean(), "GroupCV R2": group["R2"].mean(), "GroupCV R": group["R"].mean(),
            "GroupCV RMSE": group["RMSE"].mean(), "GroupCV MAE": group["MAE"].mean(),
            "GroupCV MBE": group["MBE"].mean()}


def run_study(quick: bool = False) -> pd.DataFrame:
    from .features import FEATURE_SETS, POOL
    raw = data.load_clean()
    filled, log = literature_fill(raw)
    out = C.RESULTS

    formulas = formula_accuracy(raw)
    formulas.to_csv(out / "imputation_formulas.csv", index=False)
    print(formulas.to_string(index=False))
    print("literature fills:\n  " + "\n  ".join(log))

    mask = masking_test(raw[POOL], raw[C.GROUP], seeds=range(2) if quick else range(10))
    mask.to_csv(out / "imputation_masking.csv", index=False)
    print(mask.pivot(index="feature", columns="imputer", values="NRMSE").to_string())

    sets = {"proposal (9)": FEATURE_SETS["proposal"], "pool (15)": POOL}
    model_names = ["LightGBM"] if quick else ["LightGBM", "XGBoost", "GBR"]
    imputers = ["median", "knn"] if quick else IMPUTERS
    tasks = [delayed(_downstream)(fill_on, imp, s, feats, m, filled if fill_on else raw, raw[C.TARGET], raw[C.GROUP])
             for fill_on in [False, True] for imp in imputers for s, feats in sets.items() for m in model_names
             if not (imp == "none" and m not in STUDY_NATIVE_NAN)]
    res = pd.DataFrame(Parallel(n_jobs=-1, verbose=0)(tasks)).round(4)
    suffix = "_quick" if quick else ""
    res.to_csv(out / f"imputation_study{suffix}.csv", index=False)
    print(res.sort_values("CV R2", ascending=False).to_string(index=False))
    return res
