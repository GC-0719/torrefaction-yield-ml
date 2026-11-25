"""Statistics for the paper: model comparison tests, conformal prediction intervals, learning curve."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as st
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from . import config as C
from . import evaluate


def corrected_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test on paired per-fold scores from the same
    repeated-CV splits. Returns (t, two-sided p). The correction accounts for overlapping training sets."""
    d = np.asarray(a) - np.asarray(b)
    j = len(d)
    var = (1 / j + n_test / n_train) * d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt(var)
    return t, 2 * st.t.sf(abs(t), df=j - 1)


def friedman_nemenyi(scores: pd.DataFrame, alpha: float = 0.05) -> tuple[pd.Series, float, float]:
    """scores: rows = CV folds, columns = models (higher is better). Returns average ranks (1 = best),
    Friedman p-value and the Nemenyi critical difference in average rank (Demšar 2006)."""
    ranks = scores.rank(axis=1, ascending=False).mean().sort_values()
    p = st.friedmanchisquare(*[scores[c] for c in scores]).pvalue
    k, n = scores.shape[1], scores.shape[0]
    q = st.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return ranks, p, q * np.sqrt(k * (k + 1) / (6 * n))


def compare(fold_scores: dict[str, np.ndarray], n: int, metric: str = "R2") -> pd.DataFrame:
    """Each model vs the best by mean score, with the corrected t-test, plus Friedman/Nemenyi ranks."""
    df = pd.DataFrame(fold_scores)
    best = df.mean().idxmax()
    n_test = n // C.N_SPLITS
    ranks, p_friedman, cd = friedman_nemenyi(df)
    rows = []
    for m in df:
        t, p = corrected_ttest(df[best], df[m], n - n_test, n_test) if m != best else (np.nan, np.nan)
        rows.append({"model": m, f"mean {metric}": df[m].mean(), f"sd {metric}": df[m].std(),
                     "avg rank": ranks[m], f"t vs {best}": t, f"p vs {best}": p})
    res = pd.DataFrame(rows).sort_values(f"mean {metric}", ascending=False)
    res.attrs.update({"friedman p": p_friedman, "nemenyi CD": cd, "best": best})
    return res


def _inner_residuals(model, X, y, groups, scheme) -> np.ndarray:
    splits = (evaluate.kfold().split(X) if scheme == "random"
              else GroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED).split(X, groups=groups))
    res = np.empty(len(y))
    for tr, te in splits:
        res[te] = np.abs(y.iloc[te] - clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te]))
    return res


def conformal_coverage(model, X, y, groups, alpha: float = 0.1) -> pd.DataFrame:
    """Coverage of 1-alpha conformal intervals (prediction ± quantile of out-of-fold |residuals|), with the
    residuals calibrated either on random inner folds or on feedstock-grouped inner folds, evaluated on
    random and feedstock-grouped outer folds. Shows whether intervals hold for unseen feedstocks."""
    outer = {"random": list(evaluate.kfold().split(X)),
             "group": list(GroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED).split(X, groups=groups))}

    def task(outer_scheme, calib, tr, te):
        Xtr, ytr, gtr = X.iloc[tr], y.iloc[tr], groups.iloc[tr]
        r = _inner_residuals(model, Xtr, ytr, gtr, calib)
        q = np.quantile(r, min(1.0, (1 - alpha) * (1 + 1 / len(r))), method="higher")
        pred = clone(model).fit(Xtr, ytr).predict(X.iloc[te])
        return outer_scheme, calib, (np.abs(y.iloc[te] - pred) <= q).sum(), len(te), q

    out = Parallel(n_jobs=-1)(delayed(task)(o, c, tr, te) for o, splits in outer.items()
                              for c in ["random", "group"] for tr, te in splits)
    df = pd.DataFrame(out, columns=["evaluated on", "calibrated on", "covered", "n", "half-width"])
    res = df.groupby(["evaluated on", "calibrated on"]).agg(covered=("covered", "sum"), n=("n", "sum"),
                                                            half_width=("half-width", "mean")).reset_index()
    res["coverage"] = res["covered"] / res["n"]
    res["target"] = 1 - alpha
    return res.round(3)


def learning_curve(model, X, y, groups, sizes=(10, 15, 20, 25, 30, 35, 40), repeats: int = 5) -> pd.DataFrame:
    """Held-out-feedstock accuracy vs number of feedstock series available for training."""
    outer = list(GroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED).split(X, groups=groups))

    def task(size, rep):
        rng = np.random.default_rng(1000 * size + rep)
        preds = []
        for tr, te in outer:
            series = groups.iloc[tr].unique()
            if size > len(series):
                return None
            keep = groups.iloc[tr].isin(rng.choice(series, size=size, replace=False)).to_numpy()
            m = clone(model).fit(X.iloc[tr[keep]], y.iloc[tr[keep]])
            preds.append(pd.Series(m.predict(X.iloc[te]), index=X.index[te]))
        pred = pd.concat(preds)
        return {"series": size, "repeat": rep, **evaluate.metrics(y.loc[pred.index], pred)}

    rows = [r for r in Parallel(n_jobs=-1)(delayed(task)(s, r) for s in sizes for r in range(repeats)) if r]
    df = pd.DataFrame(rows)
    return df.groupby("series").agg(R2=("R2", "mean"), R2_sd=("R2", "std"), RMSE=("RMSE", "mean")).reset_index().round(4)
