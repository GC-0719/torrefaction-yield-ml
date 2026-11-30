"""Metrics, the fixed hold-out split, and the CV schemes used throughout."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold, train_test_split

from . import config as C
from . import data, models


def metrics(y_true, y_pred) -> dict:
    """R2, Pearson R, RMSE, MAE, MAPE (%) and mean bias error (MBE = mean of predicted - measured;
    positive = over-prediction), all in yield percentage points except R2, R and MAPE."""
    t, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "R2": r2_score(t, p),
        "R": np.corrcoef(t, p)[0, 1] if p.std() > 0 and t.std() > 0 else np.nan,
        "RMSE": root_mean_squared_error(t, p),
        "MAE": mean_absolute_error(t, p),
        "MAPE": 100 * mean_absolute_percentage_error(t, p),
        "MBE": (p - t).mean(),
    }


def holdout(df: pd.DataFrame):
    """The single 80/20 split used for every headline test number. Seed fixed in config; never re-drawn."""
    return train_test_split(df, test_size=C.TEST_SIZE, random_state=C.SEED)


def kfold(n_splits=C.N_SPLITS, seed=C.SEED):
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def random_splits(X):
    """5x5 repeated KFold (rows shuffled; the same feedstock can sit in train and test)."""
    return list(RepeatedKFold(n_splits=C.N_SPLITS, n_repeats=C.N_REPEATS, random_state=C.SEED).split(X))


def cross_validate(model, X, y, splits) -> pd.DataFrame:
    rows = []
    for tr, te in splits:
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        rows.append(metrics(y.iloc[te], m.predict(X.iloc[te])))
    return pd.DataFrame(rows)


GROUP_SEEDS = [0, 1, 2]


def grouped_oof(model, X, y, groups, seed) -> np.ndarray:
    """Out-of-fold predictions with whole feedstock series held out."""
    oof = np.empty(len(y))
    for tr, te in GroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=seed).split(X, groups=groups):
        oof[te] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    return oof


def grouped_cv(model, X, y, groups) -> pd.DataFrame:
    """Pooled out-of-fold metrics for each GroupKFold shuffle. Pooling is steadier than per-fold R2
    because folds hold whole feedstocks and differ a lot in yield spread."""
    return pd.DataFrame([metrics(y, grouped_oof(model, X, y, groups, s)) for s in GROUP_SEEDS])


def summarise(scores: pd.DataFrame, prefix: str) -> dict:
    out = {}
    for col in scores:
        out[f"{prefix} {col}"] = scores[col].mean()
        out[f"{prefix} {col} sd"] = scores[col].std()
    return out


def _baseline_one(label, name, feats, X_tr, y_tr, X_te, y_te, X, y, g, rsplits):
    model = models.make(name, features=feats)
    fitted = clone(model).fit(X_tr[feats], y_tr)
    row = {"Model": label, "Train R2": r2_score(y_tr, fitted.predict(X_tr[feats]))}
    row.update({f"Test {k}": v for k, v in metrics(y_te, fitted.predict(X_te[feats])).items()})
    row.update(summarise(cross_validate(model, X[feats], y, rsplits), "CV"))
    row.update(summarise(grouped_cv(model, X[feats], y, g), "GroupCV"))
    pred = [pd.DataFrame({"Model": label, "set": "train", "actual": y_tr, "predicted": fitted.predict(X_tr[feats])}),
            pd.DataFrame({"Model": label, "set": "test", "actual": y_te, "predicted": fitted.predict(X_te[feats])})]
    return row, pred


def run_baseline() -> pd.DataFrame:
    df = data.load_clean()
    train, test = holdout(df)
    X, y, g = data.xyg(df)
    X_tr, y_tr, _ = data.xyg(train)
    X_te, y_te, _ = data.xyg(test)
    rsplits = random_splits(X)

    candidates = [(name, name, C.FEATURES) for name in models.MODEL_NAMES]
    candidates.append(("LightGBM (T, t only)", "LightGBM", C.PROCESS_ONLY))
    rows, preds = [], []
    pool = models.fresh_pool(1)
    for label, name, feats in candidates:
        args = (label, name, feats, X_tr, y_tr, X_te, y_te, X, y, g, rsplits)
        row, pred = pool.submit(_baseline_one, *args).result() if name in models.NEEDS_TORCH else _baseline_one(*args)
        rows.append(row)
        preds += pred
        print(f"{label:<21} test R2 {row['Test R2']:.3f} | CV R2 {row['CV R2']:.3f}±{row['CV R2 sd']:.3f} "
              f"| GroupCV R2 {row['GroupCV R2']:.3f}±{row['GroupCV R2 sd']:.3f}", flush=True)
    pool.shutdown()

    res = pd.DataFrame(rows).sort_values("CV R2", ascending=False).round(4)
    res.to_csv(C.RESULTS / "baseline_metrics.csv", index=False)
    pd.concat(preds).to_csv(C.RESULTS / "baseline_predictions.csv")
    return res
