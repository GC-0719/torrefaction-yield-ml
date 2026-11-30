"""Feature study: which inputs (and monotone constraints) generalise to unseen feedstocks."""
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from . import config as C
from . import data, evaluate, models

PROCESS = ["torrefaction_temp", "torrefaction_time_min"]
PROCESS_ENG = ["torrefaction_temp", "log_time", "severity"]
COMPOSITION = ["cellulose", "hemicellulose", "lignin"]
PROXIMATE = ["volatile_carbon", "fixed_carbon", "ash", "higher_heating_value"]

FEATURE_SETS = {
    "process": PROCESS,
    "process_eng": PROCESS_ENG,
    "proposal": PROCESS + PROXIMATE[:3] + COMPOSITION + PROXIMATE[3:],
    "proposal_eng": PROCESS_ENG + PROXIMATE + COMPOSITION,
    "lean": PROCESS_ENG + ["hemicellulose", "lignin", "ash"],
    "lean_particle": PROCESS_ENG + ["hemicellulose", "lignin", "ash", "log_particle"],
    "proposal_eng_particle": PROCESS_ENG + PROXIMATE + COMPOSITION + ["log_particle"],
    # Teammate's sets: the progress deck's 9 inputs (slide 5) and the written report's 13.
    "teammate_deck": PROCESS + COMPOSITION + ["volatile_carbon", "ash", "C", "N"],
    "teammate_report": PROCESS + ["moisture_content"] + COMPOSITION + PROXIMATE[:3]
                       + ["C", "H", "higher_heating_value", "particle_size_mm"],
}

# (label, model name, monotone)
CANDIDATES = [
    ("Ridge", "Ridge", False),
    ("RF", "RF", False),
    ("LightGBM", "LightGBM", False),
    ("LightGBM mono", "LightGBM", True),
    ("XGBoost mono", "XGBoost", True),
    ("RF mono", "RF", True),
]


def run(only: list[str] | None = None) -> pd.DataFrame:
    """Evaluate every feature set (or just `only`, merged into the existing results file)."""
    df = data.load_clean()
    y, groups = df[C.TARGET], df[C.GROUP]
    rsplits = evaluate.random_splits(df)
    rows = []
    for set_name, feats in FEATURE_SETS.items():
        if only and set_name not in only:
            continue
        X = df[feats]
        for label, name, mono in CANDIDATES:
            model = models.make(name, features=feats, monotone=mono)
            group = evaluate.grouped_cv(model, X, y, groups)
            rand = evaluate.cross_validate(model, X, y, rsplits)
            row = {"features": set_name, "n_features": len(feats), "model": label,
                   "GroupCV R2": group["R2"].mean(), "GroupCV R2 sd": group["R2"].std(),
                   "GroupCV R": group["R"].mean(), "GroupCV RMSE": group["RMSE"].mean(),
                   "GroupCV MAE": group["MAE"].mean(), "GroupCV MBE": group["MBE"].mean(),
                   "CV R2": rand["R2"].mean(), "CV R": rand["R"].mean(), "CV RMSE": rand["RMSE"].mean(),
                   "CV MAE": rand["MAE"].mean(), "CV MBE": rand["MBE"].mean()}
            rows.append(row)
            print(f"{set_name:<22} {label:<14} GroupCV R2 {row['GroupCV R2']:.3f} RMSE {row['GroupCV RMSE']:.2f} "
                  f"| CV R2 {row['CV R2']:.3f}", flush=True)
    res = pd.DataFrame(rows).round(4)
    out = C.RESULTS / "feature_study.csv"
    if only and out.exists():
        old = pd.read_csv(out)
        res = pd.concat([old[~old["features"].isin(only)], res], ignore_index=True)
    res.to_csv(out, index=False)
    return res


# Candidate pool for selection: the proposal's inputs plus everything the teammate's sets use.
POOL = FEATURE_SETS["proposal"] + ["C", "H", "N", "O", "moisture_content", "particle_size_mm"]


def _inner_r2(feats, X, y, groups, scheme) -> float:
    """Mean inner-CV R2 of LightGBM on `feats`, with folds of the same kind as the outer scheme."""
    model = models.make("LightGBM", features=feats, n_jobs=1)
    if scheme == "random":
        splits = list(evaluate.kfold().split(X))
    else:
        splits = list(GroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED).split(X, groups=groups))
    return evaluate.cross_validate(model, X[feats], y, splits)["R2"].mean()


def _forward_path(scheme, fold, tr, te, X, y, groups) -> list[dict]:
    """Greedy forward selection on the outer-training rows only; every subset on the path is then
    scored once on the outer-test rows, which the selection never saw."""
    X_tr, y_tr, g_tr = X.iloc[tr], y.iloc[tr], groups.iloc[tr]
    chosen, rows = [], []
    while len(chosen) < len(POOL):
        scores = {f: _inner_r2(chosen + [f], X_tr, y_tr, g_tr, scheme) for f in POOL if f not in chosen}
        best = max(scores, key=scores.get)
        chosen.append(best)
        model = models.make("LightGBM", features=chosen, n_jobs=1).fit(X_tr[chosen], y_tr)
        rows.append({"scheme": scheme, "fold": fold, "k": len(chosen), "added": best, "inner R2": scores[best],
                     "features": "|".join(chosen),
                     "_pred": pd.Series(model.predict(X.iloc[te][chosen]), index=X.index[te])})
    return rows


def run_selection() -> pd.DataFrame:
    df = data.load_clean()
    X, y, groups = df[POOL], df[C.TARGET], df[C.GROUP]
    outer = {
        "random": list(evaluate.kfold().split(X)),
        "group": list(GroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED).split(X, groups=groups)),
    }
    tasks = [delayed(_forward_path)(s, f, tr, te, X, y, groups)
             for s, splits in outer.items() for f, (tr, te) in enumerate(splits)]
    paths = pd.DataFrame([r for rows in Parallel(n_jobs=-1)(tasks) for r in rows])

    summary = []
    for (scheme, k), g in paths.groupby(["scheme", "k"]):
        pred = pd.concat(g["_pred"].tolist())
        row = {"scheme": scheme, "k": k, "inner R2": g["inner R2"].mean()}
        row.update({f"outer {m}": v for m, v in evaluate.metrics(y.loc[pred.index], pred).items()})
        for f in POOL:  # in how many outer folds the size-k subset contains f
            row[f] = int(g["features"].str.split("|").apply(lambda s: f in s).sum())
        summary.append(row)
    summary = pd.DataFrame(summary).round(4)
    paths.drop(columns="_pred").round(4).to_csv(C.RESULTS / "feature_selection_paths.csv", index=False)
    summary.to_csv(C.RESULTS / "feature_selection.csv", index=False)
    print(summary[["scheme", "k", "inner R2", "outer R2", "outer RMSE"]].to_string(index=False))
    return summary
