"""Feature study: which inputs (and monotone constraints) generalise to unseen feedstocks."""
import pandas as pd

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


def run() -> pd.DataFrame:
    df = data.load_clean()
    y, groups = df[C.TARGET], df[C.GROUP]
    rsplits = evaluate.random_splits(df)
    rows = []
    for set_name, feats in FEATURE_SETS.items():
        X = df[feats]
        for label, name, mono in CANDIDATES:
            model = models.make(name, features=feats, monotone=mono)
            group = evaluate.grouped_cv(model, X, y, groups)
            rand = evaluate.cross_validate(model, X, y, rsplits)
            row = {"features": set_name, "n_features": len(feats), "model": label,
                   "GroupCV R2": group["R2"].mean(), "GroupCV R2 sd": group["R2"].std(),
                   "GroupCV RMSE": group["RMSE"].mean(), "GroupCV MAE": group["MAE"].mean(),
                   "CV R2": rand["R2"].mean(), "CV RMSE": rand["RMSE"].mean()}
            rows.append(row)
            print(f"{set_name:<22} {label:<14} GroupCV R2 {row['GroupCV R2']:.3f} RMSE {row['GroupCV RMSE']:.2f} "
                  f"| CV R2 {row['CV R2']:.3f}", flush=True)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(C.RESULTS / "feature_study.csv", index=False)
    return res
