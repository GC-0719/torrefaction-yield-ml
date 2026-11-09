"""Model zoo. Every model is wrapped so imputation and Yeo-Johnson are fit inside each CV fold."""
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from .config import DECREASING, FEATURES, MONOTONE_BY_DEFAULT, SEED


def _estimators() -> dict:
    return {
        "RF": RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=500, random_state=SEED, n_jobs=-1),
        "GBR": GradientBoostingRegressor(random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=500, learning_rate=0.05, random_state=SEED, n_jobs=-1, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=SEED, verbosity=-1, n_jobs=-1),
        "SVR": SVR(),
        "ANN": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, early_stopping=True, random_state=SEED),
        "Ridge": Ridge(),
    }


MODEL_NAMES = list(_estimators())
TREE_MODELS = {"RF", "ExtraTrees", "GBR", "XGBoost", "LightGBM"}
SCALED_TARGET = {"SVR", "ANN"}  # kernel/NN models need a standardised target


MONOTONE_MODELS = {"RF", "ExtraTrees", "XGBoost", "LightGBM"}


def _monotone_params(name: str, features: list[str]) -> dict:
    cst = [-1 if f in DECREASING else 0 for f in features]
    if name == "LightGBM":
        return {"monotone_constraints": cst, "monotone_constraints_method": "advanced"}
    if name == "XGBoost":
        return {"monotone_constraints": tuple(cst)}
    return {"monotonic_cst": cst}


def make(name: str, features: list[str] = FEATURES, monotone: bool | None = None, **params) -> Pipeline:
    """Imputer -> Yeo-Johnson (standardised) -> estimator. `params` go to the estimator.

    monotone=None uses config.MONOTONE_BY_DEFAULT. monotone=True forces predictions to be non-increasing in temperature/time/severity
    (Yeo-Johnson is order-preserving, so the constraint direction survives the transform).
    """
    est = _estimators()[name]
    if monotone is None:
        monotone = name in MONOTONE_BY_DEFAULT
    if monotone and name in MONOTONE_MODELS:
        est.set_params(**_monotone_params(name, features))
    if params:
        est.set_params(**params)
    if name in SCALED_TARGET:
        est = TransformedTargetRegressor(regressor=est, transformer=StandardScaler())
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("yeojohnson", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("model", est),
    ])
