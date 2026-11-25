"""Model zoo. Every model is wrapped so imputation and Yeo-Johnson are fit inside each CV fold."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVR

from .config import DECREASING, FEATURES, IMPUTER, MONOTONE_BY_DEFAULT, SEED


def _xgboost():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=500, learning_rate=0.05, random_state=SEED, n_jobs=-1, verbosity=0)


def _lightgbm():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=SEED, verbosity=-1, n_jobs=-1)


def _catboost():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0,
                             allow_writing_files=False)


def _tabpfn():
    from tabpfn import TabPFNRegressor  # PyTorch; weights cached after the first licensed download
    return TabPFNRegressor(device="cpu", random_state=SEED, n_jobs=1)


# Factories, so a process only loads the libraries of the models it builds (see fresh_pool).
ESTIMATORS = {
    "RF": lambda: RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1),
    "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=500, random_state=SEED, n_jobs=-1),
    "GBR": lambda: GradientBoostingRegressor(random_state=SEED),
    "XGBoost": _xgboost,
    "LightGBM": _lightgbm,
    "CatBoost": _catboost,
    "HistGB": lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=SEED),
    "SVR": SVR,
    "ANN": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, early_stopping=True, random_state=SEED),
    "GP": lambda: GaussianProcessRegressor(normalize_y=True, n_restarts_optimizer=2, random_state=SEED),
    "KNN": lambda: KNeighborsRegressor(n_neighbors=5, weights="distance"),
    "TabPFN": _tabpfn,
    "Ridge": Ridge,
}
# PyTorch ships its own OpenMP runtime; on macOS it segfaults (or crawls) in a process that has
# also loaded LightGBM/XGBoost/CatBoost. These models therefore run only in fresh_pool() processes.
NEEDS_TORCH = {"TabPFN"}


def fresh_pool(workers: int = 2) -> ProcessPoolExecutor:
    """Newly spawned worker processes that have never loaded LightGBM/XGBoost/CatBoost."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


MODEL_NAMES = ["RF", "ExtraTrees", "GBR", "XGBoost", "LightGBM", "CatBoost", "HistGB",
               "SVR", "ANN", "GP", "KNN", "TabPFN", "Ridge"]
TREE_MODELS = {"RF", "ExtraTrees", "GBR", "XGBoost", "LightGBM", "CatBoost", "HistGB"}
SCALED_TARGET = {"SVR", "ANN"}  # kernel/NN models need a standardised target
NATIVE_NAN = {"LightGBM", "XGBoost", "CatBoost", "HistGB", "TabPFN"}  # used when imputer="auto"
MONOTONE_MODELS = {"RF", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost", "HistGB"}


def _monotone_params(name: str, features: list[str]) -> dict:
    cst = [-1 if f in DECREASING else 0 for f in features]
    if name == "LightGBM":
        return {"monotone_constraints": cst, "monotone_constraints_method": "advanced"}
    if name == "XGBoost":
        return {"monotone_constraints": tuple(cst)}
    if name == "CatBoost":  # string form: CatBoost rewrites a list in place, which breaks sklearn clone()
        return {"monotone_constraints": "(" + ",".join(map(str, cst)) + ")"}
    return {"monotonic_cst": cst}


def make(name: str, features: list[str] = FEATURES, monotone: bool | None = None, imputer: str = IMPUTER,
         **params) -> Pipeline:
    """Imputer -> Yeo-Johnson (standardised) -> estimator. `params` go to the estimator.
    `imputer`: a name from impute.IMPUTERS, or 'auto' ('none' for NATIVE_NAN models, else 'median').

    monotone=None uses config.MONOTONE_BY_DEFAULT. monotone=True forces predictions to be non-increasing in temperature/time/severity
    (Yeo-Johnson is order-preserving, so the constraint direction survives the transform).
    """
    est = ESTIMATORS[name]()
    if name == "GP":  # anisotropic Matern: one length scale per input
        est.set_params(kernel=ConstantKernel() * Matern(length_scale=np.ones(len(features)), nu=2.5) + WhiteKernel())
    if imputer == "auto":
        imputer = "none" if name in NATIVE_NAN else "median"
    if monotone is None:
        monotone = name in MONOTONE_BY_DEFAULT
    if monotone and name in MONOTONE_MODELS:
        est.set_params(**_monotone_params(name, features))
    if params:
        est.set_params(**params)
    from .impute import make_imputer  # impute imports models
    if name in SCALED_TARGET:
        est = TransformedTargetRegressor(regressor=est, transformer=StandardScaler())
    return Pipeline([
        ("impute", make_imputer(imputer)),
        ("yeojohnson", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("model", est),
    ])
