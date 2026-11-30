"""Every model (except TabPFN, which needs PyTorch weights and a licence token) builds and fits with NaNs."""
import numpy as np
import pytest

from torrefy import config as C
from torrefy import data, models, tuning


@pytest.fixture(scope="module")
def sample():
    df = data.clean(data.load_raw())[0].sample(80, random_state=0)
    X, y = df[C.FEATURES], df[C.TARGET]
    assert X.isna().any().any(), "sample should contain missing inputs"
    return X, y


@pytest.mark.parametrize("name", [m for m in models.MODEL_NAMES if m not in models.NEEDS_TORCH])
def test_fit_predict(name, sample):
    X, y = sample
    pred = models.make(name).fit(X, y).predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()


def test_stacking(sample):
    X, y = sample
    pred = tuning.make_stack({n: {} for n in C.STACK_BASES}).fit(X, y).predict(X)
    assert np.isfinite(pred).all()


def test_monotone_models_do_not_rise_with_temperature(sample):
    X, y = sample
    m = models.make("LightGBM").fit(X, y)
    grid = X.iloc[[0] * 6].copy()
    grid["torrefaction_temp"] = np.linspace(200, 300, 6)
    assert (np.diff(m.predict(grid)) <= 1e-9).all()
