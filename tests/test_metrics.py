import numpy as np
import pytest

from torrefy.evaluate import metrics


def test_perfect_prediction():
    y = np.array([50.0, 60.0, 70.0, 80.0])
    m = metrics(y, y)
    assert m["R2"] == pytest.approx(1.0)
    assert m["R"] == pytest.approx(1.0)
    assert m["RMSE"] == m["MAE"] == m["MAPE"] == m["MBE"] == 0


def test_known_values():
    y = np.array([50.0, 60.0, 70.0, 80.0])
    p = y + np.array([2.0, -2.0, 2.0, -2.0])
    m = metrics(y, p)
    assert m["RMSE"] == pytest.approx(2.0)
    assert m["MAE"] == pytest.approx(2.0)
    assert m["MBE"] == pytest.approx(0.0)
    assert m["R2"] == pytest.approx(1 - 16 / 500)
    assert m["MAPE"] == pytest.approx(100 * np.mean(2 / y))


def test_bias_sign_is_predicted_minus_measured():
    y = np.array([50.0, 60.0, 70.0])
    assert metrics(y, y + 3)["MBE"] == pytest.approx(3.0)   # over-prediction is positive
    assert metrics(y, y - 3)["MBE"] == pytest.approx(-3.0)


def test_constant_prediction_has_no_correlation():
    y = np.array([50.0, 60.0, 70.0])
    assert np.isnan(metrics(y, np.full(3, 60.0))["R"])
