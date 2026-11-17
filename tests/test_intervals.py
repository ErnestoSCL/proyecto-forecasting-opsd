"""Pruebas de src/intervals.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.intervals import empirical_interval, residual_quantiles  # noqa: E402
from src.metrics import coverage  # noqa: E402

RESIDUALS = np.arange(-50, 51, dtype=float)  # 101 residuos uniformes de -50 a 50


def test_residual_quantiles_hand_example():
    q = residual_quantiles(RESIDUALS)
    assert q[0.80] == pytest.approx((-40, 40))      # P10 y P90
    assert q[0.95] == pytest.approx((-47.5, 47.5))  # P2.5 y P97.5


def test_residual_quantiles_ignore_nans_and_reject_empty():
    q = residual_quantiles(np.r_[RESIDUALS, np.nan])
    assert q[0.80] == pytest.approx((-40, 40))
    with pytest.raises(ValueError):
        residual_quantiles([np.nan, np.nan])


def test_empirical_interval_has_contract_columns_and_index():
    y_hat = pd.Series([1000.0, 2000.0], index=pd.date_range("2019-01-01", periods=2, freq="h"))
    out = empirical_interval(y_hat, RESIDUALS)
    assert list(out.columns) == ["lower_80", "upper_80", "lower_95", "upper_95"]
    assert out.index.equals(y_hat.index)
    assert out.loc[y_hat.index[0], "lower_95"] == pytest.approx(952.5)
    assert out.loc[y_hat.index[1], "upper_80"] == pytest.approx(2040)


def test_intervals_are_nested():
    rng = np.random.default_rng(42)
    out = empirical_interval(np.zeros(5), rng.standard_t(df=3, size=5000))
    assert (out["lower_95"] <= out["lower_80"]).all()
    assert (out["upper_80"] <= out["upper_95"]).all()


def test_interval_is_asymmetric_when_errors_are():
    """Si el modelo suele quedarse corto (residuos positivos), la banda se estira hacia arriba."""
    rng = np.random.default_rng(42)
    skewed = rng.exponential(100, 10_000) - 50  # cola larga hacia arriba
    out = empirical_interval(np.array([0.0]), skewed)
    assert out["upper_95"].iloc[0] > abs(out["lower_95"].iloc[0])


def test_calibrated_on_same_distribution():
    """Si el futuro se equivoca como el pasado, la cobertura empírica ronda la nominal."""
    rng = np.random.default_rng(42)
    past_errors = rng.standard_t(df=4, size=20_000)
    future_errors = rng.standard_t(df=4, size=20_000)
    y_hat = np.zeros(20_000)
    y = y_hat + future_errors
    band = empirical_interval(y_hat, past_errors)
    assert coverage(y, band["lower_80"], band["upper_80"]) == pytest.approx(0.80, abs=0.01)
    assert coverage(y, band["lower_95"], band["upper_95"]) == pytest.approx(0.95, abs=0.01)
