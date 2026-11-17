"""Pruebas de src/metrics.py (parte de Adrián). Responsable: Adrián (A)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import mae, mase, seasonal_naive_scale  # noqa: E402


# --------------------------------------------------------------------------- mae
def test_mae_hand_example():
    # errores 10, 10, 30 -> 50 / 3
    assert mae([100, 200, 300], [110, 190, 330]) == pytest.approx(50 / 3)


def test_mae_is_zero_for_perfect_forecast():
    assert mae([1, 2, 3], [1, 2, 3]) == 0


def test_mae_does_not_hide_nans():
    assert np.isnan(mae([1, np.nan, 3], [1, 2, 3]))


def test_mae_rejects_different_lengths():
    with pytest.raises(ValueError):
        mae([1, 2, 3], [1, 2])


# --------------------------------------------------------------------------- mase
def test_seasonal_naive_scale_hand_example():
    # m=2: |3-1|, |4-2|, |8-3| -> (2 + 2 + 5) / 3 = 3
    assert seasonal_naive_scale([1, 2, 3, 4, 8], m=2) == pytest.approx(3)


def test_mase_equals_one_when_model_is_the_seasonal_naive():
    """Si el 'modelo' es el propio seasonal naive sobre el train, su MASE es exactamente 1."""
    rng = np.random.default_rng(42)
    y_train = 1000 + 100 * np.sin(np.arange(24 * 30) * 2 * np.pi / 168) + rng.normal(0, 10, 24 * 30)
    m = 168
    assert mase(y_train[m:], y_train[:-m], y_train, m=m) == pytest.approx(1.0)


def test_mase_below_one_means_better_than_naive():
    y_train = np.tile([10.0, 20.0, 30.0, 40.0], 50) + np.arange(200) * 0.5  # naive falla por la tendencia
    y_test = np.array([100.0, 110.0])
    good = mase(y_test, y_test + 1, y_train, m=4)   # error de 1 frente a una escala de 2
    bad = mase(y_test, y_test + 10, y_train, m=4)   # error de 10
    assert good < 1 < bad


def test_mase_needs_enough_train():
    with pytest.raises(ValueError):
        seasonal_naive_scale(np.arange(100), m=168)
