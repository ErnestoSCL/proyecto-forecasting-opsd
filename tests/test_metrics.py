"""Pruebas de src/metrics.py (parte de Adrián). Responsable: Adrián (A)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import (  # noqa: E402
    coverage,
    interval_width,
    mae,
    mase,
    seasonal_naive_scale,
    violations,
)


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


# --------------------------------------------------------------------------- intervalos
# 10 horas con banda [90, 110]: 7 dentro, 2 por encima, 1 por debajo
Y = np.array([100, 95, 105, 90, 110, 101, 99, 120, 130, 80], dtype=float)
LOWER = np.full(10, 90.0)
UPPER = np.full(10, 110.0)


def test_coverage_hand_example():
    assert coverage(Y, LOWER, UPPER) == pytest.approx(0.7)


def test_coverage_includes_the_limits():
    """Caer justo en el borde (90 o 110) cuenta como cobertura."""
    assert coverage([90, 110], [90, 90], [110, 110]) == 1.0


def test_violations_hand_example():
    v = violations(Y, LOWER, UPPER)
    assert v["upper"] == pytest.approx(0.2)   # 120 y 130
    assert v["lower"] == pytest.approx(0.1)   # 80
    assert v["total"] == pytest.approx(0.3)


def test_violations_plus_coverage_equal_one():
    rng = np.random.default_rng(42)
    y = rng.normal(0, 1, 1000)
    lo, up = np.full(1000, -1.0), np.full(1000, 1.5)
    assert coverage(y, lo, up) + violations(y, lo, up)["total"] == pytest.approx(1.0)


def test_nominal_95_interval_on_normal_data_covers_about_95():
    """Con datos normales y el intervalo teórico ±1.96σ, la cobertura empírica ronda 0.95."""
    rng = np.random.default_rng(42)
    y = rng.normal(0, 1, 100_000)
    lo, up = np.full_like(y, -1.96), np.full_like(y, 1.96)
    assert coverage(y, lo, up) == pytest.approx(0.95, abs=0.005)
    v = violations(y, lo, up)
    assert v["upper"] == pytest.approx(0.025, abs=0.003)
    assert v["lower"] == pytest.approx(0.025, abs=0.003)


def test_interval_width():
    assert interval_width([90, 80], [110, 130]) == pytest.approx(35)  # (20 + 50) / 2


def test_interval_metrics_reject_inverted_or_nan():
    with pytest.raises(ValueError):
        coverage([100], [110], [90])
    with pytest.raises(ValueError):
        interval_width([110], [90])
    with pytest.raises(ValueError):
        violations([np.nan], [90], [110])
