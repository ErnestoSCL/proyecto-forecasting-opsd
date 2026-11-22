"""Pruebas de src/plots.py (parte de Adrián). Responsable: Adrián (A)."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: los tests no abren gráficos

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.plots import plot_forecast_with_interval  # noqa: E402


def _preds():
    ds = pd.date_range("2019-01-01", periods=48, freq="h", tz="UTC")
    y = np.full(48, 1000.0)
    y[5], y[10], y[20] = 1200.0, 1300.0, 800.0  # 2 violaciones arriba y 1 abajo
    return pd.DataFrame({
        "zone": "DE", "ds": ds, "fold": "2019-01", "model": "SNaive168", "y": y,
        "y_hat": np.full(48, 1000.0),
        "lower_80": 950.0, "upper_80": 1050.0, "lower_95": 900.0, "upper_95": 1100.0})


def test_plot_returns_axes_with_series_and_band():
    ax = plot_forecast_with_interval(_preds(), "DE", "SNaive168")
    assert len(ax.lines) == 2               # real y pronóstico
    assert len(ax.collections) >= 2         # bandas (95 y 80) + puntos de violación
    assert "cobertura 95 %" in ax.get_title()


def test_plot_marks_violations_by_side():
    ax = plot_forecast_with_interval(_preds(), "DE", "SNaive168")
    labels = ax.get_legend_handles_labels()[1]
    assert "Violación superior (2)" in labels
    assert "Violación inferior (1)" in labels


def test_plot_zoom_and_errors():
    ax = plot_forecast_with_interval(_preds(), "DE", "SNaive168",
                                     start="2019-01-01 00:00", end="2019-01-01 08:00")
    assert len(ax.lines[0].get_xdata()) == 9
    with pytest.raises(ValueError):
        plot_forecast_with_interval(_preds(), "amprion", "SNaive168")
