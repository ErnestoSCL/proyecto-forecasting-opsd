"""Pruebas de src/models_stats.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models_stats import (  # noqa: E402
    entsoe_benchmark,
    make_predictions,
    recent_residuals,
    save_train_times,
)
from src.schema import PREDICTION_COLUMNS, validate_predictions  # noqa: E402

DS = pd.date_range("2018-01-01", "2019-01-31 23:00", freq="h", tz="UTC")
FOLD = {"fold": "2019-01", "train_start": DS[0],
        "train_end": pd.Timestamp("2018-12-30 23:00", tz="UTC"),
        "test_start": pd.Timestamp("2019-01-01 00:00", tz="UTC"),
        "test_end": pd.Timestamp("2019-01-31 23:00", tz="UTC")}


def _zone_panel(bias=100.0, seed=42):
    rng = np.random.default_rng(seed)
    y = 1000 + 200 * np.sin(np.arange(len(DS)) * 2 * np.pi / 24)
    forecast = y - bias + rng.normal(0, 50, len(DS))  # el operador subestima en `bias` MW
    return pd.DataFrame({"zone": "DE", "ds": DS, "y": y, "tso_forecast": forecast})


def test_recent_residuals_window_and_nans():
    r = pd.Series(np.arange(24 * 10, dtype=float), index=DS[: 24 * 10])
    r.iloc[5] = np.nan
    end = DS[24 * 10 - 1]
    assert len(recent_residuals(r, end)) == 24 * 10 - 1          # toda la historia, sin el NaN
    assert len(recent_residuals(r, end, days=2)) == 48           # solo los últimos 2 días
    assert recent_residuals(r, DS[100]).index.max() == DS[100]   # nunca pasa de `end`


def test_entsoe_benchmark_follows_contract():
    preds = entsoe_benchmark(_zone_panel(), FOLD)
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert validate_predictions(preds)
    assert len(preds) == 31 * 24
    assert (preds["model"] == "ENTSOE").all() and (preds["fold"] == "2019-01").all()


def test_entsoe_benchmark_band_corrects_the_bias():
    """Si el operador subestima 100 MW en train, la banda se corre hacia arriba ≈ 100 MW."""
    preds = entsoe_benchmark(_zone_panel(bias=100.0), FOLD)
    center = ((preds["lower_95"] + preds["upper_95"]) / 2 - preds["y_hat"]).mean()
    assert center == pytest.approx(100, abs=10)


def test_entsoe_benchmark_uses_only_train_residuals():
    """Cambiar los errores del test no altera la banda (los residuos vienen solo del train)."""
    a = _zone_panel()
    b = a.copy()
    in_test = b["ds"] >= FOLD["test_start"]
    b.loc[in_test, "y"] += 5000  # el test cambia muchísimo
    pa, pb = entsoe_benchmark(a, FOLD), entsoe_benchmark(b, FOLD)
    assert np.allclose(pa["upper_95"] - pa["y_hat"], pb["upper_95"] - pb["y_hat"])


def test_make_predictions_is_utc_and_ordered():
    test = pd.DataFrame({"ds": DS[:3], "y": [1.0, 2.0, 3.0]})
    band = pd.DataFrame({"lower_80": [0, 1, 2], "upper_80": [2, 3, 4],
                         "lower_95": [-1, 0, 1], "upper_95": [3, 4, 5]})
    out = make_predictions(test, [1, 2, 3], band, "DE", "2019-01", "X")
    assert str(out["ds"].dt.tz) == "UTC"
    assert list(out.columns) == PREDICTION_COLUMNS


def test_save_train_times_replaces_only_same_model(tmp_path):
    path = tmp_path / "train_times.csv"
    save_train_times([{"model": "A", "zone": "DE", "fold": "2019-01", "seconds": 1.0}], path)
    save_train_times([{"model": "B", "zone": "DE", "fold": "2019-01", "seconds": 2.0}], path)
    save_train_times([{"model": "A", "zone": "DE", "fold": "2019-01", "seconds": 9.0}], path)
    df = pd.read_csv(path)
    assert set(df["model"]) == {"A", "B"}
    assert df.loc[df["model"] == "A", "seconds"].tolist() == [9.0]
