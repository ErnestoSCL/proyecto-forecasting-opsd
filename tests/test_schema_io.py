"""Pruebas de save_predictions y load_predictions (src/schema.py). Responsable: Adrián (A)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.schema import PREDICTION_COLUMNS, load_predictions, save_predictions  # noqa: E402


def _preds(model="SNaive168", zones=("DE", "amprion"), hours=48):
    ds = pd.date_range("2019-01-01", periods=hours, freq="h", tz="UTC")
    frames = []
    for zone in zones:
        y = 1000 + 100 * np.sin(np.arange(hours) * 2 * np.pi / 24)
        frames.append(
            pd.DataFrame(
                {
                    "zone": zone, "ds": ds, "fold": "2019-01", "model": model,
                    "y": y, "y_hat": y + 5,
                    "lower_80": y - 50, "upper_80": y + 50,
                    "lower_95": y - 90, "upper_95": y + 90,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_save_and_load_roundtrip(tmp_path):
    df = _preds()
    path = save_predictions(df, "SNaive168", out_dir=tmp_path)
    assert path.name == "SNaive168.csv"
    back = load_predictions(out_dir=tmp_path)
    assert list(back.columns) == PREDICTION_COLUMNS
    assert str(back["ds"].dt.tz) == "UTC"
    assert back["fold"].iloc[0] == "2019-01"  # texto, no número
    expected = df.sort_values(["zone", "fold", "ds"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(back, expected[PREDICTION_COLUMNS], check_dtype=False,
                                  atol=0.005, rtol=0)  # se guarda con 2 decimales


def test_load_all_or_selected_models(tmp_path):
    save_predictions(_preds("ETS"), "ETS", out_dir=tmp_path)
    save_predictions(_preds("ARIMA"), "ARIMA", out_dir=tmp_path)
    assert set(load_predictions(out_dir=tmp_path)["model"]) == {"ETS", "ARIMA"}
    assert set(load_predictions(["ETS"], out_dir=tmp_path)["model"]) == {"ETS"}
    with pytest.raises(FileNotFoundError):
        load_predictions(["LSTM"], out_dir=tmp_path)


def test_save_rejects_wrong_model_name(tmp_path):
    with pytest.raises(ValueError):
        save_predictions(_preds("ETS"), "ARIMA", out_dir=tmp_path)


def test_save_rejects_unnested_intervals(tmp_path):
    df = _preds()
    df.loc[0, "lower_95"] = df.loc[0, "lower_80"] + 1  # el 95 % queda dentro del 80 %
    with pytest.raises(ValueError):
        save_predictions(df, "SNaive168", out_dir=tmp_path)


def test_save_rejects_duplicates_nans_and_naive_dates(tmp_path):
    dup = pd.concat([_preds(), _preds().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        save_predictions(dup, "SNaive168", out_dir=tmp_path)

    nan = _preds()
    nan.loc[3, "y_hat"] = np.nan
    with pytest.raises(ValueError):
        save_predictions(nan, "SNaive168", out_dir=tmp_path)

    naive = _preds()
    naive["ds"] = naive["ds"].dt.tz_localize(None)  # sin zona horaria
    with pytest.raises(ValueError):
        save_predictions(naive, "SNaive168", out_dir=tmp_path)


def test_load_fails_clearly_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictions(out_dir=tmp_path)
