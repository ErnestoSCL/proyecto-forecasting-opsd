"""Pruebas de src/validation.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validation import (  # noqa: E402
    EMBARGO,
    FOLDS_PATH,
    forecast_origins,
    inner_validation_split,
    load_folds,
    project_folds,
    save_folds,
    split_panel,
    walk_forward_folds,
)

# Mismas horas que el panel del proyecto (build_panel)
INDEX = pd.date_range("2015-01-01", "2020-09-30 23:00", freq="h", tz="UTC")


@pytest.fixture(scope="module")
def folds():
    return project_folds(INDEX)


# --------------------------------------------------------------------------- walk_forward_folds
def test_project_has_12_main_and_7_drift_folds(folds):
    periods = pd.Series([f["period"] for f in folds]).value_counts()
    assert periods["main"] == 12
    assert periods["drift"] == 7
    assert [f["fold"] for f in folds][:2] == ["2019-01", "2019-02"]
    assert folds[12]["fold"] == "2020-03"
    assert folds[-1]["fold"] == "2020-09"


def test_embargo_of_24h_between_train_and_test(folds):
    for f in folds:
        empty_hours = (f["test_start"] - f["train_end"]) / pd.Timedelta(hours=1) - 1
        assert empty_hours == EMBARGO


def test_train_is_expanding_and_never_touches_test(folds):
    assert len({f["train_start"] for f in folds}) == 1  # todos parten del mismo inicio
    ends = [f["train_end"] for f in folds]
    assert ends == sorted(ends)                          # el train crece mes a mes
    for f in folds:
        assert f["train_end"] < f["test_start"]


def test_test_blocks_are_whole_months_of_whole_days(folds):
    jan, feb = folds[0], folds[1]
    assert jan["test_start"] == pd.Timestamp("2019-01-01 00:00", tz="UTC")
    assert jan["test_end"] == pd.Timestamp("2019-01-31 23:00", tz="UTC")
    assert feb["test_end"] == pd.Timestamp("2019-02-28 23:00", tz="UTC")
    for f in folds:
        hours = (f["test_end"] - f["test_start"]) / pd.Timedelta(hours=1) + 1
        assert hours % 24 == 0


def test_test_never_exceeds_available_data():
    short = pd.date_range("2015-01-01", "2019-03-15 23:00", freq="h", tz="UTC")
    fs = walk_forward_folds(short, "2019-01-01", "2019-12-31")
    assert fs[-1]["fold"] == "2019-03"
    assert fs[-1]["test_end"] == pd.Timestamp("2019-03-15 23:00", tz="UTC")


# --------------------------------------------------------------------------- day-ahead
def test_forecast_origins_are_daily_at_midnight(folds):
    jan = folds[0]
    origins = forecast_origins(jan)
    assert len(origins) == 31                       # una emisión por día de enero
    assert (origins.hour == 0).all()                # siempre a las 00:00 UTC
    assert origins[0] == jan["test_start"]
    assert origins[-1] + pd.Timedelta(hours=23) == jan["test_end"]  # la última cubre hasta 23:00


def test_origins_cover_every_test_hour_exactly_once(folds):
    for f in folds:
        origins = forecast_origins(f)
        targets = pd.DatetimeIndex(
            [o + pd.Timedelta(hours=h) for o in origins for h in range(24)]
        )
        expected = pd.date_range(f["test_start"], f["test_end"], freq="h")
        assert targets.equals(expected)


def test_split_panel_drops_embargo(folds):
    jan = folds[0]
    panel = pd.DataFrame({"zone": "DE", "ds": INDEX, "y": 1.0})
    train, test = split_panel(panel, jan)
    assert train["ds"].max() == jan["train_end"]
    assert test["ds"].min() == jan["test_start"]
    assert len(test) == 31 * 24
    embargo = panel[(panel["ds"] > jan["train_end"]) & (panel["ds"] < jan["test_start"])]
    assert len(embargo) == EMBARGO
    assert not embargo["ds"].isin(train["ds"]).any()
    assert not embargo["ds"].isin(test["ds"]).any()


# --------------------------------------------------------------------------- validación interna
def test_inner_validation_is_last_28_days_of_train(folds):
    jan = folds[0]
    train_idx = INDEX[INDEX <= jan["train_end"]]
    fit_idx, val_idx = inner_validation_split(train_idx)
    assert len(val_idx) == 28 * 24                    # 28 días exactos
    assert val_idx.max() == jan["train_end"]          # termina donde termina el train
    assert fit_idx.max() < val_idx.min()              # ajuste antes de validación
    assert len(fit_idx) + len(val_idx) == len(train_idx)  # no se pierde ni se repite ninguna hora


def test_inner_validation_never_touches_test(folds):
    for f in folds:
        train_idx = INDEX[INDEX <= f["train_end"]]
        _, val_idx = inner_validation_split(train_idx)
        assert val_idx.max() < f["test_start"]


def test_inner_validation_days_are_configurable():
    idx = pd.date_range("2019-01-01", periods=24 * 60, freq="h", tz="UTC")
    _, val_idx = inner_validation_split(idx, val_days=7)
    assert len(val_idx) == 7 * 24


# --------------------------------------------------------------------------- guardar y leer
def test_save_and_load_roundtrip(tmp_path, folds):
    """Lo que se guarda es exactamente lo que se lee (fechas, zona horaria y tipos)."""
    path = save_folds(folds, tmp_path / "folds.csv")
    assert load_folds(path) == folds


def test_frozen_folds_file_matches_definition(folds):
    """outputs/folds.csv congelado debe coincidir con la definición del código.

    Si alguien cambia los folds sin avisar al grupo, este test falla (regla 4 del relevo).
    """
    if not FOLDS_PATH.exists():
        pytest.skip("outputs/folds.csv aún no generado")
    assert load_folds() == folds
