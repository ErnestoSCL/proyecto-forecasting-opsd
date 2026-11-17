"""Pruebas de src/validation.py: folds walk-forward, embargo y validación interna. Responsable: Adrián (A)."""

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

INDEX = pd.date_range("2015-01-01", "2020-09-30 23:00", freq="h", tz="UTC")


@pytest.fixture(scope="module")
def folds():
    return project_folds(INDEX)


def test_project_has_12_main_and_7_drift_folds(folds):
    periods = pd.Series([f["period"] for f in folds]).value_counts()
    assert periods["main"] == 12 and periods["drift"] == 7
    assert [f["fold"] for f in folds][:2] == ["2019-01", "2019-02"]
    assert folds[-1]["fold"] == "2020-09"


def test_embargo_of_24h_between_train_and_test(folds):
    for f in folds:
        gap_hours = (f["test_start"] - f["train_end"]) / pd.Timedelta(hours=1)
        assert gap_hours == EMBARGO + 1  # 24 h vacías entre el último dato de train y el primero de test


def test_train_is_expanding_and_never_overlaps_test(folds):
    starts = {f["train_start"] for f in folds}
    assert len(starts) == 1  # todos parten del mismo inicio
    ends = [f["train_end"] for f in folds]
    assert ends == sorted(ends)  # el train crece
    for f in folds:
        assert f["train_end"] < f["test_start"]


def test_test_blocks_cover_whole_days_of_a_month(folds):
    jan = folds[0]
    assert jan["test_start"] == pd.Timestamp("2019-01-01 00:00", tz="UTC")
    assert jan["test_end"] == pd.Timestamp("2019-01-31 23:00", tz="UTC")
    feb = folds[1]
    assert feb["test_end"] == pd.Timestamp("2019-02-28 23:00", tz="UTC")
    for f in folds:
        hours = (f["test_end"] - f["test_start"]) / pd.Timedelta(hours=1) + 1
        assert hours % 24 == 0


def test_test_never_exceeds_available_data():
    short = pd.date_range("2015-01-01", "2019-03-15 23:00", freq="h", tz="UTC")
    fs = walk_forward_folds(short, "2019-01-01", "2019-12-31")
    assert fs[-1]["fold"] == "2019-03"
    assert fs[-1]["test_end"] == pd.Timestamp("2019-03-15 23:00", tz="UTC")


def test_forecast_origins_are_daily_at_midnight(folds):
    origins = forecast_origins(folds[0])
    assert len(origins) == 31
    assert (origins.hour == 0).all()
    assert origins[-1] + pd.Timedelta(hours=23) == folds[0]["test_end"]


def test_split_panel_drops_embargo(folds):
    panel = pd.DataFrame({"zone": "DE", "ds": INDEX, "y": 1.0})
    train, test = split_panel(panel, folds[0])
    assert train["ds"].max() == folds[0]["train_end"]
    assert test["ds"].min() == folds[0]["test_start"]
    assert len(test) == 31 * 24


def test_inner_validation_uses_last_28_days_of_train(folds):
    train_idx = INDEX[INDEX <= folds[0]["train_end"]]
    fit_idx, val_idx = inner_validation_split(train_idx)
    assert len(val_idx) == 28 * 24
    assert fit_idx.max() < val_idx.min()
    assert val_idx.max() == folds[0]["train_end"]
    assert val_idx.max() < folds[0]["test_start"]  # nunca toca el test


def test_save_and_load_roundtrip(tmp_path, folds):
    path = save_folds(folds, tmp_path / "folds.csv")
    loaded = load_folds(path)
    assert len(loaded) == len(folds)
    for a, b in zip(folds, loaded):
        assert a == b


def test_frozen_folds_file_matches_definition(folds):
    """outputs/folds.csv congelado debe coincidir con la definición actual."""
    if not FOLDS_PATH.exists():
        pytest.skip("outputs/folds.csv aún no generado")
    assert load_folds() == folds
