"""Pruebas de src/validation.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validation import EMBARGO, project_folds, walk_forward_folds  # noqa: E402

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
