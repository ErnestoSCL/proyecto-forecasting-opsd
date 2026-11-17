"""Pruebas de src/data.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_panel, load_raw  # noqa: E402
from src.schema import ZONES  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def panel(raw):
    return build_panel(raw)


# --------------------------------------------------------------------------- load_raw
def test_load_raw_index_is_hourly_utc(raw):
    assert str(raw.index.tz) == "UTC"          # índice en UTC
    assert raw.index.is_monotonic_increasing   # ordenado en el tiempo
    assert not raw.index.duplicated().any()    # ninguna hora repetida
    assert len(raw) == 50401                   # mismas filas que el receipt


# --------------------------------------------------------------------------- build_panel
def test_panel_columns_and_zones(panel):
    assert list(panel.columns) == ["zone", "ds", "y", "tso_forecast"]
    assert set(panel["zone"]) == set(ZONES)


def test_panel_same_hours_for_every_zone(panel):
    assert panel.groupby("zone").size().nunique() == 1  # todas las zonas con las mismas horas
    assert not panel.duplicated(["zone", "ds"]).any()   # sin (zona, hora) repetidas


def test_panel_starts_after_empty_first_row(panel):
    assert panel["ds"].min() == pd.Timestamp("2015-01-01 00:00", tz="UTC")
    assert panel["y"].isna().sum() == 0  # la demanda real no tiene nulos desde ahí


def test_zones_sum_to_national(panel):
    """Las 4 zonas TSO deben sumar el total nacional (DE)."""
    wide = panel.pivot(index="ds", columns="zone", values="y")
    ratio = wide[["50hertz", "amprion", "tennet", "transnetbw"]].sum(axis=1) / wide["DE"]
    assert abs(ratio.median() - 1) < 0.01
