"""Pruebas de src/data.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import _max_null_run, build_panel, data_contract, load_raw  # noqa: E402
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


# --------------------------------------------------------------------------- data_contract
def test_contract_grid_is_complete(raw):
    s = data_contract(raw)["summary"]
    assert s["rows"] == s["expected_hours"] == 50401
    assert s["duplicated_timestamps"] == 0
    assert s["missing_hours"] == 0
    assert s["irregular_steps"] == 0


def test_contract_finds_full_day_without_tso_forecast(raw):
    """Hallazgo documentado: 24 h seguidas sin pronóstico del operador (2018-09-24, hora local)."""
    nulls = data_contract(raw)["nulls"]
    for col in ["DE_load_forecast_entsoe_transparency",
                "DE_transnetbw_load_forecast_entsoe_transparency"]:
        assert nulls.loc[col, "nulls"] == 25
        assert nulls.loc[col, "max_consecutive"] == 24
    assert nulls.loc["DE_load_actual_entsoe_transparency", "nulls"] == 1  # solo la primera fila


def test_contract_detects_duplicates_and_gaps():
    """Con datos sucios a propósito, el contrato debe detectar los problemas."""
    idx = pd.DatetimeIndex(
        ["2019-01-01 00:00", "2019-01-01 01:00", "2019-01-01 01:00", "2019-01-01 04:00"], tz="UTC"
    )
    df = pd.DataFrame({"a": [1.0, None, None, 2.0]}, index=idx)
    s = data_contract(df, columns=["a"])["summary"]
    assert s["duplicated_timestamps"] == 1
    assert s["missing_hours"] == 2  # faltan 02:00 y 03:00


def test_max_null_run():
    assert _max_null_run(pd.Series([1, None, None, None, 2, None])) == 3
    assert _max_null_run(pd.Series([1, 2, 3])) == 0
