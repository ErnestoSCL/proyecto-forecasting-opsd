"""Pruebas de src/data.py: carga, panel, contrato e imputación causal. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    build_panel,
    covariate_availability,
    data_contract,
    impute_causal,
    impute_panel,
    load_raw,
    to_local_time,
)
from src.schema import ZONES  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def panel(raw):
    return build_panel(raw)


# --------------------------------------------------------------------------- carga y panel
def test_load_raw_index_is_hourly_utc(raw):
    assert str(raw.index.tz) == "UTC"
    assert raw.index.is_monotonic_increasing
    assert not raw.index.duplicated().any()
    assert len(raw) == 50401


def test_panel_shape_and_columns(panel):
    assert list(panel.columns) == ["zone", "ds", "y", "tso_forecast"]
    assert set(panel["zone"]) == set(ZONES)
    assert panel.groupby("zone").size().nunique() == 1  # misma rejilla en todas las zonas
    assert panel["ds"].min() == pd.Timestamp("2015-01-01 00:00", tz="UTC")
    assert not panel.duplicated(["zone", "ds"]).any()


def test_target_has_no_nulls_after_panel_start(panel):
    assert panel["y"].isna().sum() == 0


def test_zones_sum_to_national(panel):
    wide = panel.pivot(index="ds", columns="zone", values="y")
    ratio = wide[["50hertz", "amprion", "tennet", "transnetbw"]].sum(axis=1) / wide["DE"]
    assert abs(ratio.median() - 1) < 0.01


def test_local_time_handles_dst():
    ds = pd.Series(pd.date_range("2019-03-31 00:00", periods=3, freq="h", tz="UTC"))
    assert to_local_time(ds).dt.hour.tolist() == [1, 3, 4]  # Berlín salta de 02:00 a 03:00


# --------------------------------------------------------------------------- contrato
def test_contract_grid_is_complete(raw):
    c = data_contract(raw)
    assert c["summary"]["duplicated_timestamps"] == 0
    assert c["summary"]["missing_hours"] == 0
    assert c["summary"]["irregular_steps"] == 0
    # Hallazgo documentado: un día completo sin pronóstico TSO (2018-09-24 local)
    assert c["nulls"].loc["DE_load_forecast_entsoe_transparency", "max_consecutive"] == 24


def test_covariate_availability_flags_short_columns(raw):
    av = covariate_availability(raw)
    assert av.loc["DE_LU_price_day_ahead", "coverage_pct"] < 35
    assert av.loc["DE_load_actual_entsoe_transparency", "coverage_pct"] > 99.9


# --------------------------------------------------------------------------- imputación
def _toy(values):
    ds = pd.date_range("2019-01-01", periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"zone": "DE", "ds": ds, "y": values, "tso_forecast": values})


def test_impute_is_forward_fill_not_interpolation():
    s = pd.Series([1.0, 2.0, np.nan, np.nan, 10.0])
    assert impute_causal(s).tolist() == [1.0, 2.0, 2.0, 2.0, 10.0]  # interpolar daría 4.67, 7.33


def test_impute_is_causal():
    """Cambiar el futuro no altera lo imputado en el pasado."""
    base = np.arange(100, dtype=float)
    base[40:45] = np.nan
    a, b = _toy(base.copy()), _toy(base.copy())
    b.loc[80:, "y"] = 1e6
    ia = impute_panel(a, train_end="2019-01-03 23:00")
    ib = impute_panel(b, train_end="2019-01-03 23:00")
    assert np.allclose(ia["y"].iloc[:80], ib["y"].iloc[:80])
    assert ia["y_imputed"].sum() == 5


def test_impute_respects_limit_and_uses_train_median():
    values = np.r_[np.full(30, 10.0), np.full(30, np.nan), np.full(40, 1000.0)]
    df = _toy(values)
    out = impute_panel(df, train_end=df["ds"].iloc[29], limit=24)
    # 24 h de forward-fill con 10 y 6 h con la mediana del train (10); nunca 1000 (futuro)
    assert (out["y"].iloc[30:60] == 10).all()


def test_impute_seasonal_lag_keeps_daily_shape():
    values = np.tile(np.arange(24, dtype=float), 10)
    values[48:72] = np.nan  # falta el tercer día completo
    out = impute_causal(pd.Series(values), seasonal_lag=24)
    assert np.allclose(out.iloc[48:72], np.arange(24))


def test_impute_does_not_mutate_input():
    df = _toy(np.r_[1.0, np.nan, 3.0])
    impute_panel(df, train_end=df["ds"].iloc[0])
    assert df["y"].isna().sum() == 1
