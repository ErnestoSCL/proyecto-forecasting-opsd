"""Pruebas de src/data.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import (  # noqa: E402
    _max_null_run,
    covariate_availability,
    build_panel,
    data_contract,
    impute_causal,
    impute_panel,
    load_raw,
)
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


# --------------------------------------------------------------------------- impute_causal
def _toy(values):
    ds = pd.date_range("2019-01-01", periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"zone": "DE", "ds": ds, "y": values, "tso_forecast": values})


def test_impute_is_forward_fill_not_interpolation():
    s = pd.Series([1.0, 2.0, np.nan, np.nan, 10.0])
    assert impute_causal(s).tolist() == [1.0, 2.0, 2.0, 2.0, 10.0]  # interpolar daría 4.67 y 7.33


def test_impute_respects_limit():
    s = pd.Series([5.0] + [np.nan] * 30)
    out = impute_causal(s, limit=24)
    assert out.iloc[1:25].eq(5.0).all()   # 24 h rellenadas
    assert out.iloc[25:].isna().all()     # el resto sigue vacío sin fill_value


def test_impute_is_causal():
    """Cambiar el futuro no altera lo imputado en el pasado."""
    base = np.arange(100, dtype=float)
    base[40:45] = np.nan
    a, b = _toy(base.copy()), _toy(base.copy())
    b.loc[80:, "y"] = 1e6  # el futuro cambia
    ia = impute_panel(a, train_end="2019-01-03 23:00")
    ib = impute_panel(b, train_end="2019-01-03 23:00")
    assert np.allclose(ia["y"].iloc[:80], ib["y"].iloc[:80])
    assert ia["y_imputed"].sum() == 5


def test_impute_panel_uses_only_train_median():
    values = np.r_[np.full(30, 10.0), np.full(30, np.nan), np.full(40, 1000.0)]
    df = _toy(values)
    out = impute_panel(df, train_end=df["ds"].iloc[29], limit=24)
    # 24 h de forward-fill con 10 y 6 h con la mediana del train (10); nunca 1000 (futuro)
    assert (out["y"].iloc[30:60] == 10).all()


def test_impute_seasonal_lag_keeps_daily_shape():
    values = np.tile(np.arange(24, dtype=float), 5)
    values[48:72] = np.nan  # falta el tercer día completo
    out = impute_causal(pd.Series(values), seasonal_lag=24)
    assert np.allclose(out.iloc[48:72], np.arange(24))


def test_impute_does_not_mutate_input():
    s = pd.Series([1.0, np.nan, 3.0])
    impute_causal(s, fill_value=0)
    assert s.isna().sum() == 1


def test_impute_panel_leaves_no_nulls_in_real_data(panel):
    out = impute_panel(panel, train_end="2018-12-30 23:00")
    assert out[["y", "tso_forecast"]].isna().sum().sum() == 0
    assert out["tso_forecast_imputed"].sum() == 24 * 2  # el día faltante en TransnetBW y DE


# --------------------------------------------------------------------------- matriz de disponibilidad
def test_availability_matrix_covers_all_columns_once(raw):
    """Cada columna del CSV (salvo el timestamp local) cae en exactamente un grupo."""
    import re

    from src.data import AVAILABILITY_RULES

    cols = [c for c in raw.columns if c != "cet_cest_timestamp"]
    for c in cols:
        hits = [g for g, pat, *_ in AVAILABILITY_RULES if pat and re.search(pat, c)]
        assert len(hits) == 1, (c, hits)


def test_availability_matrix_evidence(raw):
    m = covariate_availability(raw).set_index("grupo")
    lu = m.loc["Precio day-ahead y columnas DE_LU_*"]
    assert lu["cobertura_max_pct"] < 35
    assert lu["desde"] >= pd.Timestamp("2018-09-30", tz="UTC")
    cap = m.loc["Capacidad instalada y perfiles"]
    assert cap["hasta"] < pd.Timestamp("2020-01-01", tz="UTC")
    fc = m.loc["Pronóstico del operador (*_load_forecast_*)"]
    assert fc["n_columnas"] == 5 and fc["se_conoce_al_pronosticar"] == "Sí"
    assert m.loc["Demanda real contemporánea (*_load_actual_*)", "n_columnas"] == 5
