"""Carga y contrato de datos. Responsable: Adrián (A) (etapa 1).

Reglas que garantiza este módulo:

* El índice temporal es ``ds_utc`` (UTC, rejilla horaria). ``cet_cest_timestamp`` no se usa
  para modelar: duplica y salta horas por el horario de verano. La hora local se deriva de UTC
  con ``to_local_time()``.
* La imputación es causal: forward-fill (solo mira hacia atrás) y, como respaldo, un estadístico
  calculado con el train del fold. Nunca interpolación bilateral.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import TARGET_COLUMNS, TSO_FORECAST_COLUMNS, ZONES

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "germany_energy.csv"
LOCAL_TZ = "Europe/Berlin"
# La primera fila (2014-12-31 23:00 UTC) viene vacía en las 10 series del proyecto.
PANEL_START = "2015-01-01 00:00"


# --------------------------------------------------------------------------- carga
def load_raw(path=DATA_PATH):
    """Lee el CSV y usa ``ds_utc`` como índice horario UTC (nunca CET/CEST)."""
    df = pd.read_csv(path)
    df["ds_utc"] = pd.to_datetime(df["ds_utc"], utc=True)
    df = df.set_index("ds_utc").sort_index()
    df.index.name = "ds"
    return df


def build_panel(df=None, zones=ZONES, start=PANEL_START, end=None):
    """Devuelve formato long ``zone, ds, y, tso_forecast`` para las zonas de ``schema.ZONES``.

    ``y`` es la demanda real (objetivo) y ``tso_forecast`` el pronóstico day-ahead del operador.
    La rejilla horaria se reindexa completa: si faltara una hora, aparecería como NaN en vez de
    desaparecer en silencio.
    """
    df = load_raw() if df is None else df
    grid = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC", name="ds")
    df = df.reindex(grid)
    if start is not None:
        df = df.loc[pd.Timestamp(start, tz="UTC"):]
    if end is not None:
        df = df.loc[: pd.Timestamp(end, tz="UTC")]

    parts = [
        pd.DataFrame(
            {
                "zone": zone,
                "ds": df.index,
                "y": df[TARGET_COLUMNS[zone]].to_numpy(dtype=float),
                "tso_forecast": df[TSO_FORECAST_COLUMNS[zone]].to_numpy(dtype=float),
            }
        )
        for zone in zones
    ]
    panel = pd.concat(parts, ignore_index=True)
    return panel.sort_values(["zone", "ds"], ignore_index=True)


def to_local_time(ds):
    """Convierte timestamps UTC a hora local alemana (para hora del día, día y feriados)."""
    if isinstance(ds, pd.Series):
        return ds.dt.tz_convert(LOCAL_TZ)
    return ds.tz_convert(LOCAL_TZ)


# --------------------------------------------------------------------------- contrato
def _max_null_run(s):
    """Longitud de la racha más larga de nulos consecutivos."""
    isna = s.isna().to_numpy().astype(int)
    if not isna.any():
        return 0
    edges = np.diff(np.concatenate([[0], isna, [0]]))
    return int((np.where(edges == -1)[0] - np.where(edges == 1)[0]).max())


def data_contract(df=None, columns=None):
    """Reporta filas, rango temporal, nulos por columna, duplicados y gaps de la rejilla.

    Devuelve un dict con:

    * ``summary``: dict con filas, columnas, rango UTC, horas esperadas, timestamps duplicados,
      horas faltantes en la rejilla y pasos distintos de 1 h.
    * ``nulls``: DataFrame por columna con nulos, porcentaje, racha más larga y primer y último
      timestamp nulo. Por defecto cubre las 10 columnas del proyecto (objetivo y pronóstico TSO).
    """
    df = load_raw() if df is None else df
    columns = columns or [*TARGET_COLUMNS.values(), *TSO_FORECAST_COLUMNS.values()]
    idx = df.index
    expected = pd.date_range(idx.min(), idx.max(), freq="h", tz="UTC")
    step_seconds = idx.to_series().diff().dropna().dt.total_seconds()

    summary = {
        "rows": len(df),
        "columns": df.shape[1],
        "start_utc": idx.min(),
        "end_utc": idx.max(),
        "expected_hours": len(expected),
        "duplicated_timestamps": int(idx.duplicated().sum()),
        "missing_hours": int(len(expected.difference(idx))),
        "irregular_steps": int((step_seconds != 3600).sum()),
    }

    rows = []
    for col in columns:
        s = df[col]
        null_idx = s.index[s.isna()]
        rows.append(
            {
                "column": col,
                "nulls": int(s.isna().sum()),
                "null_pct": round(100 * s.isna().mean(), 4),
                "max_consecutive": _max_null_run(s),
                "first_null": null_idx.min() if len(null_idx) else pd.NaT,
                "last_null": null_idx.max() if len(null_idx) else pd.NaT,
            }
        )
    return {"summary": summary, "nulls": pd.DataFrame(rows).set_index("column")}


def covariate_availability(df=None):
    """Cobertura observada de cada columna: % no nulo y primer y último dato válido.

    Es la evidencia empírica de la matriz de disponibilidad (sección 4 de ``PROYECTO.md``).
    Que una columna tenga datos no la vuelve usable: además debe conocerse antes de pronosticar.
    """
    df = load_raw() if df is None else df
    cols = [c for c in df.columns if c != "cet_cest_timestamp"]
    out = pd.DataFrame(
        {
            "coverage_pct": (100 * df[cols].notna().mean()).round(2),
            "first_valid": [df[c].first_valid_index() for c in cols],
            "last_valid": [df[c].last_valid_index() for c in cols],
        },
        index=cols,
    )
    return out.sort_values("coverage_pct", ascending=False)


# --------------------------------------------------------------------------- imputación
def impute_causal(series, limit=24, fill_value=None, seasonal_lag=None):
    """Forward-fill causal con límite; el respaldo usa solo estadísticos de train del fold.

    Orden de relleno:

    1. ``seasonal_lag`` (opcional, p. ej. 168): valor de la misma hora ``seasonal_lag`` horas
       antes. Sigue siendo causal y conserva la forma diaria si falta un día completo.
    2. Forward-fill con un máximo de ``limit`` horas consecutivas.
    3. ``fill_value`` para lo que quede. Debe ser un estadístico del **train del fold**
       (por ejemplo, su mediana); calcularlo con toda la serie filtra información del futuro.

    ``series`` debe estar ordenada en el tiempo y sobre una rejilla horaria completa.
    """
    s = series.copy()
    if seasonal_lag:
        s = s.fillna(s.shift(seasonal_lag))
    s = s.ffill(limit=limit)
    if fill_value is not None:
        s = s.fillna(fill_value)
    return s


def impute_panel(panel, train_end, columns=("y", "tso_forecast"), limit=24, seasonal_lag=None):
    """Aplica ``impute_causal`` por zona usando la mediana del train (``ds <= train_end``).

    Agrega ``<col>_imputed`` (bool) para saber qué valores no son observados.
    No modifica el DataFrame de entrada.
    """
    train_end = pd.Timestamp(train_end)
    if train_end.tzinfo is None:
        train_end = train_end.tz_localize("UTC")
    out = panel.sort_values(["zone", "ds"]).copy()

    for col in columns:
        out[f"{col}_imputed"] = out[col].isna()
        pieces = []
        for _, g in out.groupby("zone", sort=False):
            median_train = g.loc[g["ds"] <= train_end, col].median()
            filled = impute_causal(
                g[col], limit=limit, fill_value=median_train, seasonal_lag=seasonal_lag
            )
            pieces.append(filled)
        out[col] = pd.concat(pieces)
    return out
