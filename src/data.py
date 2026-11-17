"""Carga y contrato de datos. Responsable: Adrián (A) (etapa 1)."""

from pathlib import Path

import pandas as pd

from .schema import TARGET_COLUMNS, TSO_FORECAST_COLUMNS, ZONES

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "germany_energy.csv"

# La primera fila (2014-12-31 23:00 UTC) viene vacía en las 10 series del proyecto,
# así que el panel empieza en la hora siguiente.
PANEL_START = "2015-01-01 00:00"


def load_raw(path=DATA_PATH):
    """Lee el CSV y usa ``ds_utc`` como índice horario UTC (nunca CET/CEST).

    La hora UTC nunca se repite ni salta. La hora alemana (CET/CEST) sí: en marzo pierde
    una hora y en octubre repite una por el horario de verano.
    """
    df = pd.read_csv(path)
    df["ds_utc"] = pd.to_datetime(df["ds_utc"], utc=True)  # texto -> fecha con zona UTC
    df = df.set_index("ds_utc").sort_index()                # la fecha pasa a ser el índice
    df.index.name = "ds"
    return df


def build_panel(df=None, zones=ZONES, start=PANEL_START):
    """Devuelve formato long ``zone, ds, y, tso_forecast`` para las zonas de ``schema.ZONES``.

    * ``y``: demanda real de la zona (lo que queremos pronosticar), en MW.
    * ``tso_forecast``: pronóstico day-ahead publicado por el operador, en MW.

    Si ``df`` es ``None``, carga el CSV con ``load_raw()``.
    """
    df = load_raw() if df is None else df
    if start is not None:
        df = df.loc[pd.Timestamp(start, tz="UTC"):]

    parts = []
    for zone in zones:
        parts.append(
            pd.DataFrame(
                {
                    "zone": zone,
                    "ds": df.index,
                    "y": df[TARGET_COLUMNS[zone]].to_numpy(dtype=float),
                    "tso_forecast": df[TSO_FORECAST_COLUMNS[zone]].to_numpy(dtype=float),
                }
            )
        )
    panel = pd.concat(parts, ignore_index=True)  # apila las 5 zonas una debajo de otra
    return panel.sort_values(["zone", "ds"], ignore_index=True)


def _max_null_run(s):
    """Longitud de la racha más larga de nulos consecutivos de una serie."""
    longest = current = 0
    for is_null in s.isna():
        current = current + 1 if is_null else 0
        longest = max(longest, current)
    return longest


def data_contract(df=None, columns=None):
    """Reporta filas, rango temporal, nulos por columna, duplicados y gaps de la rejilla.

    Devuelve un dict con dos partes:

    * ``summary``: filas, columnas, rango UTC, horas esperadas en una rejilla horaria completa,
      timestamps duplicados, horas faltantes y saltos distintos de 1 hora.
    * ``nulls``: tabla por columna con nulos, porcentaje, racha más larga de nulos seguidos y
      primer y último timestamp nulo. Por defecto revisa las 10 columnas del proyecto
      (demanda real y pronóstico del operador de las 5 zonas).
    """
    df = load_raw() if df is None else df
    columns = columns or [*TARGET_COLUMNS.values(), *TSO_FORECAST_COLUMNS.values()]
    idx = df.index

    expected = pd.date_range(idx.min(), idx.max(), freq="h", tz="UTC")  # rejilla ideal
    steps = idx.to_series().diff().dropna()                             # distancia entre filas

    summary = {
        "rows": len(df),
        "columns": df.shape[1],
        "start_utc": idx.min(),
        "end_utc": idx.max(),
        "expected_hours": len(expected),
        "duplicated_timestamps": int(idx.duplicated().sum()),
        "missing_hours": len(expected.difference(idx)),
        "irregular_steps": int((steps != pd.Timedelta(hours=1)).sum()),
    }

    rows = []
    for col in columns:
        s = df[col]
        null_ts = s.index[s.isna()]
        rows.append(
            {
                "column": col,
                "nulls": int(s.isna().sum()),
                "null_pct": round(100 * s.isna().mean(), 4),
                "max_consecutive": _max_null_run(s),
                "first_null": null_ts.min() if len(null_ts) else pd.NaT,
                "last_null": null_ts.max() if len(null_ts) else pd.NaT,
            }
        )
    return {"summary": summary, "nulls": pd.DataFrame(rows).set_index("column")}


def impute_causal(series, limit=24, fill_value=None):
    """Forward-fill causal con límite; el respaldo usa solo estadísticos de train del fold."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")
