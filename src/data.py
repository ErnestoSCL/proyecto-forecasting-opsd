"""Carga y contrato de datos. Responsable: Adrián (A) (etapa 1)."""

import re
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


# Matriz de disponibilidad (sección 4 de PROYECTO.md). Cada grupo: patrón de columnas (regex,
# o None si la variable se deriva), si se conoce al momento de pronosticar, uso y motivo.
AVAILABILITY_RULES = [
    ("Calendario (hora, día, mes)", None, "Sí", "Feature",
     "Se deriva de la fecha; se conoce siempre"),
    ("Feriados alemanes", None, "Sí", "Feature",
     "Calendario oficial (librería holidays)"),
    ("Pronóstico del operador (*_load_forecast_*)", r"^DE_(?!LU_).*load_forecast", "Sí",
     "Exógena y benchmark", "Se publica el día anterior: disponible ex-ante, no es oracle"),
    ("Rezagos de la demanda (>= 24 h)", None, "Sí", "Feature",
     "Valores ya observados al emitir el pronóstico"),
    ("Demanda real contemporánea (*_load_actual_*)", r"^DE_(?!LU_).*load_actual", "No",
     "Objetivo (prohibida como feature)", "Es lo que se pronostica"),
    ("Generación solar y eólica observada", r"^DE_(?!LU_).*generation_actual", "No",
     "Excluida", "Se observa después del hecho: usarla sería un escenario oracle"),
    ("Capacidad instalada y perfiles", r"^DE_(?!LU_).*(capacity|profile)", "Solo hasta 2019",
     "Excluida", "La serie se corta el 2019-12-30 y no cubre el drift 2020"),
    ("Precio day-ahead y columnas DE_LU_*", r"^DE_LU_", "Solo desde oct-2018",
     "Excluida", "Menos del 35 % de cobertura; no cubre el train desde 2015"),
]


def covariate_availability(df=None):
    """Matriz de disponibilidad de covariables con su evidencia en los datos.

    Una fila por grupo de variables: si se conoce al pronosticar, su uso en el proyecto, el
    motivo, cuántas columnas del CSV caen en el grupo, su cobertura (% de horas no nulas,
    mínimo y máximo dentro del grupo) y el rango de fechas con datos. Las variables derivadas
    (calendario, feriados, rezagos) no tienen columnas propias.
    """
    df = load_raw() if df is None else df
    rows = []
    for group, pattern, known, use, reason in AVAILABILITY_RULES:
        row = {"grupo": group, "se_conoce_al_pronosticar": known, "uso": use, "motivo": reason}
        cols = [] if pattern is None else [c for c in df.columns if re.search(pattern, c)]
        if cols:
            cov = 100 * df[cols].notna().mean()
            row.update(
                n_columnas=len(cols),
                cobertura_min_pct=round(cov.min(), 1),
                cobertura_max_pct=round(cov.max(), 1),
                desde=min(df[c].first_valid_index() for c in cols),
                hasta=max(df[c].last_valid_index() for c in cols),
            )
        else:
            row.update(n_columnas=0, cobertura_min_pct=None, cobertura_max_pct=None,
                       desde=None, hasta=None)
        rows.append(row)
    return pd.DataFrame(rows)


def impute_causal(series, limit=24, fill_value=None, seasonal_lag=None):
    """Forward-fill causal con límite; el respaldo usa solo estadísticos de train del fold.

    Orden de relleno:

    1. ``seasonal_lag`` (opcional, desactivado por defecto): copia el valor de la misma hora
       ``seasonal_lag`` horas antes (p. ej. 168 = misma hora de la semana anterior).
    2. Forward-fill: repite el último valor conocido, como máximo ``limit`` horas seguidas.
    3. ``fill_value`` para lo que quede. Debe ser un estadístico del **train del fold**
       (p. ej. su mediana). Calcularlo con toda la serie filtra información del futuro.

    Nunca usa valores posteriores al hueco. ``series`` debe estar ordenada en el tiempo y sin
    horas faltantes en la rejilla. No modifica la serie original.
    """
    s = series.copy()
    if seasonal_lag:
        s = s.fillna(s.shift(seasonal_lag))  # shift(k) mira k posiciones hacia atrás
    s = s.ffill(limit=limit)
    if fill_value is not None:
        s = s.fillna(fill_value)
    return s


def impute_panel(panel, train_end, columns=("y", "tso_forecast"), limit=24, seasonal_lag=None):
    """Aplica ``impute_causal`` a cada zona con la mediana de su train (``ds <= train_end``).

    Es la forma recomendada de imputar dentro de un fold: calcula el respaldo solo con el
    pasado. Agrega ``<col>_imputed`` (True/False) para saber qué valores no son observados.
    No modifica el panel original.
    """
    train_end = pd.Timestamp(train_end)
    if train_end.tzinfo is None:
        train_end = train_end.tz_localize("UTC")
    out = panel.sort_values(["zone", "ds"]).copy()

    for col in columns:
        out[f"{col}_imputed"] = out[col].isna()
        filled = []
        for _, g in out.groupby("zone", sort=False):
            median_train = g.loc[g["ds"] <= train_end, col].median()
            filled.append(
                impute_causal(g[col], limit=limit, fill_value=median_train, seasonal_lag=seasonal_lag)
            )
        out[col] = pd.concat(filled)
    return out
