"""Baselines y modelos estadísticos con intervalos. Responsable: Adrián (A) (etapa 1)."""

from pathlib import Path

import numpy as np
import pandas as pd

from .intervals import empirical_interval
from .schema import PREDICTION_COLUMNS

TRAIN_TIMES_PATH = Path(__file__).resolve().parents[1] / "outputs" / "train_times.csv"
TRAIN_TIMES_COLUMNS = ["model", "zone", "fold", "seconds"]


# --------------------------------------------------------------------------- auxiliares comunes
def recent_residuals(residuals, end, days=None):
    """Residuos (Serie indexada por ``ds``) hasta ``end`` inclusive, opcionalmente solo los últimos ``days`` días.

    ``days=None`` usa toda la historia disponible. Los NaN se descartan (no son errores observados).
    """
    r = residuals.loc[:end].dropna()
    if days is not None:
        r = r.loc[end - pd.Timedelta(days=days) + pd.Timedelta(hours=1):]
    return r


def make_predictions(test, y_hat, band, zone, fold, model):
    """Arma un DataFrame con las columnas del contrato (``schema.PREDICTION_COLUMNS``).

    * ``test``: filas del panel en el test (columnas ``ds`` e ``y``), en orden temporal.
    * ``y_hat``: pronóstico puntual alineado con ``test``.
    * ``band``: DataFrame con ``lower_80, upper_80, lower_95, upper_95`` alineado con ``test``.
    """
    out = pd.DataFrame({
        "zone": zone,
        "ds": test["ds"].to_numpy(),
        "fold": fold,
        "model": model,
        "y": test["y"].to_numpy(dtype=float),
        "y_hat": np.asarray(y_hat, dtype=float),
    })
    for col in ["lower_80", "upper_80", "lower_95", "upper_95"]:
        out[col] = np.asarray(band[col], dtype=float)
    out["ds"] = pd.to_datetime(out["ds"], utc=True)
    return out[PREDICTION_COLUMNS]


def save_train_times(times, path=TRAIN_TIMES_PATH):
    """Guarda tiempos de entrenamiento en ``outputs/train_times.csv`` (``model, zone, fold, seconds``).

    Reemplaza las filas de los modelos presentes en ``times`` y conserva las de otros modelos,
    para que cada modelo pueda registrarse por separado sin borrar a los demás.
    """
    path = Path(path)
    times = pd.DataFrame(times)[TRAIN_TIMES_COLUMNS]
    if path.exists():
        old = pd.read_csv(path, dtype={"fold": str})
        old = old[~old["model"].isin(times["model"].unique())]
        times = pd.concat([old, times], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    times.sort_values(["model", "zone", "fold"]).to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- benchmark ENTSO-E
def entsoe_benchmark(zone_panel, fold, residual_days=None):
    """Pronóstico oficial del operador como un modelo más (``model = "ENTSOE"``).

    * Puntual: la columna ``tso_forecast`` del test (se publica el día anterior: es ex-ante).
    * Intervalo: cuantiles empíricos del error ``y - tso_forecast`` en el train del fold,
      usando toda la historia (``residual_days=None``) o solo los últimos ``residual_days`` días.

    ``zone_panel``: panel de una sola zona con ``ds, y, tso_forecast``.
    """
    zone = zone_panel["zone"].iloc[0]
    s = zone_panel.set_index("ds")
    resid = recent_residuals(s["y"] - s["tso_forecast"], fold["train_end"], residual_days)
    test = zone_panel[(zone_panel["ds"] >= fold["test_start"]) & (zone_panel["ds"] <= fold["test_end"])]
    if test["tso_forecast"].isna().any():
        raise ValueError(f"Hay pronósticos del operador faltantes en el test de {zone} {fold['fold']}.")
    band = empirical_interval(test["tso_forecast"].to_numpy(), resid.to_numpy())
    return make_predictions(test, test["tso_forecast"], band, zone, fold["fold"], "ENTSOE")


def seasonal_naive(train, horizon, season=168):
    """Seasonal naive con intervalos empíricos a partir de los residuos de train.

    * ``train``: Serie horaria (índice ``ds`` en rejilla completa) con los valores observados.
    * ``horizon``: horas a pronosticar a partir de la hora siguiente al final de ``train``
      (debe ser ``<= season``: solo se copian valores ya observados).

    Pronóstico: ``y_hat(t) = y(t - season)``. Banda: cuantiles empíricos de los errores
    ``y_t - y_{t-season}`` dentro de ``train`` (decisión D4: toda la historia).
    Devuelve un DataFrame con ``y_hat, lower_80, upper_80, lower_95, upper_95`` indexado por fecha.
    """
    if horizon > season:
        raise ValueError("horizon no puede superar a season: se copiarían valores aún no observados.")
    train = train.sort_index()
    step = pd.Timedelta(hours=1)
    future = pd.date_range(train.index.max() + step, periods=horizon, freq="h", name="ds")
    y_hat = train.reindex(future - pd.Timedelta(hours=season)).to_numpy()
    resid = (train - train.shift(season)).dropna()
    band = empirical_interval(y_hat, resid.to_numpy())
    band.index = future
    band.insert(0, "y_hat", y_hat)
    return band


def seasonal_naive_fold(zone_panel, fold, season=168, residual_days=None):
    """Seasonal naive day-ahead sobre todo el test de un fold (``model = SNaive<season>``).

    Cada día a las 00:00 UTC se pronostican las 24 h siguientes copiando el valor de ``season``
    horas antes, que ya fue observado (decisión D2). La banda usa los errores del mismo naive en
    el train del fold (``<= train_end``), nunca en el test.
    """
    zone = zone_panel["zone"].iloc[0]
    s = zone_panel.set_index("ds")["y"].sort_index()
    resid = recent_residuals(s - s.shift(season), fold["train_end"], residual_days)
    test = zone_panel[(zone_panel["ds"] >= fold["test_start"]) & (zone_panel["ds"] <= fold["test_end"])]
    y_hat = s.reindex(test["ds"] - pd.Timedelta(hours=season)).to_numpy()
    if np.isnan(y_hat).any():
        raise ValueError(f"Faltan valores para copiar en {zone} {fold['fold']}.")
    band = empirical_interval(y_hat, resid.to_numpy())
    return make_predictions(test, y_hat, band, zone, fold["fold"], f"SNaive{season}")


def ets_forecast(train, horizon):
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def arima_forecast(train, horizon, order):
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def sarimax_forecast(train, horizon, order, seasonal_order, exog_train=None, exog_future=None):
    """SARIMAX; ``exog_future`` debe ser el pronóstico ENTSO-E (disponible ex-ante), no el observado."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")
