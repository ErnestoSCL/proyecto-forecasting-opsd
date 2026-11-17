"""Backtesting walk-forward con embargo. Responsable: Adrián (A) (etapa 1).

Los folds se congelan al final de la etapa 1 y todos los modelos usan exactamente los mismos.

Esquema de un fold (timestamps UTC, límites inclusivos)::

    TRAIN: [train_start, train_end] | EMBARGO: 24 h | TEST: [test_start, test_end]

* Train expansivo: empieza siempre en el inicio del panel y crece mes a mes.
* Embargo: ``embargo`` horas entre el último dato de train y el primero de test.
* Test: un mes. Dentro del test el pronóstico es day-ahead: cada día a las 00:00 UTC se emiten
  las ``horizon`` horas siguientes usando solo información hasta la hora anterior.
"""

from pathlib import Path

import pandas as pd

from .schema import HORIZON

EMBARGO = 24  # horas
FOLDS_PATH = Path(__file__).resolve().parents[1] / "outputs" / "folds.csv"

# Periodos del proyecto (sección 5 de PROYECTO.md)
MAIN_PERIOD = ("2019-01-01", "2019-12-31")   # 12 folds de comparación principal
DRIFT_PERIOD = ("2020-03-01", "2020-09-30")  # 7 folds de drift por COVID-19

FOLD_COLUMNS = ["fold", "period", "train_start", "train_end", "test_start", "test_end"]


def _utc(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def walk_forward_folds(index, test_start, test_end, freq="MS", horizon=HORIZON, embargo=EMBARGO,
                       period="main"):
    """Genera folds con train expansivo, embargo y bloque de test de ``horizon`` horas.

    Devuelve una lista de dicts ``{fold, period, train_start, train_end, test_start, test_end}``.

    * ``index``: timestamps disponibles (``DatetimeIndex`` o Serie UTC). Define el inicio del
      train y el límite máximo del test.
    * ``test_start`` / ``test_end``: fechas que cubren los bloques de test.
    * ``freq``: frecuencia de los orígenes (``"MS"`` = un fold por mes).
    * ``horizon``: el test de cada fold se recorta a días completos de ``horizon`` horas.
    * ``fold``: identificador ``AAAA-MM`` del mes evaluado.
    """
    index = pd.DatetimeIndex(index)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    data_start, data_end = index.min(), index.max()
    limit = min(_utc(test_end) + pd.Timedelta(hours=23), data_end)  # test_end incluye todo el día

    folds = []
    for block_start in pd.date_range(_utc(test_start), limit, freq=freq):
        next_start = block_start + pd.tseries.frequencies.to_offset(freq)
        block_end = min(next_start - pd.Timedelta(hours=1), limit)
        n_hours = int((block_end - block_start) / pd.Timedelta(hours=1)) + 1
        n_days = n_hours // horizon  # solo días completos de pronóstico
        if n_days == 0:
            continue
        test_end_fold = block_start + pd.Timedelta(hours=n_days * horizon - 1)
        train_end = block_start - pd.Timedelta(hours=embargo + 1)
        folds.append(
            {
                "fold": block_start.strftime("%Y-%m"),
                "period": period,
                "train_start": data_start,
                "train_end": train_end,
                "test_start": block_start,
                "test_end": test_end_fold,
            }
        )
    return folds


def project_folds(index, embargo=EMBARGO):
    """Los 19 folds del proyecto: 12 de 2019 (``main``) y 7 de mar–sep 2020 (``drift``)."""
    return walk_forward_folds(index, *MAIN_PERIOD, embargo=embargo, period="main") + \
        walk_forward_folds(index, *DRIFT_PERIOD, embargo=embargo, period="drift")


def forecast_origins(fold, horizon=HORIZON):
    """Orígenes day-ahead del fold: una emisión por día a las 00:00 UTC.

    Cada origen ``o`` pronostica ``[o, o + horizon - 1h]`` usando solo datos ``< o``.
    """
    return pd.date_range(fold["test_start"], fold["test_end"], freq=f"{horizon}h")


def split_panel(panel, fold):
    """Corta un panel long (``zone, ds, ...``) en train y test según el fold. Descarta el embargo."""
    train = panel[(panel["ds"] >= fold["train_start"]) & (panel["ds"] <= fold["train_end"])]
    test = panel[(panel["ds"] >= fold["test_start"]) & (panel["ds"] <= fold["test_end"])]
    return train, test


def inner_validation_split(train_index, val_days=28):
    """Separa los últimos ``val_days`` días del train para elegir hiperparámetros.

    El test del fold nunca se usa para elegir hiperparámetros. Devuelve
    ``(fit_index, val_index)``: el primero para ajustar, el segundo para comparar candidatos.
    """
    train_index = pd.DatetimeIndex(train_index).sort_values()
    cut = train_index.max() - pd.Timedelta(days=val_days)
    return train_index[train_index <= cut], train_index[train_index > cut]


def save_folds(folds, path=FOLDS_PATH):
    """Guarda la definición de folds (``outputs/folds.csv``) para que todos usen los mismos."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(folds)[FOLD_COLUMNS]
    df.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    return path


def load_folds(path=FOLDS_PATH):
    """Lee ``outputs/folds.csv`` y devuelve la misma lista de dicts con timestamps UTC."""
    df = pd.read_csv(path, dtype={"fold": str})
    for col in ["train_start", "train_end", "test_start", "test_end"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df.to_dict("records")
