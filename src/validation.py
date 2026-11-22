"""Backtesting walk-forward con embargo. Responsable: Adrián (A) (etapa 1).

Los folds se congelan al final de la etapa 1 y todos los modelos usan exactamente los mismos.

Esquema de un fold (timestamps UTC, límites inclusivos)::

    TRAIN [train_start, train_end] | EMBARGO (24 h) | TEST [test_start, test_end]
"""

from pathlib import Path

import pandas as pd

from .schema import HORIZON

EMBARGO = 24  # horas
FOLDS_PATH = Path(__file__).resolve().parents[1] / "outputs" / "folds.csv"
FOLD_COLUMNS = ["fold", "period", "train_start", "train_end", "test_start", "test_end"]

# Periodos del proyecto (sección 5 de PROYECTO.md)
MAIN_PERIOD = ("2019-01-01", "2019-12-31")   # 12 folds: comparación principal
DRIFT_PERIOD = ("2020-03-01", "2020-09-30")  # 7 folds: drift por COVID-19, se reportan aparte


def _to_utc(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def walk_forward_folds(index, test_start, test_end, freq="MS", horizon=HORIZON, embargo=EMBARGO,
                       period="main"):
    """Genera folds con train expansivo, embargo y bloque de test de ``horizon`` horas.

    Devuelve una lista de dicts ``{fold, period, train_start, train_end, test_start, test_end}``.

    * ``index``: horas disponibles en los datos. Fija el inicio del train y el máximo del test.
    * ``test_start`` / ``test_end``: fechas que deben cubrir los bloques de test.
    * ``freq="MS"``: un fold por mes (MS = *month start*, inicio de mes).
    * ``horizon``: el test se recorta a días completos de ``horizon`` horas.
    * ``embargo``: horas vacías entre el último dato de train y el primero de test.
    * ``fold``: identificador ``AAAA-MM`` del mes evaluado; ``period``: etiqueta del grupo.
    """
    index = pd.DatetimeIndex(index)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    data_start, data_end = index.min(), index.max()
    # test_end es una fecha: se incluye el día completo, sin pasar el último dato disponible
    last_hour = min(_to_utc(test_end) + pd.Timedelta(hours=23), data_end)

    folds = []
    for month_start in pd.date_range(_to_utc(test_start), last_hour, freq=freq):
        next_start = month_start + pd.tseries.frequencies.to_offset(freq)
        month_end = min(next_start - pd.Timedelta(hours=1), last_hour)
        n_hours = int((month_end - month_start) / pd.Timedelta(hours=1)) + 1
        n_days = n_hours // horizon  # solo días completos de pronóstico
        if n_days == 0:
            continue
        folds.append(
            {
                "fold": month_start.strftime("%Y-%m"),
                "period": period,
                "train_start": data_start,
                "train_end": month_start - pd.Timedelta(hours=embargo + 1),
                "test_start": month_start,
                "test_end": month_start + pd.Timedelta(hours=n_days * horizon - 1),
            }
        )
    return folds


def project_folds(index, embargo=EMBARGO):
    """Los 19 folds del proyecto: 12 de 2019 (``main``) y 7 de mar–sep 2020 (``drift``)."""
    main = walk_forward_folds(index, *MAIN_PERIOD, embargo=embargo, period="main")
    drift = walk_forward_folds(index, *DRIFT_PERIOD, embargo=embargo, period="drift")
    return main + drift


def forecast_origins(fold, horizon=HORIZON):
    """Momentos de emisión day-ahead del fold: uno por día a las 00:00 UTC.

    Cada origen ``o`` pronostica las horas ``[o, o + horizon - 1h]`` y solo puede usar datos
    observados hasta ``o - 1h``. Regla para todos los modelos:

    * Los **parámetros** se estiman una sola vez con el train del fold (``<= train_end``).
    * Durante el test, el modelo puede **actualizar su estado** con los valores reales ya
      observados (``< o``), sin reestimar parámetros. Así trabaja un operador día a día.
    """
    return pd.date_range(fold["test_start"], fold["test_end"], freq=f"{horizon}h")


# Escenario de comparación justa frente a ENTSO-E (PROYECTO.md, sección 5): el operador publica
# su pronóstico la mañana del día anterior; se emite el día D-1 a las 08:00 UTC con datos hasta
# las 07:00 UTC y se pronostica el mismo día D (anticipación de 17 a 40 h).
FAIR_GAP = 16  # horas entre la emisión (D-1 08:00 UTC) y el inicio del día D


def fair_emissions(fold, horizon=HORIZON, gap=FAIR_GAP):
    """Momentos de emisión del escenario justo: ``forecast_origins(fold) - gap`` horas."""
    return forecast_origins(fold, horizon) - pd.Timedelta(hours=gap)


def split_panel(panel, fold):
    """Corta un panel long (``zone, ds, ...``) en ``(train, test)`` según el fold.

    Las horas del embargo no quedan en ninguno de los dos bloques.
    """
    in_train = (panel["ds"] >= fold["train_start"]) & (panel["ds"] <= fold["train_end"])
    in_test = (panel["ds"] >= fold["test_start"]) & (panel["ds"] <= fold["test_end"])
    return panel[in_train], panel[in_test]


def inner_validation_split(train_index, val_days=28):
    """Separa los últimos ``val_days`` días del train para elegir hiperparámetros.

    El test del fold nunca se usa para elegir hiperparámetros.

    Devuelve ``(fit_index, val_index)``:

    * ``fit_index``: horas para ajustar cada candidato (todo el train menos los últimos días).
    * ``val_index``: los últimos ``val_days`` días del train, para comparar candidatos.

    Una vez elegido el candidato, se reajusta con el train completo y recién ahí se evalúa
    en el test, una sola vez.
    """
    train_index = pd.DatetimeIndex(train_index).sort_values()
    cut = train_index.max() - pd.Timedelta(days=val_days)
    return train_index[train_index <= cut], train_index[train_index > cut]


def save_folds(folds, path=FOLDS_PATH):
    """Guarda la definición de folds (``outputs/folds.csv``) para que todos usen los mismos.

    Las fechas se escriben en UTC con formato ISO (``2019-01-01T00:00:00Z``).
    Devuelve la ruta del archivo.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(folds)[FOLD_COLUMNS].to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    return path


def load_folds(path=FOLDS_PATH):
    """Lee ``outputs/folds.csv`` y devuelve la lista de folds con fechas UTC.

    Es la forma en que Ernesto y Diego obtienen los folds: leerlos, no recalcularlos.
    """
    df = pd.read_csv(path, dtype={"fold": str})
    for col in ["train_start", "train_end", "test_start", "test_end"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df.to_dict("records")
