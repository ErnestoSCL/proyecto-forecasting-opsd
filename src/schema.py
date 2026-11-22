"""Contrato común de predicciones entre las tres etapas del proyecto.

Toda función de modelado devuelve un DataFrame con estas columnas y se guarda en
``outputs/predictions/<modelo>.csv``. Este formato NO cambia después de la etapa 1.
"""

ZONES = ["50hertz", "amprion", "tennet", "transnetbw", "DE"]

TARGET_COLUMNS = {
    "50hertz": "DE_50hertz_load_actual_entsoe_transparency",
    "amprion": "DE_amprion_load_actual_entsoe_transparency",
    "tennet": "DE_tennet_load_actual_entsoe_transparency",
    "transnetbw": "DE_transnetbw_load_actual_entsoe_transparency",
    "DE": "DE_load_actual_entsoe_transparency",
}

# Pronóstico day-ahead publicado por el operador: exógena disponible ex-ante y benchmark.
TSO_FORECAST_COLUMNS = {
    "50hertz": "DE_50hertz_load_forecast_entsoe_transparency",
    "amprion": "DE_amprion_load_forecast_entsoe_transparency",
    "tennet": "DE_tennet_load_forecast_entsoe_transparency",
    "transnetbw": "DE_transnetbw_load_forecast_entsoe_transparency",
    "DE": "DE_load_forecast_entsoe_transparency",
}

HORIZON = 24  # horas, day-ahead
SEED = 42

# Niveles de intervalo reportados por todos los modelos.
INTERVAL_LEVELS = [0.80, 0.95]

PREDICTION_COLUMNS = [
    "zone",       # una de ZONES
    "ds",         # timestamp UTC pronosticado
    "fold",       # id del fold walk-forward
    "model",      # nombre del modelo
    "y",          # valor real
    "y_hat",      # pronóstico puntual (media o mediana)
    "lower_80",   # límite inferior del intervalo al 80 % (P10)
    "upper_80",   # límite superior del intervalo al 80 % (P90)
    "lower_95",   # límite inferior del intervalo al 95 % (P2.5)
    "upper_95",   # límite superior del intervalo al 95 % (P97.5)
]


def validate_predictions(df):
    """Verifica que un DataFrame de predicciones cumpla el contrato."""
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en las predicciones: {missing}")
    unknown = set(df["zone"].unique()) - set(ZONES)
    if unknown:
        raise ValueError(f"Zonas desconocidas: {unknown}")
    if (df["lower_95"] > df["lower_80"]).any() or (df["upper_80"] > df["upper_95"]).any():
        raise ValueError("Los intervalos no están anidados (80 % debe estar dentro de 95 %).")
    return True


def _predictions_dir(out_dir=None):
    from pathlib import Path

    if out_dir is not None:
        return Path(out_dir)
    return Path(__file__).resolve().parents[1] / "outputs" / "predictions"


def save_predictions(df, model_name, out_dir=None):
    """Valida con ``validate_predictions`` y guarda en ``outputs/predictions/<model_name>.csv``.

    Además del contrato, verifica antes de guardar:

    * que la columna ``model`` tenga un único valor igual a ``model_name``;
    * que ``ds`` esté en UTC;
    * que no haya filas repetidas por ``zone, ds, fold, model``;
    * que ``y``, ``y_hat`` y los cuatro límites no tengan NaN.

    Guarda solo las columnas del contrato, en su orden, con 2 decimales. Devuelve la ruta del archivo.
    """
    import pandas as pd

    validate_predictions(df)
    models = set(df["model"].unique())
    if models != {model_name}:
        raise ValueError(f"La columna 'model' debe ser solo '{model_name}', no {models}.")
    ds = pd.to_datetime(df["ds"])
    if ds.dt.tz is None or str(ds.dt.tz) != "UTC":
        raise ValueError("La columna 'ds' debe estar en UTC (tz-aware).")
    if df.duplicated(["zone", "ds", "fold", "model"]).any():
        raise ValueError("Hay filas repetidas por zone, ds, fold, model.")
    value_cols = ["y", "y_hat", "lower_80", "upper_80", "lower_95", "upper_95"]
    if df[value_cols].isna().any().any():
        raise ValueError(f"Hay NaN en alguna de {value_cols}.")

    out_dir = _predictions_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}.csv"
    out = df[PREDICTION_COLUMNS].sort_values(["zone", "fold", "ds"])
    # 2 decimales (centésimas de MW) bastan y reducen el tamaño del archivo a menos de la mitad
    out.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ", float_format="%.2f")
    return path


def load_predictions(model_names=None, out_dir=None):
    """Lee y concatena las predicciones guardadas (todas o las indicadas).

    ``model_names``: lista de nombres (sin ``.csv``); ``None`` lee todos los archivos.
    Devuelve un DataFrame con ``ds`` en UTC y ``fold`` como texto (``"2019-01"``).
    """
    import pandas as pd

    out_dir = _predictions_dir(out_dir)
    if model_names is None:
        paths = sorted(out_dir.glob("*.csv"))
    else:
        paths = [out_dir / f"{name}.csv" for name in model_names]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"No existen en {out_dir}: {missing}")
    if not paths:
        raise FileNotFoundError(f"No hay predicciones guardadas en {out_dir}.")

    frames = [pd.read_csv(p, dtype={"fold": str, "zone": str, "model": str}) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["ds"] = pd.to_datetime(df["ds"], utc=True)
    return df[PREDICTION_COLUMNS]
