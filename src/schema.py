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


def save_predictions(df, model_name, out_dir=None):
    """Valida con ``validate_predictions`` y guarda en ``outputs/predictions/<model_name>.csv``."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def load_predictions(model_names=None, out_dir=None):
    """Lee y concatena las predicciones guardadas (todas o las indicadas)."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")
