"""Métricas puntuales y probabilísticas.

Puntuales y cobertura: Adrián (A) (etapa 1). Pinball, CRPS y Kupiec: Diego (C) (etapa 3).
"""

import numpy as np


def _as_float_array(x):
    return np.asarray(x, dtype=float)


def mae(y, y_hat):
    """Error absoluto medio, en las unidades de la serie (MW).

    Si hay NaN en ``y`` o ``y_hat`` el resultado es NaN: un hueco no se ignora en silencio.
    """
    y, y_hat = _as_float_array(y), _as_float_array(y_hat)
    if y.shape != y_hat.shape:
        raise ValueError(f"y e y_hat deben tener el mismo largo: {y.shape} vs {y_hat.shape}")
    return float(np.mean(np.abs(y - y_hat)))


def seasonal_naive_scale(y_train, m=168):
    """MAE del seasonal naive de periodo ``m`` dentro del train: ``mean(|y_t - y_{t-m}|)``.

    Es el denominador del MASE. ``y_train`` debe estar ordenada y en rejilla horaria completa,
    para que ``m`` posiciones atrás sean exactamente ``m`` horas atrás.
    """
    y_train = _as_float_array(y_train)
    if len(y_train) <= m:
        raise ValueError(f"El train necesita más de {m} observaciones para escalar el MASE.")
    return float(np.mean(np.abs(y_train[m:] - y_train[:-m])))


def mase(y, y_hat, y_train, m=168):
    """MAE escalado por el MAE del seasonal naive de periodo ``m`` calculado en train.

    Menor que 1: el modelo supera al seasonal naive; mayor que 1: no lo supera.
    """
    return mae(y, y_hat) / seasonal_naive_scale(y_train, m)


def coverage(y, lower, upper):
    """Proporción de coberturas: fracción de observaciones con lower <= y <= upper."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def violations(y, lower, upper):
    """Devuelve tasas de violación total, superior (y > upper) e inferior (y < lower)."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def interval_width(lower, upper):
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def summarize(predictions, train_scale):
    """Tabla por modelo y zona: MAE, MASE, cobertura 80/95 %, violaciones y ancho medio.

    ``train_scale`` es el MAE del Seasonal Naive 168 en train por zona y fold (denominador
    del MASE). Todos usan esta función para que las tablas sean comparables.
    """
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def best_by_case(predictions, train_times=None):
    """Mejor modelo por caso: zona, tipo de hora (punta/valle), tipo de día
    (laborable/fin de semana/feriado) y periodo (2019 / COVID 2020).

    Devuelve una tabla ``caso, segmento, mejor_modelo_mae, mejor_modelo_cobertura``
    que alimenta la sección 6 del informe final. ``train_times`` (de
    ``outputs/train_times.csv``) permite agregar el caso de recursos disponibles.
    """
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def pinball_loss(y, q_pred, tau):
    raise NotImplementedError("Etapa 3 — Diego (C)")


def crps_approx(y, quantile_preds):
    """CRPS aproximado promediando pinball loss sobre los cuantiles disponibles."""
    raise NotImplementedError("Etapa 3 — Diego (C)")


def kupiec_test(n_violations, n_obs, alpha):
    """Test POF de Kupiec: ¿el número de violaciones es compatible con la tasa nominal?"""
    raise NotImplementedError("Etapa 3 — Diego (C)")
