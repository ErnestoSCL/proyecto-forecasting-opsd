"""Métricas puntuales y probabilísticas.

Puntuales y cobertura: Adrián (A) (etapa 1). Pinball, CRPS y Kupiec: Diego (C) (etapa 3).
"""


def mae(y, y_hat):
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def mase(y, y_hat, y_train, m=168):
    """MAE escalado por el MAE del seasonal naive de periodo ``m`` calculado en train."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")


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
